//! A subscript is affine when every product has at least one invariant
//! factor. Check both endpoints of each intermediate expression so integer
//! overflow or rounding cannot invalidate the linear progression.
use super::{Block, Effects, Emitter, Expr, I, I64, InstBuilder, Slot, Value};
use crate::{
    DOUBLE, INTEGER,
    jit::{bounds, size_offset},
};
use std::mem::offset_of;

#[derive(PartialEq, Eq)]
enum Axis {
    Counter(i64),
    Element(usize, Box<Location>),
    Constant(i64),
    Scalar(usize),
    Size(usize, usize),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
}

impl Axis {
    fn parse(e: &Emitter, effects: &Effects, counter: usize, x: &Expr) -> Option<Self> {
        let parse = |x| Self::parse(e, effects, counter, x).map(Box::new);
        Some(match x {
            Expr::Scalar(i) if *i == counter => Self::Counter(0),
            Expr::Scalar(id) if !effects.writes(*id) => {
                let l = e.locals[*id];
                if l.index.is_none() && (l.buffer.is_some() || !matches!(l.kind, DOUBLE | INTEGER))
                {
                    return None;
                }
                Self::Scalar(*id)
            }
            // An indirect selector may be constant throughout the loop,
            // for example a column chosen by an enclosing loop.
            Expr::Element(id, at)
                if !effects.writes(*id) && matches!(e.locals[*id].kind, INTEGER | DOUBLE) =>
            {
                let location = Location::parse(e, effects, counter, at)?;
                if !location.fixed() {
                    return None;
                }
                Self::Element(*id, Box::new(location))
            }
            Expr::Size(op, id) if e.locals[*id].buffer.is_some() => {
                Self::Size(*id, size_offset(op)?)
            }
            Expr::Literal(..) => Self::Constant(bounds::literal(x)?),
            Expr::Unary(op, x) if op == "+" => Self::Add(parse(x)?, Box::new(Self::Constant(0))),
            Expr::Unary(op, x) if op == "-" => Self::Sub(Box::new(Self::Constant(0)), parse(x)?),
            Expr::Binary(op, x, y) => {
                let (a, b) = (parse(x)?, parse(y)?);
                match op.as_str() {
                    "+" => Self::Add(a, b),
                    "-" => Self::Sub(a, b),
                    "*" if a.fixed() || b.fixed() => Self::Mul(a, b),
                    _ => return None,
                }
            }
            _ => return None,
        })
    }

    fn fixed(&self) -> bool {
        match self {
            Self::Counter(_) => false,
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) => a.fixed() && b.fixed(),
            _ => true,
        }
    }

    fn unit(&self) -> bool {
        match self {
            Self::Counter(_) => true,
            Self::Add(a, b) if a.fixed() => b.unit(),
            Self::Add(a, b) | Self::Sub(a, b) if b.fixed() => a.unit(),
            _ => false,
        }
    }

    fn evaluate(&self, e: &mut Emitter, index: Span, tail: Block) -> Span {
        let span = match self {
            Self::Counter(shift) => {
                return Span {
                    first: e.b.ins().iadd_imm_s(index.first, *shift),
                    last: e.b.ins().iadd_imm_s(index.last, *shift),
                    step: index.step,
                };
            }
            Self::Element(id, location) => {
                e.read(*id);
                let offset = location.span(e, index, *id, tail).first;
                let address = e.element_address(*id, offset);
                let x = e.load_element(*id, address);
                let (n, valid) = e.whole_number(x.0);
                e.loop_test(valid, tail);
                return Span::constant(e, n);
            }
            Self::Constant(n) => {
                let value = e.b.ins().iconst(I64, *n);
                return Span::constant(e, value);
            }
            Self::Scalar(id) => {
                let local = e.locals[*id];
                let value = if let Some(i) = local.index {
                    i.one_based
                } else {
                    e.read(*id);
                    let x = e.scalar_value(local);
                    let (n, valid) = e.whole_number(x);
                    e.loop_test(valid, tail);
                    n
                };
                return Span::constant(e, value);
            }
            Self::Size(id, dim) => {
                e.read(*id);
                let n = e.dim(*id, *dim);
                if *dim != offset_of!(Slot, len) {
                    e.loop_test(n, tail);
                }
                return Span::constant(e, n);
            }
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) => {
                let x = a.evaluate(e, index, tail);
                let y = b.evaluate(e, index, tail);
                match self {
                    Self::Add(..) => x.add(e, y),
                    Self::Sub(..) => Span {
                        first: e.b.ins().isub(x.first, y.first),
                        last: e.b.ins().isub(x.last, y.last),
                        step: e.b.ins().isub(x.step, y.step),
                    },
                    _ if a.fixed() => y.scale(e, x.first),
                    _ => x.scale(e, y.first),
                }
            }
        };
        for v in [span.first, span.last] {
            let abs = e.b.ins().iabs(v);
            let fits =
                e.b.ins()
                    .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
            e.loop_test(fits, tail);
        }
        span
    }

    fn offset(&self, e: &mut Emitter, index: Span, id: usize, dim: usize, tail: Block) -> Span {
        // The bounds scan has already validated the complete shifted range.
        let mut x = self.evaluate(e, index, tail);
        x.first = e.b.ins().iadd_imm_s(x.first, -1);
        x.last = e.b.ins().iadd_imm_s(x.last, -1);
        if !matches!(self, Self::Counter(_)) {
            let limit = e.dim(id, dim);
            for v in [x.first, x.last] {
                let fits = e.b.ins().icmp(I::UnsignedLessThan, v, limit);
                e.loop_test(fits, tail);
            }
        }
        x
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct Location {
    row: Axis,
    column: Option<Axis>,
}

impl Location {
    pub(super) fn parse(
        e: &Emitter,
        effects: &Effects,
        counter: usize,
        at: &[Expr],
    ) -> Option<Self> {
        // Only the complete subscript can reuse a bounds proof. An
        // intermediate shift must retain its own overflow check.
        let axis = |x| match bounds::shifted(x) {
            Some((id, shift)) if id == counter => Some(Axis::Counter(shift)),
            _ => Axis::parse(e, effects, counter, x),
        };
        let (row, column) = match at {
            [i] => (axis(i)?, None),
            [i, j] => (axis(i)?, Some(axis(j)?)),
            _ => return None,
        };
        Some(Self { row, column })
    }

    pub(super) fn fixed(&self) -> bool {
        self.row.fixed() && self.column.as_ref().is_none_or(Axis::fixed)
    }

    pub(super) fn unit(&self) -> bool {
        self.row.unit() && self.column.as_ref().is_none_or(Axis::fixed)
    }

    pub(super) fn distance(&self, other: &Self) -> Option<i64> {
        match (&self.row, &other.row) {
            (Axis::Counter(a), Axis::Counter(b)) if self.column == other.column && self.unit() => {
                Some(a - b)
            }
            _ => None,
        }
    }

    pub(super) fn span(&self, e: &mut Emitter, index: Span, id: usize, tail: Block) -> Span {
        let Some(col) = &self.column else {
            return self.row.offset(e, index, id, offset_of!(Slot, len), tail);
        };
        let row = self.row.offset(e, index, id, offset_of!(Slot, rows), tail);
        let column = col.offset(e, index, id, offset_of!(Slot, cols), tail);
        let rows = e.dim(id, offset_of!(Slot, rows));
        let start = column.scale(e, rows);
        start.add(e, row)
    }
}

// Positions are measured in elements relative to one R buffer.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub first: Value,
    pub last: Value,
    pub step: Value,
}

impl Span {
    fn constant(e: &mut Emitter, value: Value) -> Self {
        Self {
            first: value,
            last: value,
            step: e.b.ins().iconst(I64, 0),
        }
    }

    fn scale(self, e: &mut Emitter, n: Value) -> Self {
        Self {
            first: e.b.ins().imul(self.first, n),
            last: e.b.ins().imul(self.last, n),
            step: e.b.ins().imul(self.step, n),
        }
    }

    fn add(self, e: &mut Emitter, other: Self) -> Self {
        Self {
            first: e.b.ins().iadd(self.first, other.first),
            last: e.b.ins().iadd(self.last, other.last),
            step: e.b.ins().iadd(self.step, other.step),
        }
    }
}
