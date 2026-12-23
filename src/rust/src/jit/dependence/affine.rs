//! A subscript is affine when every product has at least one invariant
//! factor. Check both endpoints of each intermediate expression so integer
//! overflow or rounding cannot invalidate the linear progression.
use super::{Block, Effects, Emitter, Expr, F64, Fixed, I, I64, InstBuilder, Slot, Value};
use crate::{
    DOUBLE, INTEGER,
    jit::{bounds, size_offset},
};
use std::mem::offset_of;

// Terms name immutable expressions, including the definition visible at
// each use of a local. Sharing nodes avoids duplicating subtrees in
// j <- j + j and lets a copied subscript share its source register.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Term {
    id: usize,
    fixed: bool,
    unit: bool,
    shift: Option<i64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    Counter,
    Element(usize, Location),
    Constant(i64),
    Invariant(usize),
    Scalar(usize),
    Size(usize, usize),
    Add(Term, Term),
    Sub(Term, Term),
    Mul(Term, Term),
    Div(Term, Term),
}

pub(super) struct Terms<'a> {
    pub(super) fixed: Fixed<'a>,
    counter: usize,
    effects: Effects,
    definitions: Vec<Option<Term>>,
    nodes: Vec<(Axis, Option<Span>)>,
    pub(super) selectors: Vec<(usize, Value)>,
}

impl<'a> Terms<'a> {
    pub(super) fn new(counter: usize, effects: Effects, slots: usize, fixed: Fixed<'a>) -> Self {
        Self {
            counter,
            fixed,
            effects,
            definitions: vec![None; slots],
            nodes: Vec::new(),
            selectors: Vec::new(),
        }
    }

    fn intern(&mut self, axis: Axis) -> Term {
        // Canonicalise equivalent shifts before allocating registers. The
        // arithmetic checks on non-literal intermediate terms stay intact.
        let axis = match axis {
            Axis::Add(a, b) | Axis::Sub(a, b)
                if matches!(self.nodes[b.id].0, Axis::Constant(0)) =>
            {
                return a;
            }
            Axis::Add(a, b) if matches!(self.nodes[a.id].0, Axis::Constant(0)) => return b,
            Axis::Add(a, b) if a.id > b.id => Axis::Add(b, a),
            Axis::Mul(a, b) if a.id > b.id => Axis::Mul(b, a),
            _ => axis,
        };
        let id = self
            .nodes
            .iter()
            .position(|(x, _)| *x == axis)
            .unwrap_or_else(|| {
                self.nodes.push((axis, None));
                self.nodes.len() - 1
            });
        let (fixed, unit, shift) = match axis {
            Axis::Counter => (false, true, Some(0)),
            Axis::Add(a, b) | Axis::Sub(a, b) | Axis::Mul(a, b) | Axis::Div(a, b) => {
                let shift = match (self.nodes[a.id].0, self.nodes[b.id].0, axis) {
                    (Axis::Counter, Axis::Constant(n), Axis::Add(..))
                    | (Axis::Constant(n), Axis::Counter, Axis::Add(..)) => Some(n),
                    (Axis::Counter, Axis::Constant(n), Axis::Sub(..)) => Some(-n),
                    _ => None,
                };
                let unit = match axis {
                    Axis::Add(..) if a.fixed => b.unit,
                    Axis::Add(..) | Axis::Sub(..) if b.fixed => a.unit,
                    _ => false,
                };
                (a.fixed && b.fixed, unit, shift)
            }
            _ => (true, false, None),
        };
        Term {
            id,
            fixed,
            unit,
            shift,
        }
    }

    pub(super) fn define(&mut self, e: &Emitter, id: usize, rhs: &'a Expr) {
        // A non-affine assignment kills the previous definition.
        self.definitions[id] = self.parse(e, rhs);
    }

    fn parse(&mut self, e: &Emitter, x: &'a Expr) -> Option<Term> {
        let axis = match x {
            Expr::Scalar(id) if *id == self.counter => Axis::Counter,
            Expr::Scalar(id) if self.effects.writes(*id) => return self.definitions[*id],
            Expr::Scalar(id) => {
                let l = e.locals[*id];
                if l.index.is_none() && (l.buffer.is_some() || !matches!(l.kind, DOUBLE | INTEGER))
                {
                    return None;
                }
                Axis::Scalar(*id)
            }
            Expr::Element(id, at) if matches!(e.locals[*id].kind, INTEGER | DOUBLE) => {
                let location = self.location(e, at)?;
                if !location.fixed() {
                    return None;
                }
                Axis::Element(*id, location)
            }
            Expr::Size(op, id) if e.locals[*id].buffer.is_some() => {
                Axis::Size(*id, size_offset(op)?)
            }
            Expr::Literal(..) if let Some(n) = bounds::literal(x) => Axis::Constant(n),
            // Invariant numeric calls, min/max and other stable
            // subexpressions use the ordinary checked scalar evaluator.
            Expr::Literal(..) | Expr::Unary(..) | Expr::Call(..) | Expr::Binary(..)
                if let Some(id) = self.fixed.lookup(x) =>
            {
                Axis::Invariant(id)
            }
            Expr::Unary(op, x) if op == "+" => return self.parse(e, x),
            Expr::Unary(op, x) if op == "-" => {
                Axis::Sub(self.intern(Axis::Constant(0)), self.parse(e, x)?)
            }
            Expr::Binary(op, x, y) => {
                let (a, b) = (self.parse(e, x)?, self.parse(e, y)?);
                match op.as_str() {
                    "+" => Axis::Add(a, b),
                    "-" => Axis::Sub(a, b),
                    "*" if a.fixed || b.fixed => Axis::Mul(a, b),
                    "/" if b.fixed => Axis::Div(a, b),
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(self.intern(axis))
    }

    pub(super) fn location(&mut self, e: &Emitter, at: &'a [Expr]) -> Option<Location> {
        let (row, column) = match at {
            [i] => (self.parse(e, i)?, None),
            [i, j] => (self.parse(e, i)?, Some(self.parse(e, j)?)),
            _ => return None,
        };
        Some(Location { row, column })
    }

    fn numeric(&mut self, axis: Axis, e: &mut Emitter, index: Span, tail: Block) -> Option<Value> {
        match axis {
            Axis::Element(id, location) => {
                e.read(id);
                let offset = self.span(location, e, index, id, tail)?.first;
                if self.effects.writes(id) {
                    self.selectors.push((id, offset));
                }
                let address = e.element_address(id, offset);
                Some(e.load_element(id, address).0)
            }
            Axis::Invariant(i) => Some(self.fixed.evaluate(i, e, &mut self.selectors)?.0),
            Axis::Scalar(id) => {
                let local = e.locals[id];
                if let Some(i) = local.index {
                    Some(e.b.ins().fcvt_from_sint(F64, i.one_based))
                } else {
                    e.read(id);
                    Some(e.scalar_value(local))
                }
            }
            _ => None,
        }
    }

    // Evaluate only terms actually needed for addresses. A nonintegral
    // double used solely as data has no bearing on the index proof.
    fn evaluate(&mut self, term: Term, e: &mut Emitter, index: Span, tail: Block) -> Option<Span> {
        if let Some(span) = self.nodes[term.id].1 {
            return Some(span);
        }
        let axis = self.nodes[term.id].0;
        let span = match axis {
            Axis::Counter => index,
            Axis::Element(..) | Axis::Invariant(_) | Axis::Scalar(_) => {
                let x = self.numeric(axis, e, index, tail)?;
                let (n, valid) = e.whole_number(x);
                e.loop_test(valid, tail);
                Span::constant(e, n)
            }
            Axis::Constant(n) => {
                let value = e.b.ins().iconst(I64, n);
                Span::constant(e, value)
            }
            Axis::Size(id, dim) => {
                e.read(id);
                let n = e.dim(id, dim);
                if dim != offset_of!(Slot, len) {
                    e.loop_test(n, tail);
                }
                Span::constant(e, n)
            }
            Axis::Add(a, b) | Axis::Sub(a, b) | Axis::Mul(a, b) | Axis::Div(a, b) => {
                let result = if matches!(axis, Axis::Mul(..) | Axis::Div(..)) && a.fixed != b.fixed
                {
                    let (factor, varying) = if a.fixed { (a, b) } else { (b, a) };
                    let x = self.evaluate(varying, e, index, tail)?;
                    let source = self.nodes[factor.id].0;
                    let fractional = match source {
                        Axis::Scalar(id) | Axis::Element(id, _) => e.locals[id].kind == DOUBLE,
                        Axis::Invariant(_) => true,
                        _ => false,
                    };
                    if fractional {
                        let scale = self.numeric(source, e, index, tail)?;
                        if matches!(axis, Axis::Div(..)) {
                            x.quotient(e, scale, tail)
                        } else {
                            x.scale_exact(e, scale, tail)
                        }
                    } else {
                        let n = self.evaluate(factor, e, index, tail)?.first;
                        if matches!(axis, Axis::Div(..)) {
                            x.divide(e, n, tail)
                        } else {
                            x.scale(e, n)
                        }
                    }
                } else {
                    let x = self.evaluate(a, e, index, tail)?;
                    let y = self.evaluate(b, e, index, tail)?;
                    match axis {
                        Axis::Add(..) => x.add(e, y),
                        Axis::Sub(..) => Span {
                            first: e.b.ins().isub(x.first, y.first),
                            last: e.b.ins().isub(x.last, y.last),
                            step: e.b.ins().isub(x.step, y.step),
                        },
                        Axis::Div(..) => x.divide(e, y.first, tail),
                        _ => x.scale(e, y.first),
                    }
                };
                for v in [result.first, result.last] {
                    let abs = e.b.ins().iabs(v);
                    let fits =
                        e.b.ins()
                            .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
                    e.loop_test(fits, tail);
                }
                result
            }
        };
        self.nodes[term.id].1 = Some(span);
        Some(span)
    }

    pub(super) fn span(
        &mut self,
        location: Location,
        e: &mut Emitter,
        index: Span,
        id: usize,
        tail: Block,
    ) -> Option<Span> {
        let mut offset = |axis, dim| {
            let mut x = self.evaluate(axis, e, index, tail)?;
            x.first = e.b.ins().iadd_imm_s(x.first, -1);
            x.last = e.b.ins().iadd_imm_s(x.last, -1);
            // A counter copied through a local may have no direct bounds
            // proof for this buffer. Check each dimension at its use.
            let limit = e.dim(id, dim);
            for v in [x.first, x.last] {
                let fits = e.b.ins().icmp(I::UnsignedLessThan, v, limit);
                e.loop_test(fits, tail);
            }
            Some(x)
        };
        let Some(col) = location.column else {
            return offset(location.row, offset_of!(Slot, len));
        };
        let row = offset(location.row, offset_of!(Slot, rows))?;
        let column = offset(col, offset_of!(Slot, cols))?;
        let rows = e.dim(id, offset_of!(Slot, rows));
        Some(column.scale(e, rows).add(e, row))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Location {
    row: Term,
    column: Option<Term>,
}

impl Location {
    pub(super) fn fixed(&self) -> bool {
        self.row.fixed && self.column.is_none_or(|c| c.fixed)
    }

    pub(super) fn unit(&self) -> bool {
        self.row.unit && self.column.is_none_or(|c| c.fixed)
    }

    pub(super) fn distance(&self, other: &Self) -> Option<i64> {
        if self.column == other.column && self.unit() {
            let distance = self.row.shift? - other.row.shift?;
            (distance != 0).then_some(distance)
        } else {
            None
        }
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

    // A binary64 factor is a dyadic rational. Remove the largest
    // common power of two from the start and stride, and multiply
    // the factor by that power exactly. A whole coefficient then
    // proves every product integral without trusting rounded endpoints.
    fn scale_exact(self, e: &mut Emitter, factor: Value, tail: Block) -> Self {
        let bits = e.b.ins().bor(self.first, self.step);
        let one = e.b.ins().iconst(I64, 1);
        let bits = e.b.ins().select(bits, bits, one);
        let shift = e.b.ins().ctz(bits);
        let power = e.b.ins().ishl(one, shift);
        let power = e.b.ins().fcvt_from_sint(F64, power);
        let scaled = e.b.ins().fmul(factor, power);
        let (coefficient, valid) = e.whole_number(scaled);
        e.loop_test(valid, tail);
        Self {
            first: e.b.ins().sshr(self.first, shift),
            last: e.b.ins().sshr(self.last, shift),
            step: e.b.ins().sshr(self.step, shift),
        }
        .scale(e, coefficient)
    }

    // Propose integral quotients, then prove them by exact multiplication.
    // Testing adjacent terms establishes the stride even when rounded
    // endpoint quotients alone would conceal an inexact division.
    fn quotient(self, e: &mut Emitter, divisor: Value, tail: Block) -> Self {
        let next = e.b.ins().iadd(self.first, self.step);
        let mut candidate = |n| {
            let n = e.b.ins().fcvt_from_sint(F64, n);
            let q = e.b.ins().fdiv(n, divisor);
            let (value, valid) = e.whole_number(q);
            e.loop_test(valid, tail);
            value
        };
        let first = candidate(self.first);
        let next = candidate(next);
        let last = candidate(self.last);
        let step = e.b.ins().isub(next, first);
        let result = Self { first, last, step };
        let recovered = result.scale_exact(e, divisor, tail);
        for (a, b) in [
            (self.first, recovered.first),
            (self.step, recovered.step),
            (self.last, recovered.last),
        ] {
            let exact = e.b.ins().icmp(I::Equal, a, b);
            e.loop_test(exact, tail);
        }
        result
    }

    // Exact division of the first term and the difference proves every
    // quotient integral. The numerator already fits R's integer range.
    fn divide(self, e: &mut Emitter, divisor: Value, tail: Block) -> Self {
        e.loop_test(divisor, tail);
        let mut exact = |value| {
            let q = e.b.ins().sdiv(value, divisor);
            let product = e.b.ins().imul(q, divisor);
            let ok = e.b.ins().icmp(I::Equal, value, product);
            e.loop_test(ok, tail);
            q
        };
        Self {
            first: exact(self.first),
            step: exact(self.step),
            last: e.b.ins().sdiv(self.last, divisor),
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
