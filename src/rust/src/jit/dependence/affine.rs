//! A subscript is affine when every product has at least one invariant
//! factor. Check both endpoints of each intermediate expression so integer
//! overflow or rounding cannot invalidate the linear progression.
use super::{Block, Effects, Emitter, Expr, I, I64, InstBuilder, Slot, Value};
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
    Scalar(usize),
    Size(usize, usize),
    Add(Term, Term),
    Sub(Term, Term),
    Mul(Term, Term),
}

pub(super) struct Terms {
    counter: Option<usize>,
    effects: Effects,
    definitions: Vec<Option<Term>>,
    nodes: Vec<(Axis, Option<Span>)>,
    assigned: Vec<Term>,
    pub(super) selectors: Vec<(usize, Value)>,
}

impl Terms {
    pub(super) fn new(counter: Option<usize>, effects: Effects, slots: usize) -> Self {
        Self {
            counter,
            effects,
            definitions: vec![None; slots],
            nodes: Vec::new(),
            assigned: Vec::new(),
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
            Axis::Add(a, b) | Axis::Sub(a, b) | Axis::Mul(a, b) => {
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

    pub(super) fn define(
        &mut self,
        e: &Emitter,
        id: usize,
        rhs: &Expr,
        packed: bool,
    ) -> Option<bool> {
        let term = self.parse(e, rhs);
        self.definitions[id] = term;
        if !packed {
            self.assigned.push(term?);
        }
        Some(term.is_some())
    }

    pub(super) fn check_definitions(&mut self, e: &mut Emitter, index: Span, tail: Block) {
        // An overwritten selector still has observable overflow checks.
        for term in std::mem::take(&mut self.assigned) {
            self.evaluate(term, e, index, tail);
        }
    }

    fn parse(&mut self, e: &Emitter, x: &Expr) -> Option<Term> {
        let axis = match x {
            Expr::Scalar(id) if Some(*id) == self.counter => Axis::Counter,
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
            Expr::Literal(..) => Axis::Constant(bounds::literal(x)?),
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
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(self.intern(axis))
    }

    // Leave the affine coordinates in the ordinary span proof. A
    // varying selector supplies a checked offset from position one.
    pub(super) fn indexed(&mut self, e: &Emitter, at: &[Expr]) -> Option<(Location, Indices)> {
        let mut indices = [None; 2];
        let mut axis = |d: usize| {
            let x = at.get(d)?;
            if let Some(term) = self.parse(e, x) {
                return Some(term);
            }
            let Expr::Element(id, selectors) = x else {
                return None;
            };
            if self.effects.writes(*id) || !matches!(e.locals[*id].kind, INTEGER | DOUBLE) {
                return None;
            }
            e.locals[*id].buffer?;
            indices[d] = Some((*id, self.location(e, selectors)?));
            Some(self.intern(Axis::Constant(1)))
        };
        let row = axis(0)?;
        let column = match at.len() {
            1 => None,
            2 => Some(axis(1)?),
            _ => return None,
        };
        Some((Location { row, column }, indices))
    }

    pub(super) fn location(&mut self, e: &Emitter, at: &[Expr]) -> Option<Location> {
        let (row, column) = match at {
            [i] => (self.parse(e, i)?, None),
            [i, j] => (self.parse(e, i)?, Some(self.parse(e, j)?)),
            _ => return None,
        };
        Some(Location { row, column })
    }

    // Evaluate only terms actually needed for addresses. A nonintegral
    // double used solely as data has no bearing on the index proof.
    fn evaluate(&mut self, term: Term, e: &mut Emitter, index: Span, tail: Block) -> Span {
        if let Some(span) = self.nodes[term.id].1 {
            return span;
        }
        let axis = self.nodes[term.id].0;
        let span = match axis {
            Axis::Counter => index,
            Axis::Element(id, location) => {
                e.read(id);
                let offset = self.span(location, e, index, id, tail).first;
                if self.effects.writes(id) {
                    self.selectors.push((id, offset));
                }
                let address = e.element_address(id, offset);
                let x = e.load_element(id, address);
                let (n, valid) = e.whole_number(x.0);
                e.loop_test(valid, tail);
                Span::constant(e, n)
            }
            Axis::Constant(n) => {
                let value = e.b.ins().iconst(I64, n);
                Span::constant(e, value)
            }
            Axis::Scalar(id) => {
                let local = e.locals[id];
                let value = if let Some(i) = local.index {
                    i.one_based
                } else {
                    e.read(id);
                    let x = e.scalar_value(local);
                    let (n, valid) = e.whole_number(x);
                    e.loop_test(valid, tail);
                    n
                };
                Span::constant(e, value)
            }
            Axis::Size(id, dim) => {
                e.read(id);
                let n = e.dim(id, dim);
                if dim != offset_of!(Slot, len) {
                    let matrix = e.dim(id, offset_of!(Slot, matrix));
                    e.loop_test(matrix, tail);
                }
                Span::constant(e, n)
            }
            Axis::Add(a, b) | Axis::Sub(a, b) | Axis::Mul(a, b) => {
                let x = self.evaluate(a, e, index, tail);
                let y = self.evaluate(b, e, index, tail);
                let result = match axis {
                    Axis::Add(..) => x.add(e, y),
                    Axis::Sub(..) => Span {
                        first: e.b.ins().isub(x.first, y.first),
                        last: e.b.ins().isub(x.last, y.last),
                        step: e.b.ins().isub(x.step, y.step),
                    },
                    _ if a.fixed => y.scale(e, x.first),
                    _ => x.scale(e, y.first),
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
        span
    }

    pub(super) fn span(
        &mut self,
        location: Location,
        e: &mut Emitter,
        index: Span,
        id: usize,
        tail: Block,
    ) -> Span {
        let mut offset = |axis, dim| {
            let mut x = self.evaluate(axis, e, index, tail);
            x.first = e.b.ins().iadd_imm_s(x.first, -1);
            x.last = e.b.ins().iadd_imm_s(x.last, -1);
            // A counter copied through a local may have no direct bounds
            // proof for this buffer. Check each dimension at its use.
            let limit = e.dim(id, dim);
            for v in [x.first, x.last] {
                let fits = e.b.ins().icmp(I::UnsignedLessThan, v, limit);
                e.loop_test(fits, tail);
            }
            x
        };
        let Some(col) = location.column else {
            return offset(location.row, offset_of!(Slot, len));
        };
        let row = offset(location.row, offset_of!(Slot, rows));
        let column = offset(col, offset_of!(Slot, cols));
        let rows = e.dim(id, offset_of!(Slot, rows));
        column.scale(e, rows).add(e, row)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Location {
    row: Term,
    column: Option<Term>,
}

pub(super) type Indices = [Option<(usize, Location)>; 2];

impl Location {
    pub(super) fn dimension(&self, axis: usize) -> usize {
        match (self.column, axis) {
            (None, _) => offset_of!(Slot, len),
            (Some(_), 0) => offset_of!(Slot, rows),
            _ => offset_of!(Slot, cols),
        }
    }

    pub(super) fn fixed(&self) -> bool {
        self.row.fixed && self.column.is_none_or(|c| c.fixed)
    }

    pub(super) fn unit(&self) -> bool {
        self.row.unit && self.column.is_none_or(|c| c.fixed)
    }

    // Only a unit step towards the output makes this neighbour the
    // previous result. In the other direction it remains an ordinary read.
    pub(super) fn scan_step(&self, other: &Self) -> Option<i64> {
        let step = if self.row == other.row && self.row.fixed {
            self.column?.shift? - other.column?.shift?
        } else {
            self.distance(other)?
        };
        (step.abs() == 1).then_some(step)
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

    fn add(self, e: &mut Emitter, other: Self) -> Self {
        Self {
            first: e.b.ins().iadd(self.first, other.first),
            last: e.b.ins().iadd(self.last, other.last),
            step: e.b.ins().iadd(self.step, other.step),
        }
    }
}
