//! A subscript is affine when every product has at least one invariant
//! factor. Check both endpoints of each intermediate expression so integer
//! overflow or rounding cannot invalidate the linear progression.
use super::Induction;
use super::dyadic::SHIFT;
use super::{Block, Effects, Emitter, Expr, F64, Fixed, I, I64, InstBuilder, Number, Slot, Value};
use crate::{
    DOUBLE, INTEGER, LOGICAL,
    functions::Arithmetic,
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
    Element(usize, Location, usize),
    Constant(i64, i32),
    Invariant(usize),
    Scalar(usize),
    Size(usize, usize),
    Add(Term, Term),
    Sub(Term, Term),
    Mul(Term, Term),
    Div(Term, Term),
    Floor(Arithmetic, Term, Term),
}

pub(super) struct Terms<'a> {
    pub(super) fixed: Fixed<'a>,
    counter: usize,
    pub(super) induction: Induction,
    pub(super) scale: Option<Value>,
    effects: Effects,
    definitions: Vec<Option<(Term, i32)>>,
    prepared: Vec<(&'a Expr, Term)>,
    nodes: Vec<(Axis, Option<Span>)>,
    positions: Vec<Option<Span>>,
    pub(super) selectors: Vec<super::Selector>,
    pub(super) statement: usize,
}

impl<'a> Terms<'a> {
    pub(super) fn new(
        counter: usize,
        effects: Effects,
        slots: usize,
        fixed: Fixed<'a>,
        induction: Induction,
    ) -> Self {
        Self {
            counter,
            induction,
            scale: None,
            fixed,
            effects,
            definitions: vec![None; slots],
            prepared: Vec::new(),
            nodes: Vec::new(),
            positions: Vec::new(),
            selectors: Vec::new(),
            statement: 0,
        }
    }

    fn intern(&mut self, axis: Axis) -> Term {
        // Canonicalise equivalent shifts before allocating registers. The
        // arithmetic checks on non-literal intermediate terms stay intact.
        let axis = match axis {
            Axis::Add(a, b) | Axis::Sub(a, b)
                if matches!(self.nodes[b.id].0, Axis::Constant(0, INTEGER)) =>
            {
                return a;
            }
            Axis::Add(a, b) if matches!(self.nodes[a.id].0, Axis::Constant(0, INTEGER)) => {
                return b;
            }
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
                self.positions.push(None);
                self.nodes.len() - 1
            });
        let (fixed, unit, shift) = match axis {
            Axis::Counter => (false, true, Some(0)),
            Axis::Add(a, b)
            | Axis::Sub(a, b)
            | Axis::Mul(a, b)
            | Axis::Div(a, b)
            | Axis::Floor(_, a, b) => {
                let shift = match (self.nodes[a.id].0, self.nodes[b.id].0, axis) {
                    (Axis::Counter, Axis::Constant(n, _), Axis::Add(..))
                    | (Axis::Constant(n, _), Axis::Counter, Axis::Add(..)) => Some(n),
                    (Axis::Counter, Axis::Constant(n, _), Axis::Sub(..)) => Some(-n),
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

    pub(super) fn define(&mut self, e: &Emitter, id: usize, rhs: &'a Expr, kind: i32) -> bool {
        // A non-affine assignment kills the previous definition.
        self.definitions[id] = self.parse(e, rhs).map(|term| (term, kind));
        self.definitions[id].is_some()
    }

    // A quotient used as data (including an index local) must use the
    // definition visible at that statement. Element subscripts are
    // already captured separately by location().
    pub(super) fn capture(&mut self, e: &Emitter, x: &'a Expr) -> Option<()> {
        match x {
            Expr::Call(target, args) => {
                if self.fixed.lookup(x).is_some() {
                    return Some(());
                }
                if matches!(
                    target.arithmetic,
                    Some(Arithmetic::Quotient | Arithmetic::Remainder)
                ) {
                    let term = self.parse(e, x)?;
                    self.prepared.push((x, term));
                } else {
                    for arg in args {
                        self.capture(e, arg)?;
                    }
                }
            }
            Expr::Unary(_, x) => self.capture(e, x)?,
            Expr::Binary(_, a, b) => {
                self.capture(e, a)?;
                self.capture(e, b)?;
            }
            _ => {}
        }
        Some(())
    }

    pub(super) fn prepared(
        &mut self,
        e: &mut Emitter,
        x: &Expr,
        index: Span,
        tail: Block,
    ) -> Option<(Span, Option<Value>)> {
        let term = self
            .prepared
            .iter()
            .find(|(expr, _)| std::ptr::eq(*expr, x))?
            .1;
        let value = self.evaluate(term, e, index, tail)?;
        if value.double(e) {
            let scale = e.b.ins().f64const(1.0 / (1_i64 << SHIFT) as f64);
            Some((value.ticks(e, tail), Some(scale)))
        } else {
            Some((value, None))
        }
    }

    fn parse(&mut self, e: &Emitter, x: &'a Expr) -> Option<Term> {
        let axis = match x {
            Expr::Scalar(id) if *id == self.counter && self.definitions[*id].is_none() => {
                match self.induction {
                    Induction::Elements(_) => return None,
                    _ => Axis::Counter,
                }
            }
            Expr::Scalar(id) if self.effects.writes(*id) => {
                return self.definitions[*id].map(|d| d.0);
            }
            Expr::Scalar(id) => {
                let l = e.locals[*id];
                if l.index.is_none()
                    && (l.buffer.is_some() || !matches!(l.kind, DOUBLE | INTEGER | LOGICAL))
                {
                    return None;
                }
                Axis::Scalar(*id)
            }
            Expr::Element(id, _)
                if self.effects.writes(*id)
                    && let Some(version) = self.fixed.lookup(x) =>
            {
                Axis::Invariant(version)
            }
            Expr::Element(id, at) if matches!(e.locals[*id].kind, INTEGER | DOUBLE | LOGICAL) => {
                let location = self.location(e, at)?;
                if !location.fixed() {
                    return None;
                }
                Axis::Element(*id, location, self.statement)
            }
            Expr::Size(op, id) if e.locals[*id].buffer.is_some() => {
                Axis::Size(*id, size_offset(op)?)
            }
            Expr::Literal(_, kind) if let Some(n) = bounds::literal(x) => Axis::Constant(n, *kind),
            // Invariant numeric calls, min/max and other stable
            // subexpressions use the ordinary checked scalar evaluator.
            Expr::Literal(..) | Expr::Unary(..) | Expr::Call(..) | Expr::Binary(..)
                if let Some(id) = self.fixed.lookup(x) =>
            {
                Axis::Invariant(id)
            }
            Expr::Call(target, args)
                if let [x, y] = args.as_slice()
                    && let Some(op @ (Arithmetic::Quotient | Arithmetic::Remainder)) =
                        target.arithmetic =>
            {
                let a = self.parse(e, x)?;
                let b = self.parse(e, y)?;
                if !b.fixed {
                    return None;
                }
                Axis::Floor(op, a, b)
            }
            Expr::Unary(op, x) if op == "+" => return self.parse(e, x),
            Expr::Unary(op, x) if op == "-" => {
                Axis::Sub(self.intern(Axis::Constant(0, INTEGER)), self.parse(e, x)?)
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
        // A logical operand in arithmetic contributes zero or one. A
        // logical subscript itself has R's selection and recycling rules.
        let mut index = |x: &'a Expr| {
            let logical = match x {
                Expr::Scalar(i) if *i == self.counter => false,
                Expr::Scalar(i) if self.effects.writes(*i) => self.definitions[*i]?.1 == LOGICAL,
                Expr::Scalar(i) | Expr::Element(i, _) => e.locals[*i].kind == LOGICAL,
                Expr::Literal(_, LOGICAL) => true,
                Expr::Unary(op, _) => !matches!(op.as_str(), "+" | "-"),
                Expr::Binary(op, _, _) => {
                    !matches!(op.as_str(), "+" | "-" | "*" | "/" | "min" | "max")
                }
                _ => false,
            };
            if logical {
                return None;
            }
            self.parse(e, x)
        };
        let (row, column) = match at {
            [i] => (index(i)?, None),
            [i, j] => (index(i)?, Some(index(j)?)),
            _ => return None,
        };
        Some(Location { row, column })
    }

    fn numeric(&mut self, axis: Axis, e: &mut Emitter, index: Span, tail: Block) -> Option<Number> {
        match axis {
            Axis::Element(id, location, statement) => {
                e.read(id);
                let offset = self.span(location, e, index, id, tail)?.first;
                if self.effects.writes(id) {
                    self.selectors.push(super::Selector {
                        id,
                        pos: offset,
                        read: statement,
                        source: None,
                    });
                }
                let address = e.element_address(id, offset);
                Some(e.load_element(id, address))
            }
            Axis::Invariant(i) => e.prove(tail, |e| self.fixed.evaluate(i, e, &mut self.selectors)),
            Axis::Scalar(id) => {
                let local = e.locals[id];
                if let Some(i) = local.index {
                    Some(Number(e.b.ins().fcvt_from_sint(F64, i.one_based), INTEGER))
                } else {
                    e.read(id);
                    Some(Number(e.scalar_value(local), local.kind))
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
            Axis::Counter if matches!(self.induction, Induction::Double) => {
                index.doubles(e, self.scale?)
            }
            Axis::Counter => index,
            Axis::Element(..) | Axis::Invariant(_) | Axis::Scalar(_) => {
                let Number(x, kind) = self.numeric(axis, e, index, tail)?;
                if kind == DOUBLE {
                    Span::fixed_double(e, x)
                } else {
                    let (n, valid) = e.whole_number(x);
                    e.loop_test(valid, tail);
                    Span::constant(e, n)
                }
            }
            Axis::Constant(n, DOUBLE) => {
                let x = e.b.ins().f64const(n as f64);
                Span::fixed_double(e, x)
            }
            Axis::Constant(n, _) => {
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
            _ => self.operation(axis, e, index, tail, false)?,
        };
        self.nodes[term.id].1 = Some(span);
        Some(span)
    }

    // Each operation has its own R promotion point. In particular a
    // subsequent double operand cannot hide an earlier integer overflow.
    fn operation(
        &mut self,
        axis: Axis,
        e: &mut Emitter,
        index: Span,
        tail: Block,
        final_sum: bool,
    ) -> Option<Span> {
        let (a, b) = match axis {
            Axis::Add(a, b)
            | Axis::Sub(a, b)
            | Axis::Mul(a, b)
            | Axis::Div(a, b)
            | Axis::Floor(_, a, b) => (a, b),
            _ => return None,
        };
        let x = self.evaluate(a, e, index, tail)?;
        let y = self.evaluate(b, e, index, tail)?;
        if x.double(e) || y.double(e) || matches!(axis, Axis::Div(..)) {
            let x = x.promote(e);
            let y = y.promote(e);
            return match axis {
                Axis::Add(..) | Axis::Sub(..) => {
                    let rhs = if matches!(axis, Axis::Sub(..)) {
                        y.map(|v| e.b.ins().fneg(v))
                    } else {
                        y
                    };
                    x.sum(e, rhs, (!final_sum).then_some(tail))
                }
                Axis::Mul(..) if a.fixed => y.scaled_by(e, x, false, tail),
                Axis::Mul(..) => x.scaled_by(e, y, false, tail),
                Axis::Div(..) => x.scaled_by(e, y, true, tail),
                Axis::Floor(op, ..) => {
                    let x = x.ticks(e, tail);
                    let y = y.ticks(e, tail);
                    let result = x.floor(e, y.first, op, true, tail);
                    e.exact_progression(result.first, result.last, result.step, tail);
                    let scale = e.b.ins().f64const(1.0 / (1_i64 << SHIFT) as f64);
                    Some(result.doubles(e, scale))
                }
                _ => None,
            };
        }
        let result = match axis {
            Axis::Add(..) => x.add(e, y),
            Axis::Sub(..) => Span {
                first: e.b.ins().isub(x.first, y.first),
                last: e.b.ins().isub(x.last, y.last),
                step: e.b.ins().isub(x.step, y.step),
            },
            Axis::Floor(op, ..) => x.floor(e, y.first, op, false, tail),
            Axis::Mul(..) if a.fixed => y.scale(e, x.first),
            Axis::Mul(..) => x.scale(e, y.first),
            _ => return None,
        };
        for v in [result.first, result.last] {
            let abs = e.b.ins().iabs(v);
            let fits =
                e.b.ins()
                    .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
            e.loop_test(fits, tail);
        }
        Some(result)
    }

    // A final sum with a stable offset may round to an integer.
    // Every exact sum differs from the smallest by integral steps.
    // At larger positive positions floating-point spacing cannot
    // decrease. All intermediate operations still need exact proofs.
    fn positions(&mut self, term: Term, e: &mut Emitter, index: Span, tail: Block) -> Option<Span> {
        if let Some(span) = self.positions[term.id] {
            return Some(span);
        }
        let axis = self.nodes[term.id].0;
        let mut span = match axis {
            Axis::Add(a, b) | Axis::Sub(a, b) if a.fixed != b.fixed => {
                self.operation(axis, e, index, tail, true)?
            }
            _ => self.evaluate(term, e, index, tail)?,
        };
        if span.double(e) {
            span = span.map(|v| {
                let (n, whole) = e.whole_number(v);
                e.loop_test(whole, tail);
                n
            });
        }
        self.positions[term.id] = Some(span);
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
            let mut x = self.positions(axis, e, index, tail)?;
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
    pub(super) fn map(self, mut f: impl FnMut(Value) -> Value) -> Self {
        Self {
            first: f(self.first),
            last: f(self.last),
            step: f(self.step),
        }
    }

    fn double(self, e: &Emitter) -> bool {
        e.b.func.dfg.value_type(self.first) == F64
    }

    fn promote(self, e: &mut Emitter) -> Self {
        if self.double(e) {
            self
        } else {
            self.map(|v| e.b.ins().fcvt_from_sint(F64, v))
        }
    }

    fn fixed_double(e: &mut Emitter, value: Value) -> Self {
        Self {
            first: value,
            last: value,
            step: e.b.ins().f64const(0.),
        }
    }

    fn constant(e: &mut Emitter, value: Value) -> Self {
        Self {
            first: value,
            last: value,
            step: e.b.ins().iconst(I64, 0),
        }
    }

    // Remove a common binary scale so division and its correction are
    // exact with R's arithmetic even for fractional inputs.
    fn floor(
        self,
        e: &mut Emitter,
        divisor: Value,
        op: Arithmetic,
        scaled: bool,
        tail: Block,
    ) -> Self {
        e.loop_test(divisor, tail);
        let mut x = self;
        let mut d = divisor;
        let mut shift = None;
        if scaled {
            let bits = e.b.ins().bor(x.first, x.step);
            let bits = e.b.ins().bor(bits, d);
            let common = e.b.ins().ctz(bits);
            shift = Some(common);
            d = e.b.ins().sshr(d, common);
            x.first = e.b.ins().sshr(x.first, common);
            x.last = e.b.ins().sshr(x.last, common);
            x.step = e.b.ins().sshr(x.step, common);
            for v in [x.first, x.last, d] {
                let abs = e.b.ins().iabs(v);
                let fits =
                    e.b.ins()
                        .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
                e.loop_test(fits, tail);
            }
        }
        // Signed machine division truncates toward zero. R rounds down.
        let second = e.b.ins().iadd(x.first, x.step);
        let [first, second, last] = [x.first, second, x.last].map(|v| {
            let rem = e.b.ins().srem(v, d);
            let nonzero = e.b.ins().icmp_imm_s(I::NotEqual, rem, 0);
            let signs = e.b.ins().bxor(rem, d);
            let opposite = e.b.ins().icmp_imm_s(I::SignedLessThan, signs, 0);
            let adjust = e.b.ins().band(nonzero, opposite);
            let corrected = e.b.ins().iadd(rem, d);
            e.b.ins().select(adjust, corrected, rem)
        });
        // The line through the first two remainders is congruent to x
        // modulo d at every iteration. If the last remainder lies on it,
        // every point stays inside the legal interval, so none can wrap.
        // Both cross products are bounded by 2 * INT_MAX * (INT_MAX - 1).
        let step = e.b.ins().isub(second, first);
        let delta = e.b.ins().isub(x.last, x.first);
        let change = e.b.ins().isub(last, first);
        let expected = e.b.ins().imul(step, delta);
        let actual = e.b.ins().imul(change, x.step);
        let linear = e.b.ins().icmp(I::Equal, actual, expected);
        e.loop_test(linear, tail);
        if op == Arithmetic::Remainder {
            let span = Span { first, last, step };
            return match shift {
                Some(bits) => Span {
                    first: e.b.ins().ishl(first, bits),
                    last: e.b.ins().ishl(last, bits),
                    step: e.b.ins().ishl(step, bits),
                },
                None => span,
            };
        }
        let mut quotient = |v, r| {
            let n = e.b.ins().isub(v, r);
            e.b.ins().sdiv(n, d)
        };
        let span = Span {
            first: quotient(x.first, first),
            last: quotient(x.last, last),
            step: quotient(x.step, step),
        };
        if scaled {
            let unit = e.b.ins().iconst(I64, 1 << SHIFT);
            span.scale(e, unit)
        } else {
            span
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
