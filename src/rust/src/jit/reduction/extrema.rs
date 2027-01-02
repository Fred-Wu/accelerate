//! Value or index of a minimum or maximum. Reject a whole group when no lane
//! beats the incumbent, then visit winning groups in source order.
use super::super::{
    DOUBLE, Emitter, Expr, F, I, I64, INTEGER, InstBuilder, Number, Slot, Stmt, Value,
    lanes::Cells, sequence::Items, variable,
};
use crate::ir::{Op, statements};
use std::mem::offset_of;

pub(in crate::jit) struct Extremum<'a> {
    best: usize,
    source: usize,
    fixed: Option<(usize, &'a Expr)>,
    incumbent: &'a Expr,
    magnitude: bool,
    indexed: bool,
    better: F,
    reject: F,
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn extremum<'a>(
        &self,
        id: usize,
        body: &'a [Stmt],
        elements: Option<usize>,
    ) -> Option<Extremum<'a>> {
        if self.checked_path || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let [Stmt::If(Expr::Binary(op, a, b), yes, None)] = body else {
            return None;
        };
        let [Stmt::Set(best, at, rhs)] = statements(yes) else {
            return None;
        };
        if *best == id || !at.is_empty() {
            return None;
        }
        let gt = match *op {
            Op::Gt | Op::Ge => true,
            Op::Lt | Op::Le => false,
            _ => return None,
        };
        for (candidate, incumbent, greater) in [(a, b, gt), (b, a, !gt)] {
            let (x, magnitude) = match candidate.as_ref() {
                Expr::Unary(op, x) if *op == Op::Abs => (x, true),
                _ => (candidate, false),
            };
            let (source, left) = match (x.as_ref(), elements) {
                (Expr::Element(src, at), None) => (*src, at.as_slice()),
                (Expr::Scalar(i), Some(src)) if *i == id => (src, &[][..]),
                _ => continue,
            };
            let constant = |x: &Expr| match x {
                Expr::Scalar(k) => *k != id && k != best,
                Expr::Literal(..) | Expr::Size(..) => true,
                _ => false,
            };
            let fixed = match left {
                [] => None,
                [Expr::Scalar(i)] if *i == id => None,
                [Expr::Scalar(i), col] if *i == id && constant(col) => Some((1, col)),
                [row, Expr::Scalar(i)] if *i == id && constant(row) => Some((0, row)),
                _ => continue,
            };
            let indexed = elements.is_none() && matches!(rhs, Expr::Scalar(i) if *i == id);
            if indexed {
                let other = match incumbent.as_ref() {
                    Expr::Unary(op, y) if magnitude && *op == Op::Abs => y.as_ref(),
                    y if !magnitude => y,
                    _ => continue,
                };
                let Expr::Element(t, right) = other else {
                    continue;
                };
                let axis = usize::from(matches!(fixed, Some((0, _))));
                if !matches!(self.locals[*best].kind, INTEGER | DOUBLE)
                    || source != *t
                    || left.len() != right.len()
                    || !matches!(right[axis], Expr::Scalar(j) if j == *best)
                    || fixed.is_some_and(|(i, x)| !crate::ir::same_index(x, &right[i]))
                {
                    continue;
                }
            } else if self.locals[*best].kind == super::super::UNBOUND
                || !matches!(incumbent.as_ref(), Expr::Scalar(t) if t == best)
                || !crate::ir::same_index(candidate, rhs)
            {
                continue;
            }
            // Strict comparisons keep the first tie. Inclusive ones
            // keep the last, including the sign of a zero value.
            let (better, reject) = match (greater, matches!(op, Op::Ge | Op::Le)) {
                (true, false) => (F::GreaterThan, F::LessThanOrEqual),
                (true, true) => (F::GreaterThanOrEqual, F::LessThan),
                (false, false) => (F::LessThan, F::GreaterThanOrEqual),
                (false, true) => (F::LessThanOrEqual, F::GreaterThan),
            };
            return Some(Extremum {
                best: *best,
                source,
                fixed,
                incumbent,
                magnitude,
                indexed,
                better,
                reject,
            });
        }
        None
    }

    pub(in crate::jit) fn extremum_prefix(
        &mut self,
        plan: Extremum,
        items: Items,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let Extremum {
            source,
            best,
            fixed,
            incumbent,
            magnitude,
            indexed,
            better,
            reject,
        } = plan;
        let cursor = variable(self.b, start);
        let done = self.b.create_block();
        let count = self.b.ins().isub(len, start);
        let (full, stop) = self.full_groups(start, count, 8);
        self.loop_test(full, done);
        let one = self.b.ins().iconst(I64, 1);
        let (first, stride, contiguous) = match items {
            Items::Indices {
                first,
                stride,
                unit,
                ..
            } => (first, stride, unit),
            Items::Elements(_) => (one, one, true),
            Items::Steps { from, to, by, .. } => {
                let mut exact = |x| {
                    let (v, ok) = self.whole_number(x);
                    self.loop_test(ok, done);
                    v
                };
                let first = exact(from);
                exact(to);
                (first, exact(by), false)
            }
        };
        let axis = match fixed {
            Some((0, _)) => offset_of!(Slot, cols),
            Some(_) => offset_of!(Slot, rows),
            None => offset_of!(Slot, len),
        };
        let limit = self.dim(source, axis);
        let last = self.b.ins().iadd_imm_s(stop, -1);
        for k in [start, last] {
            let i = self.index_at(first, stride, k);
            let index = self.b.ins().iadd_imm_s(i, -1);
            let fits = self.b.ins().icmp(I::UnsignedLessThan, index, limit);
            self.loop_test(fits, done);
        }
        let offset = self.b.ins().iadd_imm_s(first, -1);
        let (base, pitch, contiguous) = match fixed {
            Some((0, row)) => {
                let r = self.subscript(row, source, offset_of!(Slot, rows))?;
                let height = self.dim(source, offset_of!(Slot, rows));
                let base = self.index_at(r, height, offset);
                (base, self.b.ins().imul(height, stride), false)
            }
            Some((_, col)) => {
                let c = self.subscript(col, source, offset_of!(Slot, cols))?;
                (self.index_at(offset, limit, c), stride, contiguous)
            }
            None => (offset, stride, contiguous),
        };
        self.read(source);
        let initial = self.expr(incumbent)?;
        self.require_value(initial);
        let initial = initial.0;
        let current = variable(self.b, initial);
        let kind = self.locals[source].kind;
        // Unit strides can load a full group from its low address. Reverse
        // only a winning group, where ties and signed zero are observable.
        let reverse = (contiguous && kind == DOUBLE)
            .then(|| self.b.ins().icmp_imm_s(I::SignedLessThan, stride, 0));
        let base = if let Some(reverse) = reverse {
            let low = self.b.ins().iadd_imm_s(base, -7);
            self.b.ins().select(reverse, low, base)
        } else {
            base
        };
        self.for_range(start, stop, 8, |this, k| {
            let addr = this.index_at(base, pitch, k);
            let addr = this.element_address(source, addr);
            let mut value = this.b.use_var(current);
            let threshold = this.splat_pair(value);
            let mut mask = None;
            let pairs = [0, 2, 4, 6].map(|off| {
                let x = if contiguous && kind == DOUBLE {
                    this.load_cells(Cells::Pair(addr, 8 * off))
                } else {
                    // The two lanes follow R order, including negative
                    // strides. Validate integer NA before taking abs().
                    let bytes = this
                        .b
                        .ins()
                        .imul_imm_s(pitch, if kind == DOUBLE { 8 } else { 4 });
                    let [a, b] = [off, off + 1].map(|lane| {
                        let delta = this.b.ins().imul_imm_s(bytes, i64::from(lane));
                        let p = this.b.ins().iadd(addr, delta);
                        let x = this.load_element(source, p);
                        if kind != DOUBLE {
                            this.require_value(x);
                        }
                        x.0
                    });
                    this.pair(a, b)
                };
                let x = if magnitude { this.b.ins().fabs(x) } else { x };
                let skip = this.b.ins().fcmp(reject, x, threshold);
                mask = Some(match mask {
                    None => skip,
                    Some(m) => this.b.ins().band(m, skip),
                });
                x
            });
            // Unordered lanes fail the skip test and reach the scalar guard.
            let skip = this.b.ins().vall_true(mask?);
            let advance = this.b.create_block();
            let visit = this.b.create_block();
            this.b.ins().brif(skip, advance, &[], visit, &[]);
            this.b.switch_to_block(visit);
            let mut winner = this.b.use_var(this.locals[best].scalar);
            let begin = this.index_at(first, stride, k);
            for (j, pair) in pairs.into_iter().enumerate() {
                let valid = this.b.ins().fcmp(F::Equal, pair, pair);
                let valid = this.b.ins().vall_true(valid);
                this.guard(valid);
                let mut lanes = this.unpack_pair(pair);
                if let Some(reverse) = reverse {
                    let other = this.unpack_pair(pairs[3 - j]);
                    lanes = [0, 1].map(|i| this.b.ins().select(reverse, other[1 - i], lanes[i]));
                }
                for (lane, v) in lanes.into_iter().enumerate() {
                    let take = this.b.ins().fcmp(better, v, value);
                    value = this.b.ins().select(take, v, value);
                    if indexed {
                        let step = this.b.ins().imul_imm_s(stride, (2 * j + lane) as i64);
                        let index = this.b.ins().iadd(begin, step);
                        let index = if this.locals[best].kind == INTEGER {
                            index
                        } else {
                            this.b.ins().fcvt_from_sint(super::super::F64, index)
                        };
                        winner = this.b.ins().select(take, index, winner);
                    }
                }
            }
            this.b.def_var(current, value);
            if indexed {
                this.b.def_var(this.locals[best].scalar, winner);
                this.write(best);
            } else {
                this.assign(best, &[], Number::fixed(value, this.locals[best].kind))?;
            }
            this.b.ins().jump(advance, &[]);
            this.b.switch_to_block(advance);
            Some(())
        })?;
        self.b.def_var(cursor, stop);
        self.add_count(self.simd_elements, full);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(self.b.use_var(cursor))
    }
}
