//! Value or index of a minimum or maximum. Reject a whole group when no lane
//! beats the incumbent, then visit winning groups in source order.
use super::super::{
    DOUBLE, Emitter, Expr, F, I, INTEGER, InstBuilder, Number, Slot, Stmt, Value, lanes::Cells,
    updates::statements, variable,
};
use std::mem::offset_of;

pub(in crate::jit) struct Extremum<'a> {
    best: usize,
    source: usize,
    column: Option<&'a Expr>,
    incumbent: &'a Expr,
    magnitude: bool,
    indexed: bool,
    greater: bool,
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn extremum<'a>(&self, id: usize, body: &'a Stmt) -> Option<Extremum<'a>> {
        if self.checked_path || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let [Stmt::If(Expr::Binary(op, a, b), yes, None)] = statements(body) else {
            return None;
        };
        let [Stmt::Set(best, at, rhs)] = statements(yes) else {
            return None;
        };
        if *best == id || !at.is_empty() {
            return None;
        }
        let gt = match op.as_str() {
            ">" => true,
            "<" => false,
            _ => return None,
        };
        for (candidate, incumbent, greater) in [(a, b, gt), (b, a, !gt)] {
            let (x, magnitude) = match candidate.as_ref() {
                Expr::Unary(op, x) if op == "abs" => (x, true),
                _ => (candidate, false),
            };
            let Expr::Element(src, left) = x.as_ref() else {
                continue;
            };
            if self.locals[*src].kind != DOUBLE {
                continue;
            }
            let column = match left.as_slice() {
                [Expr::Scalar(i)] if *i == id => None,
                [Expr::Scalar(i), c @ Expr::Scalar(col)]
                    if *i == id && *col != id && col != best =>
                {
                    Some(c)
                }
                _ => continue,
            };
            let indexed = matches!(rhs, Expr::Scalar(i) if *i == id);
            if indexed {
                let other = match incumbent.as_ref() {
                    Expr::Unary(op, y) if magnitude && op == "abs" => y.as_ref(),
                    y if !magnitude => y,
                    _ => continue,
                };
                let Expr::Element(t, right) = other else {
                    continue;
                };
                if self.locals[*best].kind != INTEGER
                    || src != t
                    || !matches!(right.first(), Some(Expr::Scalar(j)) if j == best)
                    || !super::ordered::same_cell(&left[1..], &right[1..])
                {
                    continue;
                }
            } else if self.locals[*best].kind != DOUBLE
                || !matches!(incumbent.as_ref(), Expr::Scalar(t) if t == best)
                || !super::ordered::same_index(candidate, rhs)
            {
                continue;
            }
            return Some(Extremum {
                best: *best,
                source: *src,
                column,
                incumbent,
                magnitude,
                indexed,
                greater,
            });
        }
        None
    }

    pub(in crate::jit) fn extremum_prefix(
        &mut self,
        plan: Extremum,
        first: Value,
        stride: Value,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let Extremum {
            source,
            best,
            column,
            incumbent,
            magnitude,
            indexed,
            greater,
        } = plan;
        let cursor = variable(self.b, start);
        let done = self.b.create_block();
        let ascending = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
        self.loop_test(ascending, done);
        let count = self.b.ins().isub(len, start);
        let (full, stop) = self.full_groups(start, count, 8);
        self.loop_test(full, done);
        let offset = self.b.ins().iadd_imm_s(first, -1);
        let last = self.b.ins().iadd(offset, len);
        let limit = self.dim(
            source,
            if column.is_some() {
                offset_of!(Slot, rows)
            } else {
                offset_of!(Slot, len)
            },
        );
        let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, last, limit);
        self.loop_test(fits, done);
        let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, first, 0);
        self.loop_test(positive, done);
        let base = if let Some(col) = column {
            let c = self.subscript(col, source, offset_of!(Slot, cols))?;
            let index = self.b.ins().imul(c, limit);
            self.b.ins().iadd(index, offset)
        } else {
            offset
        };
        self.read(source);
        let initial = self.expr(incumbent)?;
        self.require_value(initial);
        let initial = initial.0;
        let current = variable(self.b, initial);
        let reject = if greater {
            F::LessThanOrEqual
        } else {
            F::GreaterThanOrEqual
        };
        let better = if greater { F::GreaterThan } else { F::LessThan };
        self.for_range(start, stop, 8, |this, k| {
            let addr = this.b.ins().iadd(base, k);
            let addr = this.element_address(source, addr);
            let mut value = this.b.use_var(current);
            let threshold = this.splat_pair(value);
            let mut mask = None;
            let pairs = [0, 16, 32, 48].map(|off| {
                let x = this.load_cells(Cells::Pair(addr, off));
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
            let begin = this.b.ins().iadd(first, k);
            for (j, pair) in pairs.into_iter().enumerate() {
                let valid = this.b.ins().fcmp(F::Equal, pair, pair);
                let valid = this.b.ins().vall_true(valid);
                this.guard(valid);
                for (lane, v) in this.unpack_pair(pair).into_iter().enumerate() {
                    let take = this.b.ins().fcmp(better, v, value);
                    value = this.b.ins().select(take, v, value);
                    if indexed {
                        let index = this.b.ins().iadd_imm_s(begin, (2 * j + lane) as i64);
                        winner = this.b.ins().select(take, index, winner);
                    }
                }
            }
            this.b.def_var(current, value);
            if indexed {
                this.assign_integer(best, winner)?;
            } else {
                this.assign(best, &[], Number(value, DOUBLE))?;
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
