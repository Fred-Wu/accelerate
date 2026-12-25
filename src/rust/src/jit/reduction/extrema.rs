//! Index of a minimum or maximum. Reject a whole group when no lane
//! beats the incumbent, then visit winning groups in source order.
use super::super::{
    DOUBLE, Emitter, Expr, F, I, INTEGER, InstBuilder, Slot, Stmt, Value, lanes::Cells,
    updates::statements, variable,
};
use std::mem::offset_of;

pub(in crate::jit) struct Extremum<'a> {
    best: usize,
    source: usize,
    column: Option<&'a Expr>,
    incumbent: &'a Expr,
    magnitude: bool,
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
        let [Stmt::Set(best, at, Expr::Scalar(i))] = statements(yes) else {
            return None;
        };
        if *i != id || *best == id || !at.is_empty() || self.locals[*best].kind != INTEGER {
            return None;
        }
        let gt = match op.as_str() {
            ">" => true,
            "<" => false,
            _ => return None,
        };
        for (candidate, incumbent, greater) in [(a, b, gt), (b, a, !gt)] {
            let (x, y, magnitude) = match (candidate.as_ref(), incumbent.as_ref()) {
                (Expr::Unary(l, x), Expr::Unary(r, y)) if l == "abs" && l == r => (x, y, true),
                _ => (candidate, incumbent, false),
            };
            let (Expr::Element(src, left), Expr::Element(other, right)) = (x.as_ref(), y.as_ref())
            else {
                return None;
            };
            if src != other || self.locals[*src].kind != DOUBLE {
                return None;
            }
            let column = match (left.as_slice(), right.as_slice()) {
                ([Expr::Scalar(i)], [Expr::Scalar(j)]) if *i == id && j == best => None,
                ([Expr::Scalar(i), c @ Expr::Scalar(col)], [Expr::Scalar(j), Expr::Scalar(d)])
                    if *i == id && j == best && col == d && *col != id && col != best =>
                {
                    Some(c)
                }
                _ => continue,
            };
            return Some(Extremum {
                best: *best,
                source: *src,
                column,
                incumbent,
                magnitude,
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
        let initial = self.expr(incumbent)?.0;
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
                    let index = this.b.ins().iadd_imm_s(begin, (2 * j + lane) as i64);
                    let take = this.b.ins().fcmp(better, v, value);
                    value = this.b.ins().select(take, v, value);
                    winner = this.b.ins().select(take, index, winner);
                }
            }
            this.b.def_var(current, value);
            this.assign_integer(best, winner)?;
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
