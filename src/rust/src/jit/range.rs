//! Emit counted traversals over zero-based, half-open spans. The caller
//! determines which iterations are independent and handles any scalar tail.
use super::{
    Emitter, Expr, I, InstBuilder, Slot, Stmt, Value, counted, dependence::Effects, variable,
};
use crate::syntax::Sequence;

// Only inspect values already prepared by the caller. Unknown bounds
// retain the general plan. These estimates never replace a loop guard.
fn number(x: &Expr, slots: &[Slot]) -> Option<f64> {
    let value = match x {
        Expr::Literal(n, _) => *n,
        Expr::Unary(op, x) if op == "-" => -number(x, slots)?,
        Expr::Unary(op, x) if op == "+" => number(x, slots)?,
        Expr::Scalar(id) => slots[*id].scalar,
        Expr::Size(op, id) => match op.as_str() {
            "length" => f64::from(slots[*id].len),
            "nrow" => f64::from(slots[*id].rows),
            "ncol" => f64::from(slots[*id].cols),
            _ => return None,
        },
        _ => return None,
    };
    value.is_finite().then_some(value)
}

pub(super) fn prepared(x: &Expr, slots: &[Slot]) -> Option<i64> {
    let value = number(x, slots)?;
    let n = value as i32;
    (n as f64 == value).then_some(i64::from(n))
}

fn span(seq: &Sequence, slots: &[Slot]) -> Option<u64> {
    let n = |x| prepared(x, slots);
    match seq {
        Sequence::Count(x) => n(x)?.try_into().ok(),
        Sequence::Elements(id) => slots[*id].len.try_into().ok(),
        Sequence::Range(a, b)
        | Sequence::Seq {
            from: a,
            to: b,
            by: None,
            ..
        } => Some(n(a)?.abs_diff(n(b)?) + 1),
        Sequence::Seq {
            from,
            to,
            by: Some(step),
            ..
        } => {
            let step = number(step, slots)?;
            if step == 0. {
                return None;
            }
            let steps = (number(to, slots)? - number(from, slots)?) / step;
            // Allow the same endpoint tolerance as sequence::stepped.
            (0.0..i32::MAX as f64)
                .contains(&steps)
                .then(|| (steps + 1e-10) as u64 + 1)
        }
    }
}

// Estimate a standalone loop once per source site. A schedule for a
// whole nest needs the longest path, while each inner traversal pays
// for its own packed body independently of its siblings.
impl<'a> Emitter<'a, '_> {
    pub(super) fn estimate_visits(
        &mut self,
        stmt: &'a Stmt,
        outer: u64,
        effects: Option<Effects>,
        prior: &mut Vec<&'a Stmt>,
    ) -> Option<u64> {
        let (count, body) = match stmt {
            Stmt::For(_, seq, body) => {
                if effects.is_some_and(|e| !super::jam::fixed_sequence(seq, e)) {
                    return None;
                }
                (span(seq, self.initial_slots)?, body)
            }
            Stmt::While(test, body) => {
                // Each inner invocation needs a fresh, invariant reset.
                let reset = effects.map(|e| (prior.as_slice(), e));
                (
                    counted::span(test.as_ref(), body, self.initial_slots, reset)?,
                    body,
                )
            }
            Stmt::Block(stmts) => {
                let mut longest = Some(outer);
                for s in stmts {
                    let n = self.estimate_visits(s, outer, effects, prior);
                    longest = longest.zip(n).map(|(a, b)| a.max(b));
                    // Braces share the enclosing R bindings.
                    if !matches!(s, Stmt::Block(_)) {
                        prior.push(s);
                    }
                }
                return longest;
            }
            Stmt::If(_, yes, no) => {
                let before = prior.len();
                let a = self.estimate_visits(yes, outer, effects, prior);
                prior.truncate(before);
                let b = match no {
                    Some(no) => self.estimate_visits(no, outer, effects, prior),
                    None => Some(outer),
                };
                prior.truncate(before);
                return Some(a?.max(b?));
            }
            _ => return Some(outer),
        };
        let effects = effects.unwrap_or_else(|| Effects::inspect(std::slice::from_ref(stmt)));
        let visits = self.estimate_visits(
            body,
            outer.saturating_mul(count),
            Some(effects),
            &mut Vec::new(),
        )?;
        self.visits.push((&**body, visits));
        Some(visits)
    }
}

// Leave room for address arithmetic and polling in grouped loops.
pub(super) fn registers(arm64: bool) -> usize {
    if arm64 { 28 } else { 14 }
}

// Estimate the cost of one copy independently of its logical step. Allow
// headroom for temporaries on targets with sixteen vector registers.
pub(super) struct LoopCost {
    pub operations: usize,
    pub loads: usize,
    pub live: usize,
}

impl LoopCost {
    pub(super) fn factor(&self, ordered: bool) -> i64 {
        // A compact body can hide loop control. Larger copies tend to
        // spill registers or add compilation work for little benefit.
        // Ordered folds update the same sums in source order. Two pairs
        // can amortise a poll even with extra live inputs on AArch64.
        let wide = ordered && cfg!(target_arch = "aarch64");
        let work = if wide { 48 } else { 32 };
        for copies in [4, 2] {
            if (!ordered || copies == 2)
                && (self.operations + self.loads) * copies <= work
                && self.live + self.loads * copies <= registers(wide)
            {
                return copies as i64;
            }
        }
        1
    }
}

// A standalone traversal must recover compilation of a second body
// in one call. Reusable kernels still pack each complete pair.
pub(super) fn worth_packing(visits: Option<u64>, operations: usize, streams: usize) -> bool {
    const MIN_WORK: u64 = 1 << 17;
    let work = (operations + streams).max(1) as u64;
    visits.is_none_or(|n| n.saturating_mul(work) > MIN_WORK)
}

impl Emitter<'_, '_> {
    // Tiny standalone nests cannot pay for a second loop ordering.
    pub(super) fn prefer_indexed(&self) -> bool {
        self.compact_updates || self.single_span.is_some_and(|n| n <= 8192)
    }

    // Split off the complete groups of a power-of-two width.
    pub(super) fn full_groups(&mut self, start: Value, count: Value, width: i64) -> (Value, Value) {
        debug_assert!(width > 0 && (width & (width - 1)) == 0);
        let full = self.b.ins().band_imm_s(count, -width);
        (full, self.b.ins().iadd(start, full))
    }

    // A prefix, remainder or complete traversal can be empty. Test before
    // the first load. As with every loop below, the header polls interrupts.
    pub(super) fn for_range(
        &mut self,
        start: Value,
        stop: Value,
        step: i64,
        emit: impl FnOnce(&mut Self, Value) -> Option<()>,
    ) -> Option<()> {
        debug_assert!(step > 0);
        let position = variable(self.b, start);
        let (top, done) = self.start_loop();
        let i = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, i, stop);
        self.loop_test(more, done);
        emit(self, i)?;
        let next = self.b.ins().iadd_imm_s(i, step);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(done);
        Some(())
    }

    // The span is a whole number of power-of-two steps, possibly zero.
    // Emit copies in source order and pass the displacement separately
    // so fixed layouts can fold it into each load. A paired caller owns
    // the odd element.
    pub(super) fn unrolled_range(
        &mut self,
        start: Value,
        stop: Value,
        step: i64,
        factor: i64,
        mut emit: impl FnMut(&mut Self, Value, i64) -> Option<()>,
    ) -> Option<()> {
        if factor == 1 {
            return self.for_range(start, stop, step, |this, i| emit(this, i, 0));
        }
        debug_assert!(matches!(factor, 2 | 4));
        let count = self.b.ins().isub(stop, start);
        let (full, split) = self.full_groups(start, count, step * factor);
        let tail = self.b.create_block();
        self.loop_test(full, tail);
        self.nonempty_loop(start, split, factor, |this, first| {
            for j in 0..factor {
                emit(this, first, j * step)?;
            }
            Some(this.b.ins().iadd_imm_s(first, step * factor))
        })?;
        self.b.ins().jump(tail, &[]);
        self.b.switch_to_block(tail);

        // At most three steps remain. Each low bit selects a group of
        // complete steps with its own poll and no loop back edge.
        if factor == 4 {
            let last = self.b.create_block();
            let two = self.b.ins().band_imm_s(count, 2 * step);
            self.loop_test(two, last);
            self.poll_group(2);
            emit(self, split, 0)?;
            emit(self, split, step)?;
            self.b.ins().jump(last, &[]);
            self.b.switch_to_block(last);
        }
        let done = self.b.create_block();
        let one = self.b.ins().band_imm_s(count, step);
        self.loop_test(one, done);
        self.poll_group(1);
        let final_step = self.b.ins().iadd_imm_s(stop, -step);
        emit(self, final_step, 0)?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(())
    }

    // For a proven nonempty span, the body dominates the exit. The caller
    // must advance monotonically to stop, including on a partial last block.
    pub(super) fn nonempty_loop(
        &mut self,
        start: Value,
        stop: Value,
        factor: i64,
        emit: impl FnOnce(&mut Self, Value) -> Option<Value>,
    ) -> Option<()> {
        let position = variable(self.b, start);
        let top = self.group_header(factor);
        let first = self.b.use_var(position);
        let next = emit(self, first)?;
        self.b.def_var(position, next);
        let done = self.b.ins().icmp(I::Equal, next, stop);
        self.loop_test(done, top);
        Some(())
    }

    // The span is an exact multiple of step.
    pub(super) fn nonempty_range(
        &mut self,
        start: Value,
        stop: Value,
        step: i64,
        emit: impl FnOnce(&mut Self, Value) -> Option<()>,
    ) -> Option<()> {
        debug_assert!(step > 0);
        self.nonempty_loop(start, stop, 1, |this, i| {
            emit(this, i)?;
            Some(this.b.ins().iadd_imm_s(i, step))
        })
    }

    pub(super) fn block_range(
        &mut self,
        start: Value,
        stop: Value,
        step: Value,
        emit: impl FnOnce(&mut Self, (Value, Value)) -> Option<()>,
    ) -> Option<()> {
        self.nonempty_loop(start, stop, 1, |this, first| {
            let next = this.b.ins().iadd(first, step);
            let end = this.b.ins().umin(next, stop);
            emit(this, (first, end))?;
            Some(end)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::LoopCost;

    #[test]
    fn code_size_and_register_pressure_can_independently_limit_unrolling() {
        let factor = |operations, loads, live| {
            LoopCost {
                operations,
                loads,
                live,
            }
            .factor(false)
        };
        assert_eq!(factor(5, 3, 2), 4);
        assert_eq!(factor(6, 3, 2), 2);
        assert_eq!(factor(5, 3, 3), 2);
        assert_eq!(factor(14, 3, 2), 1);
        assert_eq!(factor(6, 5, 5), 1);
    }
}
