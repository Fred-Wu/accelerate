//! Emit counted traversals over zero-based, half-open spans. The caller
//! determines which iterations are independent and handles any scalar tail.
use super::{Emitter, I, InstBuilder, Value, variable};

// Estimate the cost of one copy independently of its logical step. Allow
// headroom for temporaries on targets with sixteen vector registers.
pub(super) struct LoopCost {
    pub operations: usize,
    pub loads: usize,
    pub live: usize,
}

impl LoopCost {
    pub(super) fn factor(self) -> i64 {
        // A compact body can hide loop control. Larger copies tend to
        // spill registers or add compilation work for little benefit.
        const MAX_WORK: usize = 32;
        const MAX_REGISTERS: usize = 14;
        for copies in [4, 2] {
            if (self.operations + self.loads) * copies <= MAX_WORK
                && self.live + self.loads * copies <= MAX_REGISTERS
            {
                return copies as i64;
            }
        }
        1
    }
}

impl Emitter<'_, '_> {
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
            .factor()
        };
        assert_eq!(factor(5, 3, 2), 4);
        assert_eq!(factor(6, 3, 2), 2);
        assert_eq!(factor(5, 3, 3), 2);
        assert_eq!(factor(14, 3, 2), 1);
        assert_eq!(factor(6, 5, 5), 1);
    }
}
