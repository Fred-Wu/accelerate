//! Emit counted traversals over zero-based, half-open spans. The caller
//! determines which iterations are independent and handles any scalar tail.
use super::{Emitter, I, InstBuilder, Value, variable};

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

    // For a proven nonempty span, the body dominates the exit. The caller
    // must advance monotonically to stop, including on a partial last block.
    pub(super) fn nonempty_loop(
        &mut self,
        start: Value,
        stop: Value,
        emit: impl FnOnce(&mut Self, Value) -> Option<Value>,
    ) -> Option<()> {
        let position = variable(self.b, start);
        let top = self.loop_header();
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
        self.nonempty_loop(start, stop, |this, i| {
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
        self.nonempty_loop(start, stop, |this, first| {
            let next = this.b.ins().iadd(first, step);
            let end = this.b.ins().umin(next, stop);
            emit(this, (first, end))?;
            Some(end)
        })
    }
}
