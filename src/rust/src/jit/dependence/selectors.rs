//! Check invariant selectors against the actual destination at invocation.
use super::{Emitter, I, InstBuilder, Slot, Value};
use crate::ir::Selectors;
use std::mem::offset_of;

impl Selectors<'_> {
    // Map both linear and matrix selectors into the destination rectangle,
    // including any separately updated row in the same columns.
    pub(in crate::jit) fn outside(
        &self,
        e: &mut Emitter,
        dst: usize,
        rows: Value,
        columns: std::ops::Range<Value>,
        extra_row: Option<Value>,
    ) -> Option<Option<Value>> {
        let mut safe = None;
        for &(id, at) in &self.0 {
            if id != dst {
                continue;
            }
            let pos = e.sequence_index(id, at)?;
            let pitch = e.dim(id, offset_of!(Slot, rows));
            e.guard(pitch);
            let row = e.b.ins().urem(pos, pitch);
            let col = e.b.ins().udiv(pos, pitch);
            let mut below = e.b.ins().icmp(I::UnsignedGreaterThanOrEqual, row, rows);
            if let Some(extra) = extra_row {
                let separate = e.b.ins().icmp(I::NotEqual, row, extra);
                below = e.b.ins().band(below, separate);
            }
            let left = e.b.ins().icmp(I::UnsignedLessThan, col, columns.start);
            let right =
                e.b.ins()
                    .icmp(I::UnsignedGreaterThanOrEqual, col, columns.end);
            let sides = e.b.ins().bor(left, right);
            let clear = e.b.ins().bor(below, sides);
            safe = Some(match safe {
                None => clear,
                Some(prior) => e.b.ins().band(prior, clear),
            });
        }
        Some(safe)
    }
}
