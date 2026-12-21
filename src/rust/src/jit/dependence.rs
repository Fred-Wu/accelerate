//! Prove that adjacent iterations of a bounded loop are independent.
//! Each array has a single subscript pattern. A scalar may be an input
//! or an iteration-local temporary, never a loop-carried accumulator.
use super::simd::{Input, Output, Plan};
use super::{DOUBLE, Emitter, Expr, I64, InstBuilder, Slot, Stmt, UNBOUND, Value, bounds};
use std::mem::offset_of;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Location {
    shift: i64,
    column: Option<usize>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Usage {
    location: Option<Location>,
    input: bool,
    written: bool,
}

impl Usage {
    fn access(
        &mut self,
        e: &Emitter,
        counter: usize,
        id: usize,
        at: &[Expr],
        write: bool,
    ) -> Option<()> {
        let local = e.locals[id];
        if id == counter || local.index.is_some() {
            return None;
        }
        if at.is_empty() {
            if local.buffer.is_some()
                || (write && self.input)
                || !(local.kind == DOUBLE || (local.kind == UNBOUND && (write || self.written)))
            {
                return None;
            }
        } else {
            if local.kind != DOUBLE || local.buffer.is_none() {
                return None;
            }
            // The bounds scan proves this entire shifted row range. A
            // surrounding for index is fixed throughout the inner loop.
            let column = match at {
                [_] => None,
                [_, Expr::Scalar(j)] if *j != counter && e.locals[*j].index.is_some() => Some(*j),
                _ => return None,
            };
            let (index, shift) = bounds::shifted(&at[0])?;
            let location = Location { shift, column };
            if index != counter || self.location.is_some_and(|old| old != location) {
                return None;
            }
            self.location = Some(location);
        }
        self.input |= !write && !self.written;
        self.written |= write;
        Some(())
    }
}

impl Emitter<'_, '_> {
    // On the checked branch of bounded_loop there is no proof for the
    // second lane. Keep all its individual subscript guards.
    pub(super) fn independent<'a>(
        &self,
        counter: usize,
        body: &'a [Stmt],
    ) -> Option<(Plan<'a>, Vec<Usage>)> {
        if self.checked_path || self.counts.is_some() {
            return None;
        }
        let mut slots = vec![Usage::default(); self.locals.len()];
        let plan = Plan::analyze(slots.len(), body, None, |id, at, write| {
            slots[id].access(self, counter, id, at, write).is_some()
        })?;
        slots
            .iter()
            .any(|s| s.written && s.location.is_some())
            .then_some((plan, slots))
    }

    pub(super) fn indexed_prefix(
        &mut self,
        (mut plan, slots): (Plan, Vec<Usage>),
        first: Value,
        stride: Value,
        count: Value,
    ) -> Option<Value> {
        // Descending pairs load at their lower address. Both lanes follow
        // the same layout, including for in-place updates.
        let zero = self.b.ins().iconst(I64, 0);
        let lower = self.b.ins().smin(stride, zero);
        let start = self.b.ins().iadd(first, lower);
        for (id, slot) in slots.into_iter().enumerate() {
            if let Some(location) = slot.location {
                self.read(id);
                let mut index = self.b.ins().iadd_imm_s(start, location.shift - 1);
                if let Some(j) = location.column {
                    let col = self.subscript(&Expr::Scalar(j), id, offset_of!(Slot, cols))?;
                    let rows = self.dim(id, offset_of!(Slot, rows));
                    let offset = self.b.ins().imul(col, rows);
                    index = self.b.ins().iadd(index, offset);
                }
                let base = self.element_address(id, index);
                if slot.input {
                    plan.inputs[id] = Input::Buffer(base);
                }
                if slot.written {
                    plan.outputs.push((id, Output::Buffer(base)));
                }
            } else if slot.input {
                self.read(id);
                plan.inputs[id] = Input::Scalar;
            } else if slot.written {
                plan.outputs.push((id, Output::Last));
            }
        }
        self.simd_prefix(plan, count, stride)
    }
}
