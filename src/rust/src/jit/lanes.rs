//! Scalar and paired doubles in the numeric kernels. Locations describe
//! physical storage. The strategy decides which logical cells share a pair.
use super::{Emitter, F, F64, I64, InstBuilder, MEM, Value, Variable, variable};
use cranelift_codegen::ir::{
    Type,
    types::{F64X2, I64X2},
};

#[derive(Clone, Copy)]
pub(super) enum Cells {
    Scalar(Value, i32),
    Pair(Value, i32),
    // Byte stride between lanes. A single-row tail can have zero stride.
    Strided(Value, Value),
}

impl Cells {
    fn ty(self) -> Type {
        match self {
            Self::Scalar(..) => F64,
            Self::Pair(..) | Self::Strided(..) => F64X2,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Accumulator {
    pub(super) value: Variable,
    dst: Cells,
}

// AArch64 FMAX propagates either NaN in one instruction. x86-64
// uses explicit comparisons and reserves fewer vector registers.
const USE_MAX: bool = cfg!(target_arch = "aarch64");
const MASKS: usize = if USE_MAX { 4 } else { 2 };

pub(super) struct Validity {
    pub(super) active: Option<Value>,
    masks: [Variable; MASKS],
    checks: usize,
}

impl Emitter<'_, '_> {
    pub(super) fn broadcast(&mut self, x: Value) -> Value {
        if self.lane_mask.is_some() {
            self.splat_pair(x)
        } else {
            x
        }
    }

    // Only selected lanes can trigger R recovery, including for an
    // intermediate integer overflow or a comparison that consumes NaN.
    pub(super) fn active_values(&mut self, x: Value) -> Value {
        if let Some(mask) = self.lane_mask.as_ref().and_then(|state| state.active) {
            let zero = self.b.ins().f64const(0.);
            let zero = self.splat_pair(zero);
            self.select_pair(mask, x, zero)
        } else {
            x
        }
    }

    // Only the validity check uses the maximum. Store the original
    // result, preserving signed zeros and infinities.
    pub(super) fn check_lanes(&mut self, x: Value) {
        let x = self.active_values(x);
        if let Some(state) = &mut self.lane_mask {
            let mask = state.masks[state.checks % MASKS];
            state.checks += 1;
            let previous = self.b.use_var(mask);
            let combined = if USE_MAX {
                self.b.ins().fmax(previous, x)
            } else {
                let valid = self.b.ins().fcmp(F::Equal, x, x);
                self.b.ins().band(previous, valid)
            };
            self.b.def_var(mask, combined);
        }
    }

    // A packed expression checks every assignment, even if a later store
    // overwrites that value. Keep the mask local to this traversal.
    pub(super) fn with_pairs(&mut self, emit: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        debug_assert!(self.lane_mask.is_none());
        let initial = if USE_MAX {
            let zero = self.b.ins().f64const(0.);
            self.splat_pair(zero)
        } else {
            let ones = self.b.ins().iconst(I64, -1);
            self.b.ins().splat(I64X2, ones)
        };
        self.lane_mask = Some(Validity {
            active: None,
            masks: std::array::from_fn(|_| variable(self.b, initial)),
            checks: 0,
        });
        let result = emit(self);
        let state = self.lane_mask.take()?;
        result?;

        // The count is determined at emission time. Every executed check,
        // including a partial unrolled tail, contributes to the final guard.
        if state.checks == 0 {
            return Some(());
        }
        let mut valid = self.b.use_var(state.masks[0]);
        for &mask in state.masks.iter().take(state.checks).skip(1) {
            let next = self.b.use_var(mask);
            valid = if USE_MAX {
                self.b.ins().fmax(valid, next)
            } else {
                self.b.ins().band(valid, next)
            };
        }
        if USE_MAX {
            valid = self.b.ins().fcmp(F::Equal, valid, valid);
        }
        let ok = self.b.ins().vall_true(valid);
        self.guard(ok);
        Some(())
    }

    pub(super) fn pair_range(
        &mut self,
        start: Value,
        stop: Value,
        factor: i64,
        mut emit: impl FnMut(&mut Self, Value) -> Option<()>,
    ) -> Option<()> {
        self.with_pairs(|this| {
            this.unrolled_range(start, stop, 2, factor, |this, first, offset| {
                let i = this.b.ins().iadd_imm_s(first, offset);
                emit(this, i)
            })
        })
    }

    pub(super) fn splat_pair(&mut self, x: Value) -> Value {
        self.b.ins().splat(F64X2, x)
    }

    pub(super) fn pair(&mut self, lo: Value, hi: Value) -> Value {
        let lanes = self.b.ins().scalar_to_vector(F64X2, lo);
        self.b.ins().insertlane(lanes, hi, 1)
    }

    pub(super) fn unpack_pair(&mut self, value: Value) -> [Value; 2] {
        [0, 1].map(|lane| self.b.ins().extractlane(value, lane))
    }

    // Inputs use their R storage width. Widen only after checking
    // the missing sentinel, including each lane of a strided pair.
    pub(super) fn load_numeric_cells(&mut self, id: usize, cells: Cells) -> Value {
        if self.locals[id].kind == super::DOUBLE {
            return self.load_cells(cells);
        }
        let (base, high) = match cells {
            Cells::Scalar(base, offset) | Cells::Pair(base, offset) => {
                let lo = self.b.ins().iadd_imm_s(base, i64::from(offset));
                let hi = matches!(cells, Cells::Pair(..)).then(|| self.b.ins().iadd_imm_s(lo, 4));
                (lo, hi)
            }
            Cells::Strided(base, stride) => (base, Some(self.b.ins().iadd(base, stride))),
        };
        let mut load = |addr| {
            let x = self.load_element(id, addr);
            self.require_value(x);
            x.0
        };
        let lo = load(base);
        if let Some(high) = high {
            let hi = load(high);
            self.pair(lo, hi)
        } else {
            lo
        }
    }

    pub(super) fn load_cells(&mut self, cells: Cells) -> Value {
        match cells {
            Cells::Scalar(base, offset) | Cells::Pair(base, offset) => {
                self.b.ins().load(cells.ty(), MEM, base, offset)
            }
            Cells::Strided(base, stride) => {
                let high = self.b.ins().iadd(base, stride);
                let lo = self.b.ins().load(F64, MEM, base, 0);
                let hi = self.b.ins().load(F64, MEM, high, 0);
                self.pair(lo, hi)
            }
        }
    }

    pub(super) fn store_cells(&mut self, cells: Cells, value: Value) {
        debug_assert_eq!(cells.ty(), self.b.func.dfg.value_type(value));
        match cells {
            Cells::Scalar(base, offset) | Cells::Pair(base, offset) => {
                self.b.ins().store(MEM, value, base, offset);
            }
            Cells::Strided(base, stride) => {
                let [lo, hi] = self.unpack_pair(value);
                let high = self.b.ins().iadd(base, stride);
                self.b.ins().store(MEM, lo, base, 0);
                self.b.ins().store(MEM, hi, high, 0);
            }
        }
    }

    // A reduction can seed the register from a literal on its first block
    // and resume from the same destination on subsequent blocks.
    pub(super) fn accumulator(&mut self, dst: Cells) -> Accumulator {
        Accumulator {
            value: self.b.declare_var(dst.ty()),
            dst,
        }
    }

    pub(super) fn resume_accumulator(&mut self, acc: Accumulator) {
        let initial = self.load_cells(acc.dst);
        self.b.def_var(acc.value, initial);
    }

    // Retain the order across passes, even with contraction enabled.
    pub(super) fn accumulate(
        &mut self,
        acc: Accumulator,
        x: Value,
        y: Value,
        ops: crate::ir::FoldOps,
    ) {
        let prior = self.b.use_var(acc.value);
        let update = ops.emit(self.b, self.arithmetic, prior, x, y);
        self.b.def_var(acc.value, update);
    }

    // Only for recurrences that propagate NaN to the end of the fold.
    pub(super) fn store_reduction(&mut self, acc: Accumulator) {
        let value = self.b.use_var(acc.value);
        let ok = match acc.dst {
            Cells::Scalar(..) => self.b.ins().fcmp(F::Ordered, value, value),
            Cells::Pair(..) | Cells::Strided(..) => {
                let valid = self.b.ins().fcmp(F::Equal, value, value);
                self.b.ins().vall_true(valid)
            }
        };
        self.guard(ok);
        self.store_cells(acc.dst, value);
    }

    // General packed expressions have already checked every assignment.
    pub(super) fn store_prechecked(&mut self, acc: Accumulator) {
        let value = self.b.use_var(acc.value);
        self.store_cells(acc.dst, value);
    }
}
