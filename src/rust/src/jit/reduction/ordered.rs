//! Evaluate independent terms in pairs, then update each scalar in R
//! order. For s <- s + x[i] - y[i] both operations on row i precede
//! either operation on row i + 1.
use super::super::{DOUBLE, Emitter, I64, INTEGER, InstBuilder, LOGICAL, Local, Number, Value};
use crate::ir::{Fold, Op};

impl Emitter<'_, '_> {
    pub(in crate::jit) fn fold_pair(
        &mut self,
        fold: &Fold,
        seed: Local,
        descending: Value,
    ) -> Option<()> {
        let mut acc = Number(self.scalar_value(seed), seed.kind);
        let mut terms = Vec::with_capacity(fold.steps.len());
        for step in &fold.steps {
            let Number(value, kind) = self.expr(step.term)?;
            let product = step.products[usize::from(!step.update.reversed)];
            let items = self.ordered_items(
                value,
                Some(descending),
                product && matches!(step.update.op, Op::Add | Op::Sub),
            );
            terms.push((items, kind));
        }
        let mut first = acc.0;
        for lane in 0..2 {
            if lane == 1 {
                first = acc.0;
                self.save_fold(fold, 0, acc);
            }
            for (n, (step, &(values, kind))) in fold.steps.iter().zip(&terms).enumerate() {
                let item = Number(values[lane], kind);
                // Comparisons can hide an earlier NaN. Arithmetic alone
                // propagates it to the check after the last complete pair.
                if step.update.op.tests_values() {
                    self.require_value(acc);
                    self.require_value(item);
                }
                let (a, b) = if step.update.reversed {
                    (item, acc)
                } else {
                    (acc, item)
                };
                acc = self.infix(&step.update.op, a, b, step.products)?;
                if lane == 1 {
                    self.save_fold(fold, n + 1, acc);
                }
                if step.store {
                    acc = acc.for_cell(seed.kind)?;
                }
            }
            if acc.1 != seed.kind {
                return None;
            }
        }
        // Subsequent expressions consume the exact value at each
        // iteration, including a dependent accumulator or an indexed store.
        let lo = self.b.ins().select(descending, acc.0, first);
        let hi = self.b.ins().select(descending, first, acc.0);
        let pair = self.pair(lo, hi);
        self.locals[fold.id].kind = seed.kind;
        self.b.def_var(self.locals[fold.id].scalar, pair);
        let result = match acc.1 {
            INTEGER => self.b.ins().fcvt_to_sint_sat(I64, acc.0),
            DOUBLE | LOGICAL => acc.0,
            _ => return None,
        };
        self.b.def_var(seed.scalar, result);
        Some(())
    }

    fn save_fold(&mut self, fold: &Fold, n: usize, acc: Number) {
        for &(id, step) in &fold.saves {
            if step == n {
                let last = self.splat_pair(acc.0);
                self.locals[id].kind = acc.1;
                self.b.def_var(self.locals[id].scalar, last);
            }
        }
    }
}
