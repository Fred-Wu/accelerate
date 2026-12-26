//! Numeric modes control contraction and reassociation. Only independent sums can be
//! split across lanes. Scans and intermediate stores expose prefix values.
use super::{DOUBLE, Emitter, Expr, I64, InstBuilder, Value, simd, variable};
use cranelift_codegen::ir::{Opcode, ValueDef};

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Arithmetic {
    Strict,
    Ordered,
    #[default]
    Relaxed,
}

impl Arithmetic {
    pub(crate) fn current() -> Self {
        let mode = crate::runtime::option(c"accelerate.numeric.mode");
        match mode.as_str() {
            Some("strict") => Self::Strict,
            Some("ordered") => Self::Ordered,
            _ => Self::default(),
        }
    }

    pub(super) fn fuse(self) -> bool {
        if self == Self::Strict {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        cfg!(target_arch = "aarch64")
    }
}

// Only an explicit product in this expression may be contracted.
// A scalar reference can point at the very same SSA instruction, but
// the R assignment has already rounded that value.
pub(super) fn multiply(x: &super::Expr) -> bool {
    matches!(x,super::Expr::Binary(op,_,_) if op=="*")
}

// A partial sum can carry the sign of each term. Swapping the
// operands of subtraction would also negate the previous accumulator.
pub(super) fn accumulator_term(rhs: &Expr, id: usize) -> Option<(&str, &Expr)> {
    let Expr::Binary(op, a, b) = rhs else {
        return None;
    };
    let acc = |x: &Expr| matches!(x, Expr::Scalar(s) if *s == id);
    match op.as_str() {
        "+" | "-" | "*" if acc(a) => Some((op, b)),
        "+" | "*" if acc(b) => Some((op, a)),
        _ => None,
    }
}

impl Emitter<'_, '_> {
    fn product(&self, value: Value) -> Option<[Value; 2]> {
        let dfg = &self.b.func.dfg;
        let ValueDef::Result(inst, _) = dfg.value_def(value) else {
            return None;
        };
        if dfg.insts[inst].opcode() != Opcode::Fmul {
            return None;
        }
        dfg.inst_args(inst).try_into().ok()
    }

    pub(super) fn ordered_items(
        &mut self,
        value: Value,
        descending: Option<Value>,
        contract: bool,
    ) -> [Value; 2] {
        let unpack = |this: &mut Self, v| {
            let [lo, hi] = this.unpack_pair(v);
            if let Some(d) = descending {
                [
                    this.b.ins().select(d, hi, lo),
                    this.b.ins().select(d, lo, hi),
                ]
            } else {
                [lo, hi]
            }
        };
        if contract
            && self.arithmetic.fuse()
            && let Some([a, b]) = self.product(value)
        {
            let x = unpack(self, a);
            let y = unpack(self, b);
            return [0, 1].map(|i| self.b.ins().fmul(x[i], y[i]));
        }
        unpack(self, value)
    }

    pub(super) fn sum(&mut self, x: Value, y: Value, subtract: bool, inline: [bool; 2]) -> Value {
        if self.arithmetic.fuse() {
            if inline[1]
                && let Some([a, b]) = self.product(y)
            {
                let a = if subtract { self.b.ins().fneg(a) } else { a };
                return self.b.ins().fma(a, b, x);
            }
            if inline[0]
                && let Some([a, b]) = self.product(x)
            {
                let y = if subtract { self.b.ins().fneg(y) } else { y };
                return self.b.ins().fma(a, b, y);
            }
        }
        if subtract {
            self.b.ins().fsub(x, y)
        } else {
            self.b.ins().fadd(x, y)
        }
    }

    // Unroll across independent chains, sharing the packed traversal
    // between sums. Add each original seed exactly once, after the tree.
    pub(super) fn sum_pairs(
        &mut self,
        start: Value,
        limit: Value,
        seeds: &[Value],
        mut terms: impl FnMut(&mut Self, Value) -> Option<Vec<(Value, bool, bool)>>,
    ) -> Option<Vec<Value>> {
        // A missing term must preserve either sign of a zero seed.
        let zero = self.b.ins().f64const(-0.);
        let zero = self.splat_pair(zero);
        let budget = super::range::registers(cfg!(target_arch = "aarch64"));
        let width = if seeds.len() * 5 <= budget {
            4
        } else if seeds.len() * 3 <= budget {
            2
        } else {
            1
        };
        let slots: Vec<_> = seeds
            .iter()
            .map(|_| {
                (0..width)
                    .map(|_| variable(self.b, zero))
                    .collect::<Vec<_>>()
            })
            .collect();
        self.with_pairs(|this| {
            this.unrolled_range(start, limit, 2, width, |this, first, off| {
                let i = this.b.ins().iadd_imm_s(first, off);
                let items = terms(this, i)?;
                if items.len() != slots.len() {
                    return None;
                }
                for ((item, product, subtract), row) in items.into_iter().zip(&slots) {
                    let slot = row[off as usize / 2];
                    let prior = this.b.use_var(slot);
                    let next = this.sum(prior, item, subtract, [false, product]);
                    this.b.def_var(slot, next);
                }
                Some(())
            })
        })?;
        Some(
            slots
                .into_iter()
                .zip(seeds)
                .map(|(row, &seed)| {
                    let mut values = row
                        .into_iter()
                        .map(|v| self.b.use_var(v))
                        .collect::<Vec<_>>();
                    while values.len() > 1 {
                        values = values
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|p| self.b.ins().fadd(p[0], p[1]))
                            .collect();
                    }
                    let [lo, hi] = self.unpack_pair(values[0]);
                    let sum = self.b.ins().fadd(lo, hi);
                    self.b.ins().fadd(seed, sum)
                })
                .collect(),
        )
    }

    pub(super) fn can_sum(&self, plan: &simd::Plan) -> bool {
        self.arithmetic == Arithmetic::Relaxed
            && !plan.folds.is_empty()
            && !plan.uses_prefix
            && plan
                .outputs
                .iter()
                .all(|(_, _, out)| matches!(out, simd::Output::Last))
            && plan.forwards.is_empty()
            && plan.scan.is_none()
            && plan.selection.is_none()
            && plan.folds.iter().all(|f| {
                // indexed_prefix has already isolated any fixed cell in
                // a private local, after checking for conflicting reads.
                f.steps.len() == 1
                    && (f.steps[0].op == "+" || (f.steps[0].op == "-" && !f.steps[0].reversed))
                    && f.saves.is_empty()
                    && self.locals[f.id].kind == DOUBLE
            })
    }

    pub(super) fn sum_folds(
        &mut self,
        mut plan: simd::Plan,
        limit: Value,
        direction: Value,
    ) -> Option<Value> {
        let mut seeds = Vec::new();
        let mut ids = Vec::new();
        for fold in plan.folds.drain(..) {
            let (_, rhs) = plan.statements.iter_mut().find(|(id, _)| *id == fold.id)?;
            *rhs = fold.steps[0].term;
            ids.push((fold.id, multiply(rhs), fold.steps[0].op == "-"));
            seeds.push(self.scalar_value(self.locals[fold.id]));
        }
        let zero = self.b.ins().iconst(I64, 0);
        let descending = self
            .b
            .ins()
            .icmp_imm_s(super::I::SignedLessThan, direction, 0);
        let sums = self.sum_pairs(zero, limit, &seeds, |this, i| {
            let delta = this.b.ins().imul(i, direction);
            // A shared row load can feed several independent sums. Preserve
            // the last value of such temporaries, including descending loops.
            let packed = this.packed_body(&plan, delta, None, false)?;
            for &(reg, id, _) in &plan.outputs {
                let value = this.scalar_value(packed[reg]);
                let [lo, hi] = this.unpack_pair(value);
                let last = this.b.ins().select(descending, lo, hi);
                let mask = this.lane_mask.take();
                this.assign(id, &[], super::Number(last, packed[reg].kind))?;
                this.lane_mask = mask;
            }
            Some(
                ids.iter()
                    .map(|&(id, product, subtract)| {
                        (this.scalar_value(packed[id]), product, subtract)
                    })
                    .collect(),
            )
        })?;
        for ((id, _, _), sum) in ids.into_iter().zip(sums) {
            let checked = self.checked(sum, DOUBLE);
            self.assign(id, &[], checked)?;
        }
        self.add_count(self.simd_elements, limit);
        Some(limit)
    }
}
