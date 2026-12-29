//! Relax arithmetic only for an independent numerical result. An intermediate
//! handed back to R can affect a discrete decision through any later read.
use super::{Plan, WRITE, get_plan, ir, jit::Arithmetic, runtime};
use extendr_api::prelude::*;
use std::rc::Rc;

#[derive(Default)]
pub(super) struct Checks {
    ops: Vec<Symbol>,
    stats: Vec<(Symbol, bool)>,
    inputs: Vec<Symbol>,
}

impl Checks {
    fn valid(&self, frame: &Environment) -> bool {
        (self.ops.is_empty() || runtime::unmasked(&self.ops, frame))
            && self
                .stats
                .iter()
                .all(|(s, q)| runtime::stats_binding(s, *q, frame))
            && self
                .inputs
                .iter()
                .all(|s| runtime::plain_operand(s.as_robj(), frame))
    }
}

impl Plan {
    pub(super) fn arithmetic(&self, frame: &Environment) -> Arithmetic {
        let mode = Arithmetic::current();
        if self.program.strict || mode == Arithmetic::Strict {
            return Arithmetic::Strict;
        }
        match &self.program.scalar {
            Some(s) if !s.dispatch.is_null() => mode,
            None if self.outputs.get().is_some_and(|checks| checks.valid(frame)) => mode,
            _ => Arithmetic::Strict,
        }
    }
}

// Track uses backwards from the results, but check bindings across the whole
// block. Even an initializer before a loop can dispatch an R method.
pub(super) fn link(steps: List) -> Option<()> {
    let mut checks = Checks::default();
    let mut live = Vec::new();
    let mut overwritten = Vec::new();
    let mut independent = Vec::new();
    let steps = steps.as_slice();
    let multiple = steps
        .iter()
        .filter(|x| x.is_external_pointer())
        .nth(1)
        .is_some();
    for step in steps.iter().rev() {
        if let Some(plan) = get_plan(step) {
            let p = &plan.program;
            if !p.users.is_empty() || p.helper.is_some() || p.draws() {
                return None;
            }
            let writes = |s: &Symbol| {
                p.vars
                    .iter()
                    .zip(&p.roles)
                    .any(|(v, r)| v == s && r & WRITE != 0)
            };
            if !p.strict && !live.iter().any(writes) {
                independent.push(plan);
            }
            // A returned slot produced here is checked by the kernel.
            // This does not kill any later read. A loop may run zero times
            // or consume the incoming value before writing the slot.
            checks.inputs.retain(|v| !writes(v));
            for (name, role) in p.vars.iter().zip(&p.roles) {
                if role & WRITE != 0 {
                    overwritten.push(name.clone());
                }
            }
            // Invocation preparation already checks the current kernel.
            if !multiple {
                continue;
            }
            checks.ops.extend_from_slice(&p.ops);
            checks.stats.extend_from_slice(&p.stats);
            // The old counter can still supply the sequence's own bound.
            let reset = match &p.body {
                ir::Stmt::For(i, seq, _)
                    if ir::fixed_sequence(seq, ir::Effects::default().with_counter(*i)) =>
                {
                    Some(*i)
                }
                _ => None,
            };
            for (i, var) in p.vars.iter().enumerate() {
                if Some(i) != reset {
                    live.push(var.clone());
                }
            }
        } else {
            let info = step.as_list()?;
            let ops = info.elt(0).ok()?;
            checks
                .ops
                .extend(ops.as_str_iter()?.map(Symbol::from_string));
            let vars = info.elt(1).ok()?.as_list()?;
            let output = info.elt(2).ok()?;
            if let Some(dest) = output.as_symbol() {
                checks.inputs.retain(|s| *s != dest);
                live.retain(|s| *s != dest);
                overwritten.push(dest);
            }
            for var in vars.values() {
                let name = var.as_symbol()?;
                if !output.is_null() {
                    // A check at loop entry must see the same input that
                    // R used to initialize the slot or size the buffer.
                    if overwritten.contains(&name) {
                        return None;
                    }
                    live.push(name);
                } else {
                    checks.inputs.push(name);
                }
            }
        }
    }
    checks.inputs.extend(live);
    let checks = Rc::new(checks);
    for plan in independent {
        let _ = plan.outputs.set(checks.clone());
    }
    Some(())
}
