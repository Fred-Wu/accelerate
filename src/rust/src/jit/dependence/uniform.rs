//! Version a conditional fold by proving that a whole run takes one arm.
//! A failed proof leaves all bindings untouched, including lazy arguments.
use super::{
    DOUBLE, Effects, Emitter, Expr, I, I64, INTEGER, InstBuilder, Items, LOGICAL, Location, Loop,
    Span, Stmt, Terms, Value,
};
use crate::ir::uniform::Guard;
use crate::jit::{
    lanes::Cells,
    simd::{Comparison, Predicate},
};

pub(super) struct Version<'a> {
    pub(super) guard: Guard<'a>,
    pub(super) other: Option<Box<Loop<'a>>>,
    span: Option<(Terms, Location)>,
}

impl<'a> Version<'a> {
    pub(super) fn eligible(
        e: &Emitter,
        id: usize,
        body: &'a [Stmt],
        values: Option<(Items, Value)>,
    ) -> Vec<Self> {
        if !body.iter().any(|s| matches!(s, Stmt::If(..))) {
            return vec![];
        }
        let elements = match values {
            Some((Items::Elements(s), _)) => Some(s),
            None => None,
            _ => return vec![],
        };
        let effects = Effects::inspect(body);
        Guard::inspect(id, body, effects, elements)
            .into_iter()
            .filter_map(|guard| {
                let input = e.locals[guard.input];
                input.buffer?;
                let available = |x: &Expr| match x {
                    Expr::Scalar(s) => {
                        let local = e.locals[*s];
                        !local.needs_init && local.index.is_none() && local.buffer.is_none()
                    }
                    Expr::Literal(..) => true,
                    _ => x.double_literal().is_some(),
                };
                if !matches!(input.kind, DOUBLE | INTEGER | LOGICAL)
                    || !guard.tests.iter().all(|(_, _, x)| available(x))
                {
                    return None;
                }
                let span = if elements.is_some() {
                    None
                } else {
                    if guard.at.iter().any(|x| !effects.invariant(x)) {
                        return None;
                    }
                    let mut terms = Terms::new(Some(id), effects.with_counter(id), e.locals.len());
                    let loc = terms.location(e, guard.at)?;
                    Some((terms, loc))
                };
                Some(Self {
                    guard,
                    span,
                    other: None,
                })
            })
            .collect()
    }

    // The unconditional prefix may define a stream temporary. Every
    // conditional assignment must be an independent fold. No skipped
    // lane can publish a scalar temporary or perform an indexed store.
    fn masked(&self, e: &Emitter, plan: &mut Loop) -> Option<(usize, u64)> {
        let guard = &self.guard;
        let start = guard.conditional?;
        let folds = &plan.plan.folds;
        if guard.tests.is_empty()
            || (guard.opposite && guard.tests.len() != 1)
            || plan.plan.uses_prefix
            || guard.body.len() != start + folds.len()
            || guard.body[..start]
                .iter()
                .any(|s| matches!(s, Stmt::Set(id,..) if folds.iter().any(|f| f.id == *id)))
            || !folds.iter().all(|f| {
                f.members.len() == 1
                    && f.saves.is_empty()
                    && (!guard.opposite
                        || (f.steps.len() == 1
                            && !f.steps[0].reversed
                            && matches!(f.steps[0].op, crate::ir::Op::Add | crate::ir::Op::Sub)))
                    && f.steps.iter().all(|s| s.op.arithmetic())
                    && (f.id >= e.locals.len() || e.locals[f.id].kind == DOUBLE)
            })
            || guard.body[start..]
                .iter()
                .any(|s| !matches!(s,Stmt::Set(id,_,_) if e.locals[*id].kind==DOUBLE))
            || plan.addresses.iter().any(|a| a.usage.first_write.is_some())
        {
            return None;
        }
        // A predicate can be the only use of its input. Give it the
        // same range and dependence checks as any other read-only stream.
        let register = if guard.at.is_empty() {
            plan.plan.inputs[plan.counter] = super::Input::Scalar;
            plan.counter
        } else {
            let location = plan.terms.location(e, guard.at)?;
            let n = plan
                .addresses
                .iter()
                .position(|a| {
                    a.id == guard.input && a.location == location && !a.indirect() && a.usage.input
                })
                .unwrap_or_else(|| {
                    let mut usage = super::Usage::default();
                    usage.record(0, false);
                    plan.addresses.push(super::Access {
                        id: guard.input,
                        location,
                        usage,
                        partition: e.panel.partition(guard.at),
                        indices: [None; 2],
                    });
                    plan.plan.inputs.push(super::Input::Fresh);
                    plan.addresses.len() - 1
                });
            e.locals.len() + plan.cells.len() + n
        };
        Some((register, folds.iter().fold(0, |bits, f| bits | (1 << f.id))))
    }

    pub(super) fn prefix(
        self,
        e: &mut Emitter,
        mut plan: Loop,
        first: Value,
        stride: Value,
        count: Value,
        unit: bool,
    ) -> Option<Value> {
        let masked = self.masked(e, &mut plan);
        let Self { guard, span, other } = self;
        let values = plan.values;
        let miss = e.b.create_block();
        let join = e.b.create_block();
        e.b.append_block_param(join, I64);
        let zero = e.b.ins().iconst(I64, 0);
        let long =
            e.b.ins()
                .icmp_imm_s(I::UnsignedGreaterThanOrEqual, count, 8);
        e.loop_test(long, miss);
        let input = guard.input;
        let narrow = e.locals[input].kind != DOUBLE;
        let (full, _) = e.full_groups(zero, count, 2);
        let steps = e.b.ins().iadd_imm_s(full, -1);
        let delta = e.b.ins().imul(steps, stride);
        let (start, step) = if let Some((mut terms, location)) = span {
            let last = e.b.ins().iadd(first, delta);
            let stream = terms.span(
                location,
                e,
                Span {
                    first,
                    last,
                    step: stride,
                },
                input,
                miss,
            );
            (stream.first, stream.step)
        } else {
            let (_, start) = values?;
            let last = e.b.ins().iadd(start, delta);
            for pos in [start, last] {
                let fits =
                    e.b.ins()
                        .icmp(I::UnsignedLessThan, pos, e.locals[input].buffer?.1);
                e.loop_test(fits, miss);
            }
            (start, stride)
        };
        let limits = guard
            .tests
            .iter()
            .map(|(_, _, x)| {
                let v = match x {
                    Expr::Literal(n, _) => e.b.ins().f64const(*n),
                    Expr::Scalar(s) => e.scalar_value(e.locals[*s]),
                    x => e.b.ins().f64const(x.double_literal().unwrap()),
                };
                e.splat_pair(v)
            })
            .collect::<Vec<_>>();
        let pitch = e.b.ins().imul_imm_s(step, if narrow { 4 } else { 8 });
        let ready = e.b.create_block();
        let tests = guard
            .tests
            .iter()
            .zip(&limits)
            .map(|(&(abs, comparison, _), &limit)| Comparison {
                abs,
                comparison,
                limit,
            })
            .collect::<Vec<_>>();
        let scan = |e: &mut Emitter, contiguous: bool| {
            e.unrolled_range(zero, full, 2, 4, |e, i, off| {
                let i = e.b.ins().iadd_imm_s(i, off);
                let pos = e.index_at(start, step, i);
                let ptr = e.element_address(input, pos);
                let values = if narrow {
                    let hi = e.b.ins().iadd(ptr, pitch);
                    let mut load = |p| {
                        let v = e.load_element(input, p);
                        let missing = e.missing(v);
                        let ok = e.b.ins().icmp_imm_s(I::Equal, missing, 0);
                        e.loop_test(ok, miss);
                        v.0
                    };
                    let a = load(ptr);
                    let b = load(hi);
                    e.pair(a, b)
                } else if contiguous {
                    e.load_cells(Cells::Pair(ptr, 0))
                } else {
                    e.load_cells(Cells::Strided(ptr, pitch))
                };
                let mut mask = None;
                for test in &tests {
                    let valid = test.active(e, values);
                    mask = Some(match mask {
                        Some(m) => e.b.ins().band(m, valid),
                        None => valid,
                    });
                }
                if masked.is_some() {
                    // One active lane proves the fold actually reads its
                    // seed and operands. Completely inactive loops keep
                    // their original promise and dirty-binding behaviour.
                    let any = e.b.ins().vany_true(mask?);
                    let none = e.b.ins().icmp_imm_s(I::Equal, any, 0);
                    e.loop_test(none, ready);
                } else {
                    let valid = e.b.ins().vall_true(mask?);
                    e.loop_test(valid, miss);
                }
                Some(())
            })
        };
        let done = if masked.is_some() { miss } else { ready };
        if narrow {
            scan(e, false)?;
            e.b.ins().jump(done, &[]);
        } else {
            let forward = e.b.ins().icmp_imm_s(I::Equal, step, 1);
            let contiguous = e.b.create_block();
            let strided = e.b.create_block();

            e.b.ins().brif(forward, contiguous, &[], strided, &[]);
            for (block, direct) in [(contiguous, true), (strided, false)] {
                e.b.switch_to_block(block);
                scan(e, direct)?;
                e.b.ins().jump(done, &[]);
            }
        }
        e.b.switch_to_block(ready);
        // At least one complete pair has reached every comparison.
        e.read(input);
        for (_, _, x) in guard.tests {
            if let Expr::Scalar(s) = x {
                e.read(*s);
            }
        }
        if let Some((register, targets)) = masked {
            // The condition and the optional leading assignment execute
            // on every lane. Only other narrow streams can defer NA checks.
            let mut conditional_inputs = Vec::new();
            if !guard.opposite {
                for (n, a) in plan.addresses.iter().enumerate() {
                    let reg = e.locals.len() + plan.cells.len() + n;
                    if reg != register
                        && a.usage.input
                        && e.locals[a.id].kind != DOUBLE
                        && !a.usage.read_outside_fold
                    {
                        conditional_inputs.push(reg);
                    }
                }
            }
            plan.plan.predicate = Some(Predicate {
                conditional_inputs,
                register,
                targets,
                tests,
                opposite: guard.opposite,
            });
        }
        let n = e.indexed_prefix(plan, first, stride, count, unit)?;
        e.b.ins().jump(join, &[n.into()]);
        e.b.switch_to_block(miss);
        let n = if let Some(mut other) = other {
            other.values = values;
            e.indexed_prefix(*other, first, stride, count, unit)?
        } else {
            zero
        };
        e.b.ins().jump(join, &[n.into()]);
        e.b.switch_to_block(join);
        Some(e.b.block_params(join)[0])
    }
}
