//! Version a conditional fold by proving that a whole run takes one arm.
//! A failed proof leaves all bindings untouched, including lazy arguments.
use super::{
    DOUBLE, Effects, Emitter, Expr, I, I64, INTEGER, InstBuilder, Items, LOGICAL, Location, Loop,
    Op, Span, Stmt, Terms, Value,
};
use crate::ir::uniform::Guard;
use crate::jit::{F, lanes::Cells};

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
                    _ => false,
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

    pub(super) fn prefix(
        self,
        e: &mut Emitter,
        plan: Loop,
        first: Value,
        stride: Value,
        count: Value,
        unit: bool,
    ) -> Option<Value> {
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
                    _ => unreachable!(),
                };
                e.splat_pair(v)
            })
            .collect::<Vec<_>>();
        let pitch = e.b.ins().imul_imm_s(step, if narrow { 4 } else { 8 });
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
                for (&(abs, cc, _), &limit) in guard.tests.iter().zip(&limits) {
                    let x = if abs { e.b.ins().fabs(values) } else { values };
                    // The complement of a test must still reject NA.
                    // OrderedNotEqual has no vector lowering on some
                    // hosts. Both ordered comparisons reject a NaN.
                    let valid = if cc == Op::Ne {
                        let less = e.b.ins().fcmp(F::LessThan, x, limit);
                        let greater = e.b.ins().fcmp(F::GreaterThan, x, limit);
                        e.b.ins().bor(less, greater)
                    } else {
                        let test = match cc {
                            Op::Lt => F::LessThan,
                            Op::Le => F::LessThanOrEqual,
                            Op::Gt => F::GreaterThan,
                            Op::Ge => F::GreaterThanOrEqual,
                            Op::Eq => F::Equal,
                            _ => return None,
                        };
                        e.b.ins().fcmp(test, x, limit)
                    };
                    mask = Some(match mask {
                        Some(m) => e.b.ins().band(m, valid),
                        None => valid,
                    });
                }
                let valid = e.b.ins().vall_true(mask?);
                e.loop_test(valid, miss);
                Some(())
            })
        };
        if narrow {
            scan(e, false)?;
        } else {
            let forward = e.b.ins().icmp_imm_s(I::Equal, step, 1);
            let contiguous = e.b.create_block();
            let strided = e.b.create_block();
            let ready = e.b.create_block();
            e.b.ins().brif(forward, contiguous, &[], strided, &[]);
            for (block, direct) in [(contiguous, true), (strided, false)] {
                e.b.switch_to_block(block);
                scan(e, direct)?;
                e.b.ins().jump(ready, &[]);
            }
            e.b.switch_to_block(ready);
        }
        // At least one complete pair has reached every comparison.
        e.read(input);
        for (_, _, x) in guard.tests {
            if let Expr::Scalar(s) = x {
                e.read(*s);
            }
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
