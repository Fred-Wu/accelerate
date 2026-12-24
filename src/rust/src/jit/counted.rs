//! Recognise an integer induction variable with one unconditional step.
//! The test may precede the iteration (while) or follow it (repeat).
use super::dependence::{Effects, Selectors};
use super::{Emitter, Expr, I, InstBuilder, LoopIndex, Stmt, Value, bounds::Limits};
use crate::{DOUBLE, INTEGER};

fn step(stmt: &Stmt, id: usize) -> Option<(&Expr, bool)> {
    let Stmt::Set(dest, at, Expr::Binary(op, left, right)) = single(stmt) else {
        return None;
    };
    if *dest != id || !at.is_empty() {
        return None;
    }
    let amount = match (&**left, &**right) {
        (Expr::Scalar(i), amount) if *i == id => amount,
        (amount, Expr::Scalar(i)) if *i == id && op == "+" => amount,
        _ => return None,
    };
    let subtract = match op.as_str() {
        "+" => false,
        "-" => true,
        _ => return None,
    };
    Some(match amount {
        Expr::Unary(op, x) if op == "-" => (x, !subtract),
        Expr::Unary(op, x) if op == "+" => (x, subtract),
        x => (x, subtract),
    })
}

fn single(stmt: &Stmt) -> &Stmt {
    match stmt {
        Stmt::Block(stmts) if stmts.len() == 1 => single(&stmts[0]),
        _ => stmt,
    }
}

fn exit_test(stmt: &Stmt) -> Option<&Expr> {
    match single(stmt) {
        Stmt::If(test, yes, None) if matches!(single(yes), Stmt::Break) => Some(test),
        _ => None,
    }
}

struct Counted<'a> {
    id: usize,
    payload: &'a [Stmt],
    step: (&'a Expr, bool),
    leading: bool,
    after: bool,
    stop: &'a Expr,
    enter: I,
    selectors: Selectors<'a>,
}

impl<'a> Counted<'a> {
    fn parse(test: Option<&'a Expr>, body: &'a Stmt, sharing: bool) -> Option<Self> {
        let Stmt::Block(stmts) = body else {
            return None;
        };
        let (condition, after, stmts) = match test {
            Some(expr) => (expr, false, stmts.as_slice()),
            None => {
                let (first, rest) = stmts.split_first()?;
                if let Some(expr) = exit_test(first) {
                    (expr, false, rest)
                } else {
                    let (last, rest) = stmts.split_last()?;
                    (exit_test(last)?, true, rest)
                }
            }
        };
        let Expr::Binary(cmp, left, right) = condition else {
            return None;
        };
        // Identify the updated operand before normalising the comparison.
        // Either side can be a scalar and the other can be a computed bound.
        let candidate = |counter: &Expr, stop, cmp: &str| {
            let Expr::Scalar(id) = *counter else {
                return None;
            };
            let (first, tail) = stmts.split_first()?;
            let (delta, leading, payload) = if let Some(delta) = step(first, id) {
                (delta, true, tail)
            } else {
                let (last, prefix) = stmts.split_last()?;
                (step(last, id)?, false, prefix)
            };
            // A repeat guard describes when to exit, a while test when to enter.
            let enter = match (test.is_some(), cmp) {
                (true, "<=") | (false, ">") => I::SignedLessThanOrEqual,
                (true, "<") | (false, ">=") => I::SignedLessThan,
                (true, ">=") | (false, "<") => I::SignedGreaterThanOrEqual,
                (true, ">") | (false, "<=") => I::SignedGreaterThan,
                (true, "!=") | (false, "==") => I::NotEqual,
                _ => return None,
            };
            let effects = Effects::inspect(payload);
            let bounds = effects.with_counter(id);
            let mut selectors = Selectors::default();
            // The shared inner body retains its original test and step.
            // A transfer owned by this loop can skip a trailing step or
            // post-test even when a different branch runs a nested loop.
            if (!sharing
                && effects.transfer
                && (after || (!leading && !matches!(delta.0, Expr::Literal(..)))))
                || effects.writes(id)
                || !selectors.collect(bounds, stop)
                || !selectors.collect(bounds, delta.0)
            {
                return None;
            }
            Some(Self {
                id,
                payload,
                step: delta,
                leading,
                after,
                stop,
                enter,
                selectors,
            })
        };
        candidate(left, right, cmp).or_else(|| {
            let reversed = match cmp.as_str() {
                "<" => ">",
                ">" => "<",
                "<=" => ">=",
                ">=" => "<=",
                op => op,
            };
            candidate(right, left, reversed)
        })
    }
}

// Use the same inclusive, strict and reachable exits as counted_steps.
pub(super) fn span(
    test: Option<&Expr>,
    body: &Stmt,
    slots: &[super::Slot],
    reset: Option<(&[&Stmt], Effects)>,
) -> Option<u64> {
    let p = Counted::parse(test, body, false)?;
    let n = |x: &Expr| super::range::prepared(x, slots);
    let first = match reset {
        None => n(&Expr::Scalar(p.id))?,
        Some((prior, effects)) => {
            // Unrelated setup can follow the reset. A conditional or a
            // loop that may have changed the counter hides earlier writes.
            let last = prior
                .iter()
                .rev()
                .find(|s| Effects::default().after(s).writes(p.id))?;
            let Stmt::Set(_, at, init) = last else {
                return None;
            };
            if !at.is_empty()
                || ![init, p.stop, p.step.0]
                    .into_iter()
                    .all(|x| effects.invariant(x))
            {
                return None;
            }
            n(init)?
        }
    };
    let distance = n(p.stop)? - first;
    let step = n(p.step.0)?;
    let step = if p.step.1 { -step } else { step };
    if p.enter == I::NotEqual {
        let count = distance.checked_div(step)?;
        return (count > 0 && count * step == distance).then_some(count as u64);
    }
    let ascending = matches!(p.enter, I::SignedLessThan | I::SignedLessThanOrEqual);
    if step == 0 || ascending != (step > 0) {
        return None;
    }
    let inclusive = matches!(
        p.enter,
        I::SignedLessThanOrEqual | I::SignedGreaterThanOrEqual
    );
    let span = if ascending { distance } else { -distance } + i64::from(inclusive);
    let count = (span.max(0) as u64).div_ceil(step.unsigned_abs());
    Some(count.max(u64::from(p.after)))
}

// A counted inner loop with a common starting value and step can
// advance together until the first copy reaches its exit.
pub(super) struct Inner<'a> {
    pub id: usize,
    pub payload: &'a [Stmt],
    pub body: &'a [Stmt],
    pub condition: &'a Expr,
    pub after: bool,
    pub fixed: bool,
    pub step: &'a Stmt,
    pub leading: bool,
    pub limit: &'a Expr,
    pub enter: I,
    pub amount: (&'a Expr, bool),
}

pub(super) fn inner<'a>(
    test: Option<&'a Expr>,
    body: &'a Stmt,
    effects: Effects,
) -> Option<Inner<'a>> {
    let plan = Counted::parse(test, body, true)?;
    if !effects.invariant(plan.step.0) || !plan.selectors.0.is_empty() {
        return None;
    }
    let Stmt::Block(stmts) = body else {
        return None;
    };
    let (body, condition) = if let Some(expr) = test {
        (stmts.as_slice(), expr)
    } else {
        let (exit, body) = if plan.after {
            stmts.split_last()?
        } else {
            stmts.split_first()?
        };
        (body, exit_test(exit)?)
    };
    let step = if plan.leading {
        body.first()?
    } else {
        body.last()?
    };
    Some(Inner {
        id: plan.id,
        payload: plan.payload,
        body,
        condition,
        after: plan.after,
        fixed: effects.invariant(plan.stop),
        step,
        leading: plan.leading,
        limit: plan.stop,
        enter: plan.enter,
        amount: plan.step,
    })
}

impl Emitter<'_, '_> {
    pub(super) fn counted_loop(&mut self, test: Option<&Expr>, body: &Stmt) -> Option<bool> {
        let Some(plan) = Counted::parse(test, body, false) else {
            return Some(false);
        };
        let Counted {
            id,
            stop,
            step: (amount, subtract),
            ..
        } = plan;
        if !matches!(self.locals[id].kind, INTEGER | DOUBLE) {
            return Some(false);
        }
        let nested = Effects::inspect(plan.payload).nested;
        let jam = self.jam_plan(id, plan.payload);
        let sweep = if nested {
            self.locality_plan(id, plan.payload)
        } else {
            None
        };
        if nested && jam.is_none() && sweep.is_none() {
            return Some(false);
        }
        let mut pairs = self.independent(id, plan.payload);
        let guarded = !plan.selectors.0.is_empty();
        if guarded && pairs.is_none() {
            return Some(false);
        }
        let end = self.b.create_block();
        let general = self.b.create_block();
        // A post-test or trailing step may read a cell first written by
        // the payload. Failed speculative reads resume the original loop.
        let bail = self.bail;
        if guarded {
            self.bail = general;
        }
        let (first, start_ok) = self.counter_value(&Expr::Scalar(id))?;
        // A trailing step exposes the original double on the first
        // iteration. Integer induction would turn -0 into +0.
        if (jam.is_some() || pairs.is_some() || sweep.is_some()) && !plan.leading {
            self.check_counter_zero(id, general);
        }
        let (limit, stop_ok) = self.counter_value(stop)?;
        for valid in [start_ok, stop_ok].into_iter().flatten() {
            self.loop_test(valid, general);
        }
        if !plan.after {
            let enter = self.b.ins().icmp(plan.enter, first, limit);
            self.loop_test(enter, end);
        }
        // Check a cached invocation's actual step before dividing. The
        // general loop retains the original test for an unproved exit.
        let (stride, exact) = self.counter_value(amount)?;
        if let Some(ok) = exact {
            self.loop_test(ok, general);
        }
        if let Some(pairs) = &mut pairs {
            for &(slot, at) in &plan.selectors.0 {
                pairs.observe(slot, self.element_index(slot, at)?);
            }
        }
        self.bail = bail;
        let stride = if subtract {
            self.b.ins().ineg(stride)
        } else {
            stride
        };
        let steps = self.counted_steps(plan.enter, first, limit, stride, general);
        let delta = self.b.ins().imul(steps, stride);
        let last = self.b.ins().iadd(first, delta);
        let final_value = self.b.ins().iadd(last, stride);
        if self.locals[id].kind == INTEGER {
            let magnitude = self.b.ins().iabs(final_value);
            let fits =
                self.b
                    .ins()
                    .icmp_imm_s(I::UnsignedLessThanOrEqual, magnitude, i32::MAX as i64);
            self.loop_test(fits, general);
        }
        let (initial, terminal) = if plan.leading {
            (self.b.ins().iadd(first, stride), final_value)
        } else {
            (first, last)
        };
        // A rejected sweep already has a native loop for the original
        // condition. Share it with the suffix instead of compiling the
        // entire nest again with a precomputed end.
        let scalar = if guarded || sweep.is_some() {
            general
        } else {
            self.b.create_block()
        };
        if jam.is_some() || pairs.is_some() || sweep.is_some() {
            let unit = super::bounds::literal(amount).is_some_and(|n| n.abs() == 1);
            let count = self.b.ins().iadd_imm_s(steps, 1);
            let zero = self.b.ins().iconst(super::I64, 0);
            let items = super::sequence::Items::Indices {
                first: initial,
                stride,
                unit,
                last: Some(terminal),
                bound: None,
            };
            if let Some(plan) = sweep {
                let fallback = self.b.create_block();
                let traversal =
                    self.counted_items(initial, stride, terminal, unit, self.locals[id].kind);
                self.emit_locality(plan, traversal, zero, count, fallback)?;
                self.advance_counter(id, final_value)?;
                self.b.ins().jump(end, &[]);
                self.b.seal_block(fallback);
                self.b.switch_to_block(fallback);
            }
            if !self.b.is_unreachable() {
                let processed = if let Some(jam) = jam {
                    // A rejected group may already have bound its last lane
                    // to the visible counter. Restore it from the number of
                    // completed iterations even when that number is zero.
                    self.jam_prefix(jam, items, zero, count)?
                } else if let Some(pairs) = pairs {
                    let processed = self.indexed_prefix(pairs, initial, stride, count, unit)?;
                    self.loop_test(processed, scalar);
                    processed
                } else {
                    zero
                };
                let delta = self.b.ins().imul(processed, stride);
                let tail = self.b.ins().iadd(first, delta);
                self.advance_counter(id, tail)?;
                let more = self.b.ins().icmp(I::UnsignedLessThan, processed, count);
                self.b.ins().brif(more, scalar, &[], end, &[]);
            }
        } else {
            self.b.ins().jump(scalar, &[]);
        }
        if scalar != general {
            self.b.switch_to_block(scalar);
            self.bounded_loop(
                id,
                plan.payload,
                None,
                Limits::Range(initial, terminal),
                |this| this.emit_counted(&plan, last, stride),
            )?;
            self.b.ins().jump(end, &[]);
        }
        // A fractional bound or an unproved exit can still be handled by
        // the ordinary native test, including early exits before overflow.
        self.b.switch_to_block(general);
        self.general_while(test, body)?;
        self.b.ins().jump(end, &[]);
        self.b.switch_to_block(end);
        Some(true)
    }

    pub(super) fn check_counter_zero(&mut self, id: usize, resume: super::Block) {
        if self.locals[id].kind == DOUBLE {
            let value = self.b.use_var(self.locals[id].scalar);
            let bits = self.b.ins().bitcast(super::I64, super::MEM, value);
            let exact = self.b.ins().icmp_imm_s(I::NotEqual, bits, i64::MIN);
            self.loop_test(exact, resume);
        }
    }

    // Number of steps between the first and last visits. Counted
    // execution and flat block separation must agree on this distance.
    pub(super) fn counted_steps(
        &mut self,
        test: I,
        first: Value,
        limit: Value,
        stride: Value,
        general: super::Block,
    ) -> Value {
        let direction = match test {
            I::SignedLessThan | I::SignedLessThanOrEqual => I::SignedGreaterThan,
            I::SignedGreaterThan | I::SignedGreaterThanOrEqual => I::SignedLessThan,
            _ => I::NotEqual,
        };
        let valid = self.b.ins().icmp_imm_s(direction, stride, 0);
        self.loop_test(valid, general);
        if test == I::NotEqual {
            let distance = self.b.ins().isub(limit, first);
            let count = self.b.ins().sdiv(distance, stride);
            let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, count, 0);
            let delta = self.b.ins().imul(count, stride);
            let exact = self.b.ins().icmp(I::Equal, delta, distance);
            let reachable = self.b.ins().band(positive, exact);
            self.loop_test(reachable, general);
            self.b.ins().iadd_imm_s(count, -1)
        } else {
            let mut bound = match test {
                I::SignedLessThan => self.b.ins().iadd_imm_s(limit, -1),
                I::SignedGreaterThan => self.b.ins().iadd_imm_s(limit, 1),
                _ => limit,
            };
            // A post-tested repeat executes at least once. The same
            // bound also safely covers a while loop with no iterations.
            let enter = self.b.ins().icmp(test, first, limit);
            bound = self.b.ins().select(enter, bound, first);
            let distance = self.b.ins().isub(bound, first);
            self.b.ins().sdiv(distance, stride)
        }
    }

    pub(super) fn counter_value(&mut self, expr: &Expr) -> Option<(Value, Option<Value>)> {
        if self.integer_expr(expr) {
            Some((self.integer_value(expr)?, None))
        } else {
            let n = self.expr(expr)?;
            if n.1 == INTEGER {
                return Some((self.b.ins().fcvt_to_sint_sat(super::I64, n.0), None));
            }
            let (value, exact) = self.whole_number(n.0);
            Some((value, Some(exact)))
        }
    }

    pub(super) fn advance_counter(&mut self, id: usize, next: Value) -> Option<()> {
        if self.locals[id].kind == DOUBLE {
            let v = self.b.ins().fcvt_from_sint(super::F64, next);
            self.assign(id, &[], super::Number(v, DOUBLE))
        } else {
            self.assign_integer(id, next)
        }
    }

    fn emit_counted(&mut self, plan: &Counted<'_>, last: Value, stride: Value) -> Option<()> {
        let id = plan.id;
        let (top, end) = self.start_loop();
        let advance = self.b.create_block();
        let k = self.b.use_var(self.locals[id].scalar);
        let k = if self.locals[id].kind == DOUBLE {
            self.b.ins().fcvt_to_sint_sat(super::I64, k)
        } else {
            k
        };
        let next = self.b.ins().iadd(k, stride);
        let current = if plan.leading {
            self.advance_counter(id, next)?;
            next
        } else {
            k
        };
        if self.locals[id].kind == INTEGER {
            self.locals[id].index = Some(LoopIndex {
                one_based: current,
                bound: None,
            });
        }
        if !self.nested {
            self.increment(0);
        }
        // A next skips a trailing update but preserves a leading one.
        let resume = if plan.leading { advance } else { top };
        if self.block(plan.payload, Some((resume, end)))? {
            self.b.ins().jump(advance, &[]);
        }
        self.locals[id].index = None;
        self.b.switch_to_block(advance);
        if !plan.leading {
            self.advance_counter(id, next)?;
        }
        let more = self.b.ins().icmp(I::NotEqual, k, last);
        self.b.ins().brif(more, top, &[], end, &[]);
        self.b.switch_to_block(end);
        Some(())
    }
}
