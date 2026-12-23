//! Recognise an exact induction variable with one unconditional step.
//! The test may precede the iteration (while) or follow it (repeat).
use super::dependence::{Capture, Effects, Induction, Reaching, Selectors};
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
    match op.as_str() {
        "+" => Some((amount, false)),
        "-" => Some((amount, true)),
        _ => None,
    }
}

// Within a straight-line body there may be work on both sides of the
// induction update. Retain the assignment in the pair plan so reads can
// refer to either version of the counter, including in nested blocks.
fn interior_step(body: &[Stmt], id: usize) -> Option<(&Expr, bool)> {
    fn scan<'a>(body: &'a [Stmt], id: usize, found: &mut Option<(&'a Expr, bool)>) -> Option<()> {
        for stmt in body {
            match stmt {
                Stmt::Block(stmts) => scan(stmts, id, found)?,
                Stmt::Set(dest, ..) if *dest != id => {}
                Stmt::Set(..) if found.is_none() => *found = Some(step(stmt, id)?),
                _ => return None,
            }
        }
        Some(())
    }
    let mut found = None;
    scan(body, id, &mut found)?;
    found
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

fn assignments<'a>(body: &'a [Stmt], out: &mut Vec<&'a Stmt>) -> Option<()> {
    for stmt in body {
        match stmt {
            Stmt::Block(stmts) => assignments(stmts, out)?,
            Stmt::Set(..) => out.push(stmt),
            _ => return None,
        }
    }
    Some(())
}

struct Bound<'a> {
    expr: &'a Expr,
    capture: Option<Capture<'a>>,
}

impl<'a> Bound<'a> {
    fn resolve(
        mut expr: &'a Expr,
        mut prior: &[&'a Stmt],
        effects: Effects,
        selectors: &mut Selectors<'a>,
        reaching: &mut Vec<Reaching>,
    ) -> Option<Self> {
        // Follow unconditional copies backwards, preserving the statement
        // where an element was observed. Intervening stores require a
        // runtime disjointness check against the whole induction range.
        let original = prior.len();
        while !prior.is_empty() {
            let (id, at): (_, &[Expr]) = match expr {
                Expr::Scalar(id) => (*id, &[]),
                Expr::Element(id, at) if at.iter().all(|x| effects.invariant(x)) => (*id, at),
                _ => break,
            };
            let same = |a: &Expr, b: &Expr| match (a, b) {
                (Expr::Scalar(i), Expr::Scalar(j)) => i == j,
                (Expr::Size(a, i), Expr::Size(b, j)) => a == b && i == j,
                _ => {
                    super::bounds::literal(a).is_some_and(|v| super::bounds::literal(b) == Some(v))
                }
            };
            let Some((index, rhs)) = prior.iter().enumerate().rev().find_map(|(index, stmt)| {
                let Stmt::Set(dest, indices, rhs) = stmt else {
                    return None;
                };
                (*dest == id
                    && indices.len() == at.len()
                    && indices.iter().zip(at).all(|(a, b)| same(a, b)))
                .then_some((index, rhs))
            }) else {
                break;
            };
            if !at.is_empty() {
                reaching.push(Reaching {
                    id,
                    store: index + 1,
                    read: prior.len() + 1,
                });
            }
            prior = &prior[..index];
            expr = rhs;
        }
        let before = selectors.0.len();
        let capture = if selectors.collect(effects, expr)
            && (prior.len() == original || selectors.0.len() == before)
        {
            None
        } else {
            selectors.0.truncate(before);
            Some(Capture::new(prior, effects, expr)?)
        };
        Some(Self { expr, capture })
    }
}

struct Counted<'a> {
    id: usize,
    payload: &'a [Stmt],
    amount: Bound<'a>,
    reaching: Vec<Reaching>,
    subtract: bool,
    selectors: Selectors<'a>,
    terminal_reads: usize,
    enter: I,
    leading: bool,
    interior: bool,
    after: bool,
    stop: Bound<'a>,
}

impl<'a> Counted<'a> {
    fn parse(test: Option<&'a Expr>, body: &'a Stmt) -> Option<Self> {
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
            let (delta, leading, interior, payload) = if let Some(delta) = step(first, id) {
                (delta, true, false, tail)
            } else if let Some((last, prefix)) = stmts.split_last()
                && let Some(delta) = step(last, id)
            {
                (delta, false, false, prefix)
            } else {
                (interior_step(stmts, id)?, false, true, stmts)
            };
            // A repeat guard describes when to exit, a while test when to enter.
            let enter = match (test.is_some(), cmp) {
                (true, "<=") | (false, ">") => I::SignedLessThanOrEqual,
                (true, ">=") | (false, "<") => I::SignedGreaterThanOrEqual,
                (true, "<") | (false, ">=") => I::SignedLessThan,
                (true, ">") | (false, "<=") => I::SignedGreaterThan,
                (true, "!=") | (false, "==") => I::NotEqual,
                _ => return None,
            };
            let (amount, subtract) = delta;
            let effects = Effects::inspect(payload);
            let bounds = effects.with_counter(id);
            let mut selectors = Selectors::default();
            if effects.nested
                || (effects.transfer
                    && (after || (!leading && !matches!(amount, Expr::Literal(..)))))
                || (!interior && effects.writes(id))
            {
                return None;
            }
            let mut prior = Vec::new();
            if (after || !leading) && assignments(payload, &mut prior).is_none() {
                prior.clear();
            }
            let mut reaching = Vec::new();
            let stop = Bound::resolve(
                stop,
                if after { &prior } else { &[] },
                bounds,
                &mut selectors,
                &mut reaching,
            )?;
            let tests = selectors.0.len();
            let end = if leading {
                0
            } else if interior {
                prior.iter().position(|stmt| step(stmt, id).is_some())?
            } else {
                prior.len()
            };
            let amount =
                Bound::resolve(amount, &prior[..end], bounds, &mut selectors, &mut reaching)?;
            let terminal_reads = if leading || interior {
                tests
            } else {
                selectors.0.len()
            };
            Some(Self {
                id,
                payload,
                amount,
                reaching,
                subtract,
                selectors,
                terminal_reads,
                leading,
                interior,
                after,
                stop,
                enter,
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

impl Emitter<'_, '_> {
    pub(super) fn counted_loop(&mut self, test: Option<&Expr>, body: &Stmt) -> Option<bool> {
        let Some(mut plan) = Counted::parse(test, body) else {
            return Some(false);
        };
        let (id, enter) = (plan.id, plan.enter);
        if !matches!(self.locals[id].kind, INTEGER | DOUBLE) {
            return Some(false);
        }
        let guarded = if plan.selectors.0.is_empty()
            && plan.reaching.is_empty()
            && plan.amount.capture.is_none()
            && plan.stop.capture.is_none()
        {
            None
        } else {
            let Some(pairs) = self.independent(
                id,
                Induction::numeric(self.locals[id].kind),
                plan.payload,
                plan.interior,
            ) else {
                return Some(false);
            };
            Some(pairs)
        };
        let double = self.locals[id].kind == DOUBLE;
        let paired = if double || plan.interior {
            self.independent(
                id,
                Induction::numeric(self.locals[id].kind),
                plan.payload,
                plan.interior,
            )
        } else {
            None
        };
        if plan.interior && paired.is_none() {
            return Some(false);
        }
        let scaled = double && paired.is_some();
        let (first, start_ok) = self.counter_value(&Expr::Scalar(id), None, scaled, None)?;
        // Effects has proved the complete expression invariant. Let the
        // scalar emitter evaluate it with R's ordinary type and value checks.
        let (limit, stop_ok) = self.counter_value(
            plan.stop.expr,
            plan.stop.capture.as_mut(),
            scaled,
            Some(enter),
        )?;
        let end = self.b.create_block();
        let general = self.b.create_block();
        for valid in [start_ok, stop_ok].into_iter().flatten() {
            self.loop_test(valid, general);
        }
        // Do not force a step expression when a pre-test skips the body.
        if !plan.after {
            let run = self.b.ins().icmp(enter, first, limit);
            self.loop_test(run, end);
        }
        let (stride, valid) =
            self.counter_value(plan.amount.expr, plan.amount.capture.as_mut(), scaled, None)?;
        if let Some(valid) = valid {
            self.loop_test(valid, general);
        }
        let stride = if plan.subtract {
            self.b.ins().ineg(stride)
        } else {
            stride
        };
        let literal =
            super::bounds::literal(plan.amount.expr).map(|x| if plan.subtract { -x } else { x });
        let unit = !scaled && matches!(literal, Some(1 | -1));
        let up = self.b.ins().icmp_imm_s(I::SignedGreaterThan, stride, 0);
        let progress = match enter {
            I::SignedLessThan | I::SignedLessThanOrEqual => up,
            I::SignedGreaterThan | I::SignedGreaterThanOrEqual => {
                self.b.ins().icmp_imm_s(I::SignedLessThan, stride, 0)
            }
            _ => self.b.ins().icmp_imm_s(I::NotEqual, stride, 0),
        };
        self.loop_test(progress, general);
        // Convert both directions to a positive distance before rounding
        // down to the last counter visited by the original predicate.
        let forward = self.b.ins().isub(limit, first);
        let reverse = self.b.ins().ineg(forward);
        let distance = self.b.ins().select(up, forward, reverse);
        let width = self.b.ins().iabs(stride);
        if enter == I::NotEqual {
            let reachable = self.b.ins().icmp_imm_s(I::SignedGreaterThan, distance, 0);
            self.loop_test(reachable, general);
            if !unit {
                let remainder = self.b.ins().srem(distance, width);
                let exact = self.b.ins().icmp_imm_s(I::Equal, remainder, 0);
                self.loop_test(exact, general);
            }
        }
        let mut span = if matches!(
            enter,
            I::SignedLessThanOrEqual | I::SignedGreaterThanOrEqual
        ) {
            distance
        } else {
            self.b.ins().iadd_imm_s(distance, -1)
        };
        if plan.after {
            let zero = self.b.ins().iconst(super::I64, 0);
            span = self.b.ins().smax(span, zero);
        }
        let steps = if unit {
            span
        } else {
            self.b.ins().sdiv(span, width)
        };
        let count = self.b.ins().iadd_imm_s(steps, 1);
        let offset = self.b.ins().imul(steps, stride);
        let last = self.b.ins().iadd(first, offset);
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
        if scaled {
            self.exact_progression(first, final_value, stride, general);
        }
        if let Some(mut pairs) = guarded {
            for capture in [plan.amount.capture.take(), plan.stop.capture.take()]
                .into_iter()
                .flatten()
            {
                pairs.guard_capture(capture);
            }
            self.check_counted_selectors(
                &plan.selectors,
                plan.terminal_reads,
                &plan.reaching,
                pairs,
                (initial, terminal, stride, count),
                general,
            )?;
        }
        if let Some(pairs) = paired {
            // A failed proof and any odd tail resume the original loop,
            // including the induction update at its source position.
            let origin = (scaled && !plan.leading).then(|| self.b.use_var(self.locals[id].scalar));
            let processed = self.indexed_prefix(pairs, initial, stride, count, unit, origin)?;
            self.loop_test(processed, general);
            let delta = self.b.ins().imul(processed, stride);
            let tail = self.b.ins().iadd(first, delta);
            if scaled {
                let value = self.tick_value(tail);
                self.assign(id, &[], super::Number(value, DOUBLE))?;
            } else {
                self.advance_counter(id, tail)?;
            }
            let more = self.b.ins().icmp(I::UnsignedLessThan, processed, count);
            self.b.ins().brif(more, general, &[], end, &[]);
        } else {
            let limits = Limits::Range(initial, terminal);
            self.bounded_loop(id, plan.payload, None, limits, |this| {
                if let Some(pairs) = this.independent(
                    id,
                    Induction::numeric(this.locals[id].kind),
                    plan.payload,
                    false,
                ) {
                    let processed =
                        this.indexed_prefix(pairs, initial, stride, count, unit, None)?;
                    let scalar = this.b.create_block();
                    this.loop_test(processed, scalar);
                    let delta = this.b.ins().imul(processed, stride);
                    let tail = this.b.ins().iadd(first, delta);
                    this.advance_counter(id, tail)?;
                    let more = this.b.ins().icmp(I::UnsignedLessThan, processed, count);
                    this.b.ins().brif(more, scalar, &[], end, &[]);
                    this.b.switch_to_block(scalar);
                }
                this.emit_counted(&plan, last, stride)
            })?;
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

    fn counter_value(
        &mut self,
        expr: &Expr,
        capture: Option<&mut Capture>,
        scaled: bool,
        test: Option<I>,
    ) -> Option<(Value, Option<Value>)> {
        if capture.is_none() && !scaled && self.integer_expr(expr) {
            return Some((self.integer_value(expr)?, None));
        }
        let value = match capture {
            Some(capture) => capture.evaluate(self)?,
            None => self.expr(expr)?,
        };
        if !scaled && value.1 == INTEGER {
            return Some((self.b.ins().fcvt_to_sint_sat(super::I64, value.0), None));
        }
        let (n, valid) = if scaled {
            self.counter_ticks(value.0, test)
        } else {
            let bound = self.round_limit(value.0, test);
            self.whole_number(bound)
        };
        Some((n, Some(valid)))
    }

    // For an integral counter, i < b is equivalent to i < ceiling(b).
    // Round only the comparison threshold. Equality, starts and increments
    // require exact values in the chosen counter units.
    pub(super) fn round_limit(&mut self, value: Value, test: Option<I>) -> Value {
        match test {
            Some(I::SignedLessThan | I::SignedGreaterThanOrEqual) => self.b.ins().ceil(value),
            Some(I::SignedGreaterThan | I::SignedLessThanOrEqual) => self.b.ins().floor(value),
            _ => value,
        }
    }

    fn advance_counter(&mut self, id: usize, next: Value) -> Option<()> {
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
