//! Recognise an integer induction variable with one unconditional step.
//! The test may precede the iteration (while) or follow it (repeat).
use super::dependence::Effects;
use super::{Emitter, Expr, I, InstBuilder, LoopIndex, Stmt, Value, bounds::Limits};
use crate::{DOUBLE, INTEGER};

fn step(stmt: &Stmt, id: usize, kind: i32) -> Option<i64> {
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
    let (amount, sign) = match amount {
        Expr::Unary(op, x) if op == "-" => (&**x, -1),
        Expr::Unary(op, x) if op == "+" => (&**x, 1),
        x => (x, 1),
    };
    let n = sign * super::bounds::literal(amount)?;
    if kind == INTEGER && !matches!(amount, Expr::Literal(_, INTEGER)) {
        return None;
    }
    match op.as_str() {
        "+" if n != 0 => Some(n),
        "-" if n != 0 => Some(-n),
        _ => None,
    }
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
    step: i64,
    leading: bool,
    after: bool,
    stop: &'a Expr,
    inclusive: bool,
    equality: bool,
}

impl<'a> Counted<'a> {
    fn parse(test: Option<&'a Expr>, body: &'a Stmt, locals: &[super::Local]) -> Option<Self> {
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
            let (delta, leading, payload) = if let Some(delta) = step(first, id, locals[id].kind) {
                (delta, true, tail)
            } else {
                let (last, prefix) = stmts.split_last()?;
                (step(last, id, locals[id].kind)?, false, prefix)
            };
            let equality = matches!((test.is_some(), cmp), (false, "==") | (true, "!="));
            // A repeat guard describes when to exit, a while test when to enter.
            let inclusive = match (test.is_some(), delta > 0, cmp) {
                (true, true, "<=")
                | (true, false, ">=")
                | (false, true, ">")
                | (false, false, "<") => true,
                (true, true, "<")
                | (true, false, ">")
                | (false, true, ">=")
                | (false, false, "<=") => false,
                _ if equality => false,
                _ => return None,
            };
            let effects = Effects::inspect(payload);
            if effects.nested
                || (after && effects.transfer)
                || effects.writes(id)
                || !effects.with_counter(id).invariant(stop)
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
                inclusive,
                equality,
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
        let Some(plan) = Counted::parse(test, body, &self.locals) else {
            return Some(false);
        };
        let Counted { id, stop, step, .. } = plan;
        if !matches!(self.locals[id].kind, INTEGER | DOUBLE) {
            return Some(false);
        }
        let (first, start_ok) = self.counter_value(&Expr::Scalar(id))?;
        // Effects has proved the complete expression invariant. Let the
        // scalar emitter evaluate it with R's ordinary type and value checks.
        let (limit, stop_ok) = self.counter_value(stop)?;
        let end = self.b.create_block();
        let general = self.b.create_block();
        for valid in [start_ok, stop_ok].into_iter().flatten() {
            self.loop_test(valid, general);
        }
        let up = step > 0;
        let cc = if up {
            I::SignedLessThanOrEqual
        } else {
            I::SignedGreaterThanOrEqual
        };
        let mut last = if plan.inclusive {
            limit
        } else {
            self.b.ins().iadd_imm_s(limit, -step.signum())
        };
        if plan.equality {
            // An equality break must actually be reachable in this direction.
            let target = if plan.after { last } else { limit };
            let reachable = self.b.ins().icmp(cc, first, target);
            self.loop_test(reachable, general);
            if step.abs() != 1 {
                let distance = self.b.ins().isub(limit, first);
                let stride = self.b.ins().iconst(super::I64, step);
                let remainder = self.b.ins().srem(distance, stride);
                let exact = self.b.ins().icmp_imm_s(I::Equal, remainder, 0);
                self.loop_test(exact, general);
            }
        }
        if plan.after {
            // A post-tested repeat always executes at least once.
            last = if up {
                self.b.ins().smax(first, last)
            } else {
                self.b.ins().smin(first, last)
            };
        } else {
            let enter = self.b.ins().icmp(cc, first, last);
            self.loop_test(enter, end);
        }
        // Round toward the initial counter to find the last visited value.
        if step.abs() != 1 {
            let distance = self.b.ins().isub(last, first);
            let stride = self.b.ins().iconst(super::I64, step);
            let count = self.b.ins().sdiv(distance, stride);
            let delta = self.b.ins().imul(count, stride);
            last = self.b.ins().iadd(first, delta);
        }
        let final_value = self.b.ins().iadd_imm_s(last, step);
        if self.locals[id].kind == INTEGER {
            let magnitude = self.b.ins().iabs(final_value);
            let fits =
                self.b
                    .ins()
                    .icmp_imm_s(I::UnsignedLessThanOrEqual, magnitude, i32::MAX as i64);
            self.loop_test(fits, general);
        }
        let limits = if plan.leading {
            Limits::Range(self.b.ins().iadd_imm_s(first, step), final_value)
        } else {
            Limits::Range(first, last)
        };
        self.bounded_loop(id, plan.payload, None, limits, |this| {
            if let Some(pairs) = this.independent(id, this.locals[id].kind, plan.payload) {
                let distance = this.b.ins().isub(last, first);
                let stride = this.b.ins().iconst(super::I64, step);
                let steps = this.b.ins().sdiv(distance, stride);
                let count = this.b.ins().iadd_imm_s(steps, 1);
                let initial = if plan.leading {
                    this.b.ins().iadd_imm_s(first, step)
                } else {
                    first
                };
                let origin = if this.locals[id].kind == DOUBLE && !plan.leading {
                    Some((this.b.use_var(this.locals[id].scalar), step == -1))
                } else {
                    None
                };
                let processed =
                    this.indexed_prefix(pairs, initial, stride, count, step.abs() == 1, origin)?;
                let scalar = this.b.create_block();
                this.loop_test(processed, scalar);
                let delta = this.b.ins().imul(processed, stride);
                let tail = this.b.ins().iadd(first, delta);
                this.advance_counter(id, tail)?;
                let more = this.b.ins().icmp(I::UnsignedLessThan, processed, count);
                this.b.ins().brif(more, scalar, &[], end, &[]);
                this.b.switch_to_block(scalar);
            }
            this.emit_counted(&plan, last)
        })?;
        self.b.ins().jump(end, &[]);
        // A fractional bound or an unproved exit can still be handled by
        // the ordinary native test, including early exits before overflow.
        self.b.switch_to_block(general);
        self.general_while(test, body)?;
        self.b.ins().jump(end, &[]);
        self.b.switch_to_block(end);
        Some(true)
    }

    fn counter_value(&mut self, expr: &Expr) -> Option<(Value, Option<Value>)> {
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

    fn advance_counter(&mut self, id: usize, next: Value) -> Option<()> {
        if self.locals[id].kind == DOUBLE {
            let v = self.b.ins().fcvt_from_sint(super::F64, next);
            self.assign(id, &[], super::Number(v, DOUBLE))
        } else {
            self.assign_integer(id, next)
        }
    }

    fn emit_counted(&mut self, plan: &Counted<'_>, last: Value) -> Option<()> {
        let id = plan.id;
        let (top, end) = self.start_loop();
        let advance = self.b.create_block();
        let k = self.b.use_var(self.locals[id].scalar);
        let k = if self.locals[id].kind == DOUBLE {
            self.b.ins().fcvt_to_sint_sat(super::I64, k)
        } else {
            k
        };
        let next = self.b.ins().iadd_imm_s(k, plan.step);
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
