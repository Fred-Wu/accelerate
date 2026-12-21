//! Recognise an integer induction variable with one unconditional step.
//! The test may precede the iteration (while) or follow it (repeat).
use super::{Emitter, Expr, I, InstBuilder, LoopIndex, Stmt, Value, bounds::Limits};
use crate::{DOUBLE, INTEGER};

// Track stores to the selector as well as the vector supplying a limit.
// A nested loop may have its own transfers and counter assignments.
fn writes(stmt: &Stmt, changed: &mut u64, transfers: bool) -> bool {
    match stmt {
        Stmt::Set(id, ..) => *changed |= 1 << id,
        Stmt::Block(stmts) => return stmts.iter().all(|s| writes(s, changed, transfers)),
        Stmt::If(_, yes, no) => {
            return writes(yes, changed, transfers)
                && no.as_deref().is_none_or(|s| writes(s, changed, transfers));
        }
        Stmt::Break | Stmt::Next => return transfers,
        _ => return false,
    }
    true
}

fn invariant(expr: &Expr, changed: u64) -> bool {
    match expr {
        Expr::Literal(..) | Expr::Size(..) => true,
        Expr::Scalar(id) => changed & (1 << id) == 0,
        Expr::Element(id, indices) => {
            changed & (1 << id) == 0 && indices.iter().all(|i| invariant(i, changed))
        }
        Expr::Binary(_, a, b) => invariant(a, changed) && invariant(b, changed),
        Expr::Unary(_, arg) => invariant(arg, changed),
        _ => false,
    }
}

fn step(stmt: &Stmt, id: usize, kind: i32) -> Option<i64> {
    let Stmt::Set(dest, at, Expr::Binary(op, left, right)) = stmt else {
        return None;
    };
    if *dest != id || !at.is_empty() || !matches!(**left, Expr::Scalar(i) if i == id) {
        return None;
    }
    let n = super::bounds::literal(right)?;
    if kind == INTEGER && !matches!(**right, Expr::Literal(_, INTEGER)) {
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
        let Expr::Binary(cmp, left, stop) = condition else {
            return None;
        };
        let Expr::Scalar(id) = **left else {
            return None;
        };
        let (first, tail) = stmts.split_first()?;
        let (delta, leading, payload) = if let Some(delta) = step(first, id, locals[id].kind) {
            (delta, true, tail)
        } else {
            let (last, prefix) = stmts.split_last()?;
            (step(last, id, locals[id].kind)?, false, prefix)
        };
        let equality = test.is_none() && cmp == "==" && delta.abs() == 1;
        // A repeat guard describes when to exit, a while test when to enter.
        let inclusive = match (test.is_some(), delta > 0, cmp.as_str()) {
            (true, true, "<=") | (true, false, ">=") | (false, true, ">") | (false, false, "<") => {
                true
            }
            (true, true, "<") | (true, false, ">") | (false, true, ">=") | (false, false, "<=") => {
                false
            }
            _ if equality => false,
            _ => return None,
        };
        let mut changed = 0;
        if !payload.iter().all(|s| writes(s, &mut changed, !after))
            || changed & (1 << id) != 0
            || !invariant(stop, changed | (1 << id))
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
    }
}

impl Emitter<'_, '_> {
    pub(super) fn counted_loop(&mut self, test: Option<&Expr>, body: &Stmt) -> Option<bool> {
        let Some(plan) = Counted::parse(test, body, &self.locals) else {
            return Some(false);
        };
        let Counted { id, stop, step, .. } = plan;
        if !matches!(self.locals[id].kind, INTEGER | DOUBLE)
            || !(self.integer_expr(stop)
                || matches!(stop, Expr::Size(..) | Expr::Literal(_, DOUBLE))
                || matches!(stop, Expr::Scalar(s) | Expr::Element(s, _) if self.locals[*s].kind == DOUBLE))
        {
            return Some(false);
        }
        let (first, start_ok) = self.counter_value(&Expr::Scalar(id))?;
        let (limit, stop_ok) = if let Expr::Size(op, source) = stop {
            self.read(*source);
            let n = self.dim(*source, super::size_offset(op)?);
            if op != "length" {
                self.guard(n);
            }
            (n, None)
        } else {
            self.counter_value(stop)?
        };
        let end = self.b.create_block();
        // A cached double signature can also receive fractional values.
        // Keep the general native loop for those invocations.
        let whole = match (start_ok, stop_ok) {
            (Some(a), Some(b)) => Some(self.b.ins().band(a, b)),
            (a, b) => a.or(b),
        };
        if let Some(whole) = whole {
            let counted = self.b.create_block();
            let general = self.b.create_block();
            self.b.ins().brif(whole, counted, &[], general, &[]);
            self.b.switch_to_block(general);
            self.general_while(test, body)?;
            self.b.ins().jump(end, &[]);
            self.b.switch_to_block(counted);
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
            self.guard(reachable);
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
            self.guard(fits);
        }
        let limits = if plan.leading {
            Limits::Range(self.b.ins().iadd_imm_s(first, step), final_value)
        } else {
            Limits::Range(first, last)
        };
        self.bounded_loop(id, plan.payload, None, limits, |this| {
            if step.abs() == 1
                && let Some(pairs) = this.independent(id, plan.payload)
            {
                let distance = this.b.ins().isub(last, first);
                let distance = this.b.ins().iabs(distance);
                let count = this.b.ins().iadd_imm_s(distance, 1);
                let stride = this.b.ins().iconst(super::I64, step);
                let initial = if plan.leading {
                    this.b.ins().iadd_imm_s(first, step)
                } else {
                    first
                };
                let processed = this.indexed_prefix(pairs, initial, stride, count)?;
                let delta = this.b.ins().imul(processed, stride);
                let tail = this.b.ins().iadd(first, delta);
                this.advance_counter(id, tail)?;
                let more = this.b.ins().icmp(I::UnsignedLessThan, processed, count);
                this.loop_test(more, end);
            }
            this.emit_counted(&plan, last)
        })?;
        self.b.ins().jump(end, &[]);
        self.b.switch_to_block(end);
        Some(true)
    }

    fn counter_value(&mut self, expr: &Expr) -> Option<(Value, Option<Value>)> {
        if self.integer_expr(expr) {
            Some((self.integer_value(expr)?, None))
        } else {
            let n = self.expr(expr)?;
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
