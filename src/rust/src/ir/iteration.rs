use super::{Effects, Expr, Op, Selectors, Stmt};
fn step(stmt: &Stmt, id: usize) -> Option<(&Expr, bool)> {
    let Stmt::Set(dest, at, rhs) = single(stmt) else {
        return None;
    };
    if *dest != id || !at.is_empty() {
        return None;
    }
    let (op, amount) = super::recurrence(rhs, id, at)?;
    let subtract = match *op {
        Op::Add => false,
        Op::Sub => true,
        _ => return None,
    };
    Some(match amount {
        Expr::Unary(op, x) if *op == Op::Sub => (x, !subtract),
        Expr::Unary(op, x) if *op == Op::Add => (x, subtract),
        x => (x, subtract),
    })
}

pub(crate) fn single(stmt: &Stmt) -> &Stmt {
    match stmt {
        Stmt::Block(stmts) if stmts.len() == 1 => single(&stmts[0]),
        _ => stmt,
    }
}

pub(crate) fn exit_test(stmt: &Stmt) -> Option<&Expr> {
    match single(stmt) {
        Stmt::If(test, yes, None) if matches!(single(yes), Stmt::Break) => Some(test),
        _ => None,
    }
}

pub(crate) struct Counted<'a> {
    pub(crate) id: usize,
    pub(crate) payload: &'a [Stmt],
    pub(crate) step: (&'a Expr, bool),
    pub(crate) leading: bool,
    pub(crate) after: bool,
    pub(crate) stop: &'a Expr,
    pub(crate) enter: Op,
    pub(crate) selectors: Selectors<'a>,
}

impl<'a> Counted<'a> {
    pub(crate) fn visits(&self, first: i64, bound: i64, step: i64) -> Option<u64> {
        let distance = bound - first;
        if self.enter == Op::Ne {
            let count = distance.checked_div(step)?;
            return (count > 0 && count * step == distance).then_some(count as u64);
        }
        let ascending = matches!(self.enter, Op::Lt | Op::Le);
        if step == 0 || ascending != (step > 0) {
            return None;
        }
        let inclusive = matches!(self.enter, Op::Le | Op::Ge);
        let span = if ascending { distance } else { -distance } + i64::from(inclusive);
        let count = (span.max(0) as u64).div_ceil(step.unsigned_abs());
        Some(count.max(u64::from(self.after)))
    }

    pub(crate) fn parse(test: Option<&'a Expr>, body: &'a Stmt, sharing: bool) -> Option<Self> {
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
        let candidate = |counter: &Expr, stop, cmp: Op| {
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
                (true, Op::Le) | (false, Op::Gt) => Op::Le,
                (true, Op::Lt) | (false, Op::Ge) => Op::Lt,
                (true, Op::Ge) | (false, Op::Lt) => Op::Ge,
                (true, Op::Gt) | (false, Op::Le) => Op::Gt,
                (true, Op::Ne) | (false, Op::Eq) => Op::Ne,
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
        candidate(left, right, *cmp).or_else(|| {
            let reversed = match *cmp {
                Op::Lt => Op::Gt,
                Op::Gt => Op::Lt,
                Op::Le => Op::Ge,
                Op::Ge => Op::Le,
                op => op,
            };
            candidate(right, left, reversed)
        })
    }
}

pub(crate) fn literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Literal(n, crate::INTEGER | crate::DOUBLE)
            if n.abs() <= i32::MAX as f64 && n.fract() == 0.0 =>
        {
            Some(*n as i64)
        }
        _ => None,
    }
}

// Match a single addition/subtraction only. Collapsing several operations
// could mask an intermediate integer overflow.
pub(crate) fn split_shift(expr: &Expr) -> (&Expr, i64) {
    if let Expr::Binary(op, a, b) = expr {
        if let Some(n) = literal(b) {
            match *op {
                Op::Add => return (a, n),
                Op::Sub => return (a, -n),
                _ => {}
            }
        } else if *op == Op::Add
            && let Some(n) = literal(a)
        {
            return (b, n);
        }
    }
    (expr, 0)
}

pub(crate) fn shifted(expr: &Expr) -> Option<(usize, i64)> {
    let (Expr::Scalar(i), shift) = split_shift(expr) else {
        return None;
    };
    Some((*i, shift))
}

pub(crate) fn step_value(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Unary(Op::Sub, n) => literal(n).map(|n| -n),
        Expr::Unary(Op::Add, n) => literal(n),
        _ => literal(expr),
    }
}

impl super::Sequence {
    pub(crate) fn bounds(&self) -> Option<(&Expr, &Expr)> {
        const ONE: Expr = Expr::Literal(1., crate::INTEGER);
        match self {
            Self::Count(n) => Some((&ONE, n)),
            Self::Range(a, b) | Self::Seq { from: a, to: b, .. } => Some((a, b)),
            _ => None,
        }
    }

    // A triangular edge or a short reduction can have one element.
    // With an explicit step seq.int returns 'from' on a nonzero tie
    // and 'to' at zero.
    pub(crate) fn unit_step(
        &self,
        reverse: bool,
        singleton: bool,
        integer: impl Fn(&Expr) -> bool,
    ) -> bool {
        let Self::Seq {
            from,
            to,
            by: Some(step),
            seq_int,
            ..
        } = self
        else {
            return true;
        };
        let magnitude = match step {
            Expr::Unary(_, x) => x.as_ref(),
            x => x,
        };
        if step_value(step) != Some(if reverse { -1 } else { 1 }) {
            return false;
        }
        if !seq_int {
            return matches!(magnitude, Expr::Literal(_, crate::INTEGER))
                && integer(from)
                && integer(to);
        }
        !singleton
            || (integer(from) && (integer(to) || step_value(to).is_some_and(|n| n != 0)))
            || (integer(to) && step_value(from) == Some(0))
    }

    pub(crate) fn index_kind(&self, types: &[i32]) -> Option<i32> {
        use crate::INTEGER;
        match self {
            Self::Elements(id) => Some(types[*id]),
            Self::Seq {
                from,
                to,
                by: Some(step),
                seq_int,
                ..
            } if !(*seq_int && matches!(step_value(step), Some(1 | -1))) => Some(
                from.storage(types)?
                    .max(to.storage(types)?)
                    .max(step.storage(types)?),
            ),
            _ => Some(INTEGER),
        }
    }
}
