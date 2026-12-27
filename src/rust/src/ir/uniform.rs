//! Prove the conditions under which a scalar fold has an unconditional
//! body. The caller still checks the values and each fold's dependencies.
use super::{Effects, Expr, Op, Stmt, same_cell, statements};

#[derive(Clone)]
pub(crate) struct Guard<'a> {
    pub(crate) body: Vec<&'a Stmt>,
    pub(crate) input: usize,
    pub(crate) at: &'a [Expr],
    pub(crate) tests: Vec<(bool, Op, &'a Expr)>,
}

struct Branch<'a> {
    id: usize,
    saved: Option<(usize, &'a Expr)>,
    effects: Effects,
    values: Option<usize>,
}

impl<'a> Branch<'a> {
    fn stream(&self, x: &'a Expr) -> Option<(usize, &'a [Expr], bool)> {
        let x = match (x, self.saved) {
            (Expr::Scalar(t), Some((v, rhs))) if v == *t => rhs,
            _ => x,
        };
        let (abs, x) = match x {
            Expr::Unary(Op::Abs, x) => (true, &**x),
            x => (false, x),
        };
        match (self.values, x) {
            (None, Expr::Element(s, at)) if !self.effects.writes(*s) => Some((*s, at, abs)),
            (Some(s), Expr::Scalar(i)) if *i == self.id && !self.effects.writes(s) => {
                Some((s, &[], abs))
            }
            _ => None,
        }
    }

    fn test(&self, guard: &mut Guard<'a>, expr: &'a Expr, take: bool) -> Option<()> {
        if let Expr::Unary(Op::Not, x) = expr {
            return self.test(guard, x, !take);
        }
        let Expr::Binary(op, a, b) = expr else {
            return None;
        };
        // On these paths both operands are always evaluated. Other paths
        // may short-circuit a read, so retain the original conditional.
        if matches!(
            (op, take),
            (Op::AndThen | Op::And, true) | (Op::OrElse | Op::Or, false)
        ) {
            self.test(guard, a, take)?;
            return self.test(guard, b, take);
        }
        let ((source, at, abs), bound, swapped) = if let Some(stream) = self.stream(a) {
            (stream, &**b, false)
        } else {
            (self.stream(b)?, &**a, true)
        };
        if !self.effects.with_counter(self.id).invariant(bound)
            || !matches!(bound, Expr::Literal(..) | Expr::Scalar(_))
            || (!guard.tests.is_empty() && (source != guard.input || !same_cell(at, guard.at)))
        {
            return None;
        }
        let cc = match (op, take) {
            (Op::Lt, true) | (Op::Ge, false) => Op::Lt,
            (Op::Gt, true) | (Op::Le, false) => Op::Gt,
            (Op::Le, true) | (Op::Gt, false) => Op::Le,
            (Op::Ge, true) | (Op::Lt, false) => Op::Ge,
            (Op::Eq, true) | (Op::Ne, false) => Op::Eq,
            (Op::Ne, true) | (Op::Eq, false) => Op::Ne,
            _ => return None,
        };
        let cc = match (cc, swapped) {
            (Op::Lt, true) => Op::Gt,
            (Op::Gt, true) => Op::Lt,
            (Op::Le, true) => Op::Ge,
            (Op::Ge, true) => Op::Le,
            _ => cc,
        };
        guard.input = source;
        guard.at = at;
        guard.tests.push((abs, cc, bound));
        Some(())
    }

    fn paths(&self, stmt: &'a Stmt, guard: Guard<'a>, paths: &mut Vec<Guard<'a>>) {
        match statements(stmt) {
            [Stmt::If(test, yes, no)] => {
                for (take, arm) in [(true, Some(&**yes)), (false, no.as_deref())] {
                    let Some(arm) = arm else { continue };
                    let mut path = guard.clone();
                    if self.test(&mut path, test, take).is_some() {
                        self.paths(arm, path, paths)
                    }
                }
            }
            body if body
                .iter()
                .all(|s| matches!(s, Stmt::Set(t,..) if *t!=self.id)) =>
            {
                let mut guard = guard;
                guard.body.extend(body);
                paths.push(guard)
            }
            _ => {}
        }
    }
}

impl<'a> Guard<'a> {
    pub(crate) fn inspect(
        id: usize,
        body: &'a [Stmt],
        effects: Effects,
        values: Option<usize>,
    ) -> Vec<Self> {
        let Some(pos) = body.iter().position(|s| matches!(s, Stmt::If(..))) else {
            return vec![];
        };
        let (prefix, rest) = body.split_at(pos);
        let [branch @ Stmt::If(test, yes, no), suffix @ ..] = rest else {
            return vec![];
        };
        if !suffix
            .iter()
            .all(|s| matches!(s, Stmt::Set(t,..) if *t!=id))
        {
            return vec![];
        }
        let saved = match prefix {
            [] => None,
            [Stmt::Set(t, at, x)] if at.is_empty() && *t != id => Some((*t, x)),
            _ => return vec![],
        };
        let mut paths = Vec::new();
        let mut guard = Self {
            body: prefix.iter().collect(),
            input: 0,
            at: &[],
            tests: Vec::new(),
        };
        let condition = Branch {
            id,
            saved,
            effects,
            values,
        };
        if no.is_none() && matches!(statements(yes), [Stmt::Next | Stmt::Break]) {
            // Only a prefix in which the transfer is never taken may
            // use this straight-line body. The tail retains the transfer.
            if condition.test(&mut guard, test, false).is_some() {
                paths.push(guard);
            }
        } else {
            condition.paths(branch, guard, &mut paths);
        }
        for path in &mut paths {
            path.body.extend(suffix);
        }
        paths
    }
}
