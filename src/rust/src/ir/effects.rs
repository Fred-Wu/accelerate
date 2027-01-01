use super::{Expr, Sequence, Stmt};

#[derive(Clone, Copy, Default)]
pub(crate) struct Effects {
    written: u64,
    pub(crate) transfer: bool,
    pub(crate) nested: bool,
}

impl Effects {
    pub(crate) fn inspect(body: &[Stmt]) -> Self {
        let mut effects = Self::default();
        for stmt in body {
            effects.visit(stmt);
        }
        effects
    }

    pub(crate) fn with_counter(mut self, id: usize) -> Self {
        self.written |= 1 << id;
        self
    }

    pub(crate) fn without_counter(mut self, id: usize) -> Self {
        self.written &= !(1 << id);
        self
    }

    pub(crate) fn after(mut self, stmt: &Stmt) -> Self {
        self.visit(stmt);
        self
    }

    fn visit(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Set(id, ..) => self.written |= 1 << id,
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.visit(s);
                }
            }
            Stmt::If(_, yes, no) => {
                self.visit(yes);
                if let Some(no) = no {
                    self.visit(no);
                }
            }
            Stmt::For(_, _, inner) | Stmt::While(_, inner) => {
                // Nested writes remain visible. A break or next only
                // transfers control within the loop that owns it.
                let transfer = self.transfer;
                self.nested = true;
                if let Stmt::For(id, ..) = stmt {
                    self.written |= 1 << id;
                }
                self.visit(inner);
                self.transfer = transfer;
            }
            Stmt::Break | Stmt::Next => self.transfer = true,
            Stmt::Output(_) => {}
        }
    }

    pub(crate) fn writes(&self, id: usize) -> bool {
        self.changes(1 << id)
    }

    pub(crate) fn changes(&self, bindings: u64) -> bool {
        self.written & bindings != 0
    }

    // Indexed writes preserve the dimensions of a native buffer. An
    // element's value also requires unchanged contents and subscripts.
    pub(crate) fn invariant(&self, expr: &Expr) -> bool {
        self.stable(expr, &mut |_, _| false)
    }

    // A schedule that knows its physical stores can prove a particular
    // element unchanged even when it writes elsewhere in that binding.
    pub(crate) fn stable<'a>(
        &self,
        expr: &'a Expr,
        check: &mut impl FnMut(usize, &'a [Expr]) -> bool,
    ) -> bool {
        match expr {
            Expr::Literal(..) | Expr::Size(..) => true,
            Expr::Scalar(id) => !self.writes(*id),
            Expr::Element(id, at) => {
                at.iter().all(|i| self.stable(i, check)) && (!self.writes(*id) || check(*id, at))
            }
            Expr::Binary(op, a, b) if op.lazy() => {
                // A later overlap check cannot undo a speculative read of
                // a promise that the left operand would have skipped.
                self.invariant(a) && self.invariant(b)
            }
            Expr::Binary(_, a, b) => self.stable(a, check) && self.stable(b, check),
            Expr::Unary(_, arg) | Expr::Temporary(_, arg) => self.stable(arg, check),
            _ => false,
        }
    }
}

impl Stmt {
    // Work backwards to find values read before their first assignment.
    // Possible reads take the union of branches. Required reads must
    // occur on every path, including when a loop has no iterations.
    pub(crate) fn live_in(&self, after: u64, required: bool) -> u64 {
        let reads = |x: &Expr| x.reads(required);
        match self {
            Self::Block(stmts) => stmts
                .iter()
                .rev()
                .fold(after, |live, s| s.live_in(live, required)),
            Self::Set(id, at, rhs) if at.is_empty() => (after & !(1 << id)) | reads(rhs),
            Self::Set(id, at, rhs) => {
                let live = after | (1 << id) | reads(rhs);
                at.iter().fold(live, |bits, x| bits | reads(x))
            }
            Self::If(test, yes, no) => {
                let yes = yes.live_in(after, required);
                let no = no.as_ref().map_or(after, |s| s.live_in(after, required));
                reads(test) | if required { yes & no } else { yes | no }
            }
            Self::For(id, seq, body) => {
                let bounds = match seq {
                    Sequence::Elements(src) => 1 << src,
                    Sequence::Count(n) => reads(n),
                    Sequence::Range(a, b) => reads(a) | reads(b),
                    Sequence::Seq { from, to, by, .. } => {
                        reads(from) | reads(to) | by.as_ref().map_or(0, reads)
                    }
                };
                if required {
                    bounds
                } else {
                    bounds | ((after | body.live_in(0, false)) & !(1 << id))
                }
            }
            Self::While(test, body) => {
                let test = test.as_ref().map_or(0, reads);
                if required {
                    test
                } else {
                    after | test | body.live_in(0, false)
                }
            }
            Self::Output(x) => after | reads(x),
            Self::Break | Self::Next if required => 0,
            Self::Break | Self::Next => after,
        }
    }
}

impl Expr {
    pub(crate) fn bindings(&self) -> u64 {
        self.reads(false)
    }

    fn reads(&self, required: bool) -> u64 {
        let operands = |args: &[Expr]| args.iter().fold(0, |bits, x| bits | x.reads(required));
        match self {
            Self::Literal(..) => 0,
            Self::Size(_, id) | Self::Scalar(id) => 1 << id,
            Self::Element(id, at) => (1 << id) | operands(at),
            Self::Unary(_, x) | Self::Temporary(_, x) => x.reads(required),
            Self::Binary(op, x, _) if required && op.lazy() => x.reads(true),
            Self::Binary(_, x, y) => x.reads(required) | y.reads(required),
            Self::Call(_, args) => operands(args),
            Self::Helper(..) if required => 0,
            Self::Helper(..) => u64::MAX,
        }
    }
}

// Fixed elements in a writable binding need an invocation-specific
// check against the region that the proposed schedule would write.
#[derive(Default)]
pub(crate) struct Selectors<'a>(pub(crate) Vec<(usize, &'a [Expr])>);

impl<'a> Selectors<'a> {
    pub(crate) fn collect(&mut self, effects: Effects, expr: &'a Expr) -> bool {
        effects.stable(expr, &mut |id, at| {
            self.0.push((id, at));
            true
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{INTEGER, ir::Sequence};

    fn one() -> Expr {
        Expr::Literal(1., INTEGER)
    }

    #[test]
    fn nested_assignments_change_contents_and_selectors() {
        let body = Stmt::For(
            3,
            Sequence::Count(one()),
            Box::new(Stmt::If(
                one(),
                Box::new(Stmt::Set(63, vec![one()], one())),
                Some(Box::new(Stmt::While(
                    Some(one()),
                    Box::new(Stmt::Set(2, vec![], one())),
                ))),
            )),
        );
        let effects = Effects::inspect(&[body]).with_counter(0);
        assert!(effects.nested);
        assert!(effects.invariant(&Expr::Size(crate::ir::Dimension::Length, 63)));
        assert!(!effects.invariant(&Expr::Element(63, vec![one()])));
        for id in [0, 2, 3] {
            assert!(!effects.invariant(&Expr::Element(1, vec![Expr::Scalar(id)])));
        }
        assert!(effects.invariant(&Expr::Element(1, vec![Expr::Scalar(4)])));
    }
}
