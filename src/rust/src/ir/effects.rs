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
            Expr::Unary(_, arg) => self.stable(arg, check),
            _ => false,
        }
    }
}

impl Stmt {
    // Which values can be read before a local assignment replaces them?
    // Work backwards through a block. A loop body may never run, whereas
    // a for loop always assigns its counter after evaluating the sequence.
    pub(crate) fn live_in(&self, after: u64) -> u64 {
        match self {
            Self::Block(stmts) => stmts.iter().rev().fold(after, |live, s| s.live_in(live)),
            Self::Set(id, at, rhs) if at.is_empty() => (after & !(1 << id)) | rhs.bindings(),
            Self::Set(id, at, rhs) => {
                let live = after | (1 << id) | rhs.bindings();
                at.iter().fold(live, |bits, x| bits | x.bindings())
            }
            Self::If(test, yes, no) => {
                test.bindings()
                    | yes.live_in(after)
                    | no.as_ref().map_or(after, |s| s.live_in(after))
            }
            Self::For(id, seq, body) => {
                let bounds = match seq {
                    Sequence::Elements(src) => 1 << src,
                    Sequence::Count(n) => n.bindings(),
                    Sequence::Range(a, b) => a.bindings() | b.bindings(),
                    Sequence::Seq { from, to, by, .. } => {
                        from.bindings() | to.bindings() | by.as_ref().map_or(0, Expr::bindings)
                    }
                };
                bounds | ((after | body.live_in(0)) & !(1 << id))
            }
            Self::While(test, body) => {
                after | test.as_ref().map_or(0, Expr::bindings) | body.live_in(0)
            }
            Self::Output(x) => after | x.bindings(),
            Self::Break | Self::Next => after,
        }
    }
}

impl Expr {
    pub(crate) fn bindings(&self) -> u64 {
        let operands = |args: &[Expr]| args.iter().fold(0, |bits, x| bits | x.bindings());
        match self {
            Self::Literal(..) => 0,
            Self::Size(_, id) | Self::Scalar(id) => 1 << id,
            Self::Element(id, at) => (1 << id) | operands(at),
            Self::Unary(_, x) => x.bindings(),
            Self::Binary(_, x, y) => x.bindings() | y.bindings(),
            Self::Call(_, args) => operands(args),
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
