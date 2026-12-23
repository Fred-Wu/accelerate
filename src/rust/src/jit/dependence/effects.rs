//! The parser assigns at most 64 slots per kernel. Track every binding a
//! loop can change, including nested counters and conditional assignments.
use super::{Expr, Stmt};

#[derive(Clone, Copy, Default)]
pub(in crate::jit) struct Effects {
    written: u64,
    pub(in crate::jit) transfer: bool,
    pub(in crate::jit) nested: bool,
}

impl Effects {
    pub(in crate::jit) fn inspect(body: &[Stmt]) -> Self {
        let mut effects = Self::default();
        for stmt in body {
            effects.visit(stmt);
        }
        effects
    }

    pub(in crate::jit) fn with_counter(mut self, id: usize) -> Self {
        self.written |= 1 << id;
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
            Stmt::For(id, _, inner) => {
                self.written |= 1 << id;
                self.nested = true;
                self.visit(inner);
            }
            Stmt::While(_, inner) => {
                self.nested = true;
                self.visit(inner);
            }
            Stmt::Break | Stmt::Next => self.transfer = true,
            Stmt::Output(_) => {}
        }
    }

    pub(in crate::jit) fn writes(&self, id: usize) -> bool {
        self.written & (1 << id) != 0
    }

    // Indexed writes preserve the dimensions of a native buffer. An
    // element's value also requires unchanged contents and subscripts.
    pub(in crate::jit) fn invariant(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Literal(..) | Expr::Size(..) => true,
            Expr::Scalar(id) => !self.writes(*id),
            Expr::Element(id, at) => !self.writes(*id) && at.iter().all(|i| self.invariant(i)),
            Expr::Binary(_, a, b) => self.invariant(a) && self.invariant(b),
            Expr::Unary(_, arg) => self.invariant(arg),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{INTEGER, syntax::Sequence};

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
        assert!(effects.invariant(&Expr::Size("length".into(), 63)));
        assert!(!effects.invariant(&Expr::Element(63, vec![one()])));
        for id in [0, 2, 3] {
            assert!(!effects.invariant(&Expr::Element(1, vec![Expr::Scalar(id)])));
        }
        assert!(effects.invariant(&Expr::Element(1, vec![Expr::Scalar(4)])));
    }
}
