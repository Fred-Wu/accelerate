//! The parser assigns at most 64 slots per kernel. Track every binding a
//! loop can change, including nested counters and conditional assignments.
use super::{Emitter, Expr, I, InstBuilder, Slot, Stmt, Value};
use std::mem::offset_of;

// Fixed elements in a writable binding need an invocation-specific
// check against the region that the proposed schedule would write.
#[derive(Default)]
pub(in crate::jit) struct Selectors<'a>(pub(in crate::jit) Vec<(usize, &'a [Expr])>);

impl<'a> Selectors<'a> {
    pub(in crate::jit) fn collect(&mut self, effects: Effects, expr: &'a Expr) -> bool {
        effects.stable(expr, &mut |id, at| {
            self.0.push((id, at));
            true
        })
    }

    // Map both linear and matrix selectors into the destination rectangle,
    // including any separately updated row in the same columns.
    pub(in crate::jit) fn outside(
        &self,
        e: &mut Emitter,
        dst: usize,
        rows: Value,
        columns: std::ops::Range<Value>,
        extra_row: Option<Value>,
    ) -> Option<Option<Value>> {
        let mut safe = None;
        for &(id, at) in &self.0 {
            if id != dst {
                continue;
            }
            let pos = e.element_index(id, at)?;
            let pitch = e.dim(id, offset_of!(Slot, rows));
            e.guard(pitch);
            let row = e.b.ins().urem(pos, pitch);
            let col = e.b.ins().udiv(pos, pitch);
            let mut below = e.b.ins().icmp(I::UnsignedGreaterThanOrEqual, row, rows);
            if let Some(extra) = extra_row {
                let separate = e.b.ins().icmp(I::NotEqual, row, extra);
                below = e.b.ins().band(below, separate);
            }
            let left = e.b.ins().icmp(I::UnsignedLessThan, col, columns.start);
            let right =
                e.b.ins()
                    .icmp(I::UnsignedGreaterThanOrEqual, col, columns.end);
            let sides = e.b.ins().bor(left, right);
            let clear = e.b.ins().bor(below, sides);
            safe = Some(match safe {
                None => clear,
                Some(prior) => e.b.ins().band(prior, clear),
            });
        }
        Some(safe)
    }
}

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

    pub(in crate::jit) fn without_counter(mut self, id: usize) -> Self {
        self.written &= !(1 << id);
        self
    }

    pub(in crate::jit) fn after(mut self, stmt: &Stmt) -> Self {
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

    pub(in crate::jit) fn writes(&self, id: usize) -> bool {
        self.written & (1 << id) != 0
    }

    // Indexed writes preserve the dimensions of a native buffer. An
    // element's value also requires unchanged contents and subscripts.
    pub(in crate::jit) fn invariant(&self, expr: &Expr) -> bool {
        self.stable(expr, &mut |_, _| false)
    }

    // A schedule that knows its physical stores can prove a particular
    // element unchanged even when it writes elsewhere in that binding.
    fn stable<'a>(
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
            Expr::Binary(op, a, b) if matches!(op.as_str(), "&&" | "||") => {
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
