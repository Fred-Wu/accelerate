//! The parser assigns at most 64 slots per kernel. Track every binding a
//! loop can change, including nested counters and conditional assignments.
use super::{Emitter, Expr, I, InstBuilder, Slot, Stmt, Value};
use std::mem::offset_of;

// Fixed elements in a writable binding need an invocation-specific
// check against the region that the proposed schedule would write.
#[derive(Default)]
pub(in crate::jit) struct Selectors<'a>(pub(in crate::jit) Vec<(usize, &'a [Expr])>);

#[derive(Clone, Copy)]
pub(in crate::jit) enum ColumnUse {
    Setup,
    RowBound,
    Cell,
}

// Each schedule describes all of its stores, including scalar setup and
// results written between columns. Positions are zero based.
pub(in crate::jit) enum Region {
    Columns {
        rows: Value,
        start: Value,
        end: Value,
        prefix: Option<Value>,
        last_use: ColumnUse,
        single: Value,
    },
    Tiles {
        rows: Value,
        columns: Value,
        triangular: bool,
        packed_from: Option<Value>,
        final_use: bool,
    },
    Linear {
        start: Value,
        len: Value,
    },
}

impl Region {
    pub(in crate::jit) fn contains(&self, e: &mut Emitter, id: usize, pos: Value) -> Value {
        if let Self::Linear { start, len } = *self {
            let offset = e.b.ins().isub(pos, start);
            return e.b.ins().icmp(I::UnsignedLessThan, offset, len);
        }
        let pitch = e.dim(id, offset_of!(Slot, rows));
        // A mismatched runtime pitch rejects the schedule. Keep the
        // preliminary overlap tests defined for flat vectors as well.
        let one = e.b.ins().iconst(super::I64, 1);
        let pitch = e.b.ins().umax(pitch, one);
        let row = e.b.ins().urem(pos, pitch);
        let col = e.b.ins().udiv(pos, pitch);
        match *self {
            Self::Columns {
                rows,
                start,
                end,
                prefix,
                last_use,
                single,
            } => {
                let last = e.b.ins().iadd_imm_s(end, -1);
                let final_column = e.b.ins().icmp(I::Equal, col, last);
                let finished = e.b.ins().band(single, final_column);
                let live = e.b.ins().icmp_imm_s(I::Equal, finished, 0);
                let in_rows = e.b.ins().icmp(I::UnsignedLessThan, row, rows);
                let mut inside = if matches!(last_use, ColumnUse::Cell) {
                    let last_row = e.b.ins().iadd_imm_s(rows, -1);
                    let earlier = e.b.ins().icmp(I::UnsignedLessThan, row, last_row);
                    e.b.ins().select(finished, earlier, in_rows)
                } else {
                    e.b.ins().band(in_rows, live)
                };
                if let Some(extra) = prefix {
                    let same = e.b.ins().icmp(I::Equal, row, extra);
                    // Setup reads precede the column-local store. The
                    // inner loop bound is evaluated after that store.
                    let active = if matches!(last_use, ColumnUse::Setup) {
                        e.b.ins().band(same, live)
                    } else {
                        same
                    };
                    inside = e.b.ins().bor(inside, active);
                }
                let left = e.b.ins().icmp(I::UnsignedGreaterThanOrEqual, col, start);
                let right = e.b.ins().icmp(I::UnsignedLessThan, col, end);
                let active = e.b.ins().band(left, right);
                e.b.ins().band(active, inside)
            }
            Self::Tiles {
                rows,
                columns,
                triangular,
                packed_from,
                final_use,
            } => {
                let mut height = if triangular {
                    e.b.ins().iadd_imm_s(col, 1)
                } else {
                    rows
                };
                let mut active = e.b.ins().icmp(I::UnsignedLessThan, col, columns);
                if let Some(begin) = packed_from {
                    let past = e.b.ins().icmp(I::UnsignedGreaterThanOrEqual, col, begin);
                    active = e.b.ins().band(active, past);
                    height = e.b.ins().band_imm_s(height, -4);
                }
                if final_use {
                    let last = e.b.ins().iadd_imm_s(columns, -1);
                    let final_column = e.b.ins().icmp(I::Equal, col, last);
                    let before_store = e.b.ins().iadd_imm_s(height, -1);
                    height = e.b.ins().select(final_column, before_store, height);
                }
                let inside = e.b.ins().icmp(I::UnsignedLessThan, row, height);
                e.b.ins().band(active, inside)
            }
            Self::Linear { .. } => unreachable!(),
        }
    }
}

impl<'a> Selectors<'a> {
    pub(in crate::jit) fn collect(&mut self, effects: Effects, expr: &'a Expr) -> bool {
        match expr {
            Expr::Element(id, at) => {
                if effects.writes(*id) {
                    self.0.push((*id, at));
                }
                at.iter().all(|x| self.collect(effects, x))
            }
            Expr::Binary(op, a, b) if !matches!(op.as_str(), "&&" | "||") => {
                self.collect(effects, a) && self.collect(effects, b)
            }
            Expr::Call(target, args) if target.pure_numeric => {
                args.iter().all(|arg| self.collect(effects, arg))
            }
            Expr::Unary(_, arg) => self.collect(effects, arg),
            _ => effects.invariant(expr),
        }
    }

    pub(in crate::jit) fn outside(
        &self,
        e: &mut Emitter,
        regions: &[(usize, Region)],
    ) -> Option<Option<Value>> {
        let mut safe = None;
        for &(id, at) in &self.0 {
            let mut offset = None;
            for (_, region) in regions.iter().filter(|(slot, _)| *slot == id) {
                let pos = match offset {
                    Some(pos) => pos,
                    None => *offset.insert(e.element_index(id, at)?),
                };
                let hit = region.contains(e, id, pos);
                let clear = e.b.ins().icmp_imm_s(I::Equal, hit, 0);
                safe = Some(match safe {
                    None => clear,
                    Some(prior) => e.b.ins().band(prior, clear),
                });
            }
        }
        Some(safe)
    }
}

#[derive(Default, Clone, Copy)]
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
            Expr::Call(target, args) if target.pure_numeric => {
                args.iter().all(|arg| self.invariant(arg))
            }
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
