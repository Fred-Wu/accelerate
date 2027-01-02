//! Keep integral subscripts and their local temporaries in integer registers.
//! Widen to 64 bits before arithmetic so R's overflow and NA guards are exact.
use super::{
    Emitter, Expr, F64, I, I32, I64, INTEGER, InstBuilder, Local, LoopIndex, MEM, Slot, Stmt,
    UNBOUND, Value,
};
use crate::ir::Op;
use std::mem::offset_of;

impl Emitter<'_, '_> {
    // For i <- rows[k] + shift followed by y[i] <- ..., the checked
    // position also proves that i is a non-missing R integer. Both the
    // shift and the buffer length fit in an R integer, so NA_INTEGER
    // plus the shift can never reach 1. Widen before adding the shift.
    pub(super) fn indexed_store(&mut self, binding: &Stmt, store: &Stmt) -> Option<bool> {
        let (Stmt::Set(i, at, value), Stmt::Set(dst, indices, _)) = (binding, store) else {
            return Some(false);
        };
        if !at.is_empty() || !matches!(indices.as_slice(), [Expr::Scalar(j)] if i == j) {
            return Some(false);
        }
        let (base, _) = super::bounds::split_shift(value);
        if !matches!(base, Expr::Element(..)) || !self.integer_expr(value) {
            return Some(false);
        }
        let offset = offset_of!(Slot, len);
        let zero_based = self.subscript(value, *dst, offset)?;
        let one_based = self.b.ins().iadd_imm_s(zero_based, 1);
        self.assign_integer(*i, one_based)?;
        self.locals[*i].index = Some(LoopIndex {
            one_based,
            bound: Some((*dst, offset)),
        });
        self.statement(store, None)?;
        self.locals[*i].index = None;
        Some(true)
    }

    pub(super) fn condition(&mut self, expr: &Expr) -> Option<Value> {
        if let Expr::Binary(op, a, b) = expr
            && let Some(cc) = op.integer_cc()
            && self.integer_expr(a)
            && self.integer_expr(b)
        {
            let a = self.integer_value(a)?;
            let b = self.integer_value(b)?;
            return Some(self.b.ins().icmp(cc, a, b));
        }
        let value = self.expr(expr)?;
        Some(self.truth(value.0))
    }

    pub(super) fn scalar_value(&mut self, local: Local) -> Value {
        let v = self.b.use_var(local.scalar);
        if local.kind == INTEGER && self.b.func.dfg.value_type(v) == I64 {
            self.b.ins().fcvt_from_sint(F64, v)
        } else {
            v
        }
    }

    pub(super) fn assign_integer(&mut self, id: usize, value: Value) -> Option<()> {
        if self.locals[id].tag.is_some() {
            let value = self.b.ins().fcvt_from_sint(F64, value);
            return self.assign(id, &[], super::Number::fixed(value, INTEGER));
        }
        let local = &mut self.locals[id];
        if local.kind == UNBOUND {
            local.scalar = self.b.declare_var(I64);
            local.kind = INTEGER;
        } else if local.kind != INTEGER {
            return None;
        }
        self.b.def_var(local.scalar, value);
        self.write(id);
        Some(())
    }

    // Decide before emitting any code so an unsupported expression is
    // evaluated only once by the ordinary numeric path.
    pub(super) fn integer_expr(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Literal(_, INTEGER) => true,
            Expr::Scalar(i) if self.locals[*i].index.is_some() => true,
            Expr::Scalar(i) | Expr::Element(i, _) => {
                self.locals[*i].kind == INTEGER && self.locals[*i].tag.is_none()
            }
            Expr::Binary(op, a, b) => {
                matches!(*op, Op::Add | Op::Sub | Op::Mul)
                    && self.integer_expr(a)
                    && self.integer_expr(b)
            }
            _ => false,
        }
    }

    // Only the final scalar or element can defer its NA test to a
    // subscript guard. Any indices used to load it are checked normally.
    pub(super) fn raw_integer(&mut self, expr: &Expr) -> Option<Value> {
        match expr {
            Expr::Scalar(i) => {
                let local = self.locals[*i];
                if let Some(index) = local.index {
                    return Some(index.one_based);
                }
                self.read(*i);
                Some(self.b.use_var(local.scalar))
            }
            Expr::Element(i, indices) => {
                let addr = self.address(*i, indices)?;
                let value = self.b.ins().load(I32, MEM, addr, 0);
                Some(self.b.ins().sextend(I64, value))
            }
            _ => None,
        }
    }

    pub(super) fn integer_value(&mut self, expr: &Expr) -> Option<Value> {
        let v = match expr {
            Expr::Literal(x, INTEGER) => return Some(self.b.ins().iconst(I64, *x as i64)),
            Expr::Scalar(i) => {
                let v = self.raw_integer(expr)?;
                if self.locals[*i].index.is_some() || !self.locals[*i].may_be_missing() {
                    return Some(v);
                }
                v
            }
            Expr::Element(..) => self.raw_integer(expr)?,
            Expr::Binary(op, a, b) => {
                let a = self.integer_value(a)?;
                let b = self.integer_value(b)?;
                let result = match *op {
                    Op::Add => self.b.ins().iadd(a, b),
                    Op::Sub => self.b.ins().isub(a, b),
                    Op::Mul => self.b.ins().imul(a, b),
                    _ => return None,
                };
                let abs = self.b.ins().iabs(result);
                let ok = self
                    .b
                    .ins()
                    .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
                self.guard(ok);
                return Some(result);
            }
            _ => return None,
        };
        // Only array elements and direct iteration over a vector can
        // supply NA_INTEGER. Other scalar inputs were checked at entry.
        let valid = self.b.ins().icmp_imm_s(I::NotEqual, v, i32::MIN as i64);
        self.guard(valid);
        Some(v)
    }
}

impl Op {
    pub(super) fn integer_cc(self) -> Option<I> {
        match self {
            Op::Eq => Some(I::Equal),
            Op::Ne => Some(I::NotEqual),
            Op::Lt => Some(I::SignedLessThan),
            Op::Le => Some(I::SignedLessThanOrEqual),
            Op::Gt => Some(I::SignedGreaterThan),
            Op::Ge => Some(I::SignedGreaterThanOrEqual),
            _ => None,
        }
    }
}
