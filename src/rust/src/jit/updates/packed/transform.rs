//! Pointwise operations at the boundaries of a contraction. Keep each
//! rounding boundary when moving arithmetic from a scalar temporary into
//! a packed strip, including scalar-left subtraction and division.
use super::{Emitter, Expr, I64, InstBuilder, Op, Value};
use crate::ir::{Binary, Effects};
use crate::jit::{DOUBLE, MEM, Number};

pub(super) struct Transform {
    op: Binary,
    arg: Expr,
}

impl Transform {
    pub(super) fn read(expr: &Expr, effects: Effects) -> Option<(&Expr, Self)> {
        let Expr::Binary(op, a, b) = expr else {
            return None;
        };
        let op = Binary::new(*op);
        if !op.op.arithmetic() {
            return None;
        }
        let (cell, arg, op) = match (&**a, &**b) {
            (x @ Expr::Element(..), arg) => (x, arg, op),
            (arg, x @ Expr::Element(..)) => (x, arg, op.swapped()),
            _ => return None,
        };
        (matches!(arg, Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..))
            && effects.invariant(arg))
        .then(|| {
            (
                cell,
                Self {
                    op,
                    arg: arg.clone(),
                },
            )
        })
    }

    pub(super) fn same(&self, other: &Self) -> bool {
        self.op.op == other.op.op
            && self.op.reversed == other.op.reversed
            && match (&self.arg, &other.arg) {
                (Expr::Literal(a, k), Expr::Literal(b, l)) => a.to_bits() == b.to_bits() && k == l,
                (a, b) => crate::ir::same_index(a, b),
            }
    }

    pub(super) fn emit(self, e: &mut Emitter, input: usize) -> Option<(usize, Value)> {
        let Number(value, kind) = e.expr(&self.arg)?;
        if self.op.op.result(e.locals[input].kind, kind) != DOUBLE {
            return None;
        }
        let code = match (self.op.op, self.op.reversed) {
            (Op::Add, _) => 1,
            (Op::Sub, false) => 2,
            (Op::Sub, true) => 3,
            (Op::Mul, _) => 4,
            (Op::Div, false) => 5,
            (Op::Div, true) => 6,
            _ => return None,
        };
        Some((code, e.b.ins().bitcast(I64, MEM, value)))
    }
}

// The generated caller supplies three operation codes and the bit patterns
// of the captured doubles. Workers hold copies, never R bindings.
#[derive(Clone, Copy, Default)]
pub(super) struct Map {
    code: usize,
    arg: f64,
}

impl Map {
    pub(super) fn new(code: usize, bits: u64) -> Self {
        let arg = f64::from_bits(bits);
        let code = code & 7;
        let unit = matches!(code, 4 | 5) && arg == 1.;
        Self {
            code: if unit { 0 } else { code },
            arg,
        }
    }

    pub(super) fn active(self) -> bool {
        self.code != 0
    }

    #[inline]
    pub(super) fn apply(self, x: f64) -> f64 {
        match self.code {
            1 => x + self.arg,
            2 => x - self.arg,
            3 => self.arg - x,
            4 => x * self.arg,
            5 => x / self.arg,
            6 => self.arg / x,
            _ => x,
        }
    }
}
