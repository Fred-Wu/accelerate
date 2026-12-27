//! Pointwise operations at the boundaries of a contraction. Keep each
//! rounding boundary when moving arithmetic from a scalar temporary into
//! a packed strip, including scalar-left subtraction and division.
use super::{Emitter, Expr, I64, InstBuilder, Op, Value};
use crate::ir::{Binary, Effects};
use crate::jit::{DOUBLE, MEM, Number};

// Only scalar expression trees can move to the preheader. The caller
// also verifies that none of the referenced bindings changes in the nest.
pub(super) fn scalar(x: &Expr) -> bool {
    match x {
        Expr::Literal(..) | Expr::Scalar(_) | Expr::Size(..) => true,
        Expr::Unary(_, x) => scalar(x),
        Expr::Binary(_, x, y) => scalar(x) && scalar(y),
        _ => false,
    }
}

// Index equality treats both zeros as the same subscript. Coefficients
// must preserve the sign of every literal, including inside a calculation.
fn same_arg(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Literal(x, k), Expr::Literal(y, l)) => x.to_bits() == y.to_bits() && k == l,
        (Expr::Unary(op, x), Expr::Unary(other, y)) => op == other && same_arg(x, y),
        (Expr::Binary(op, x, y), Expr::Binary(other, u, v)) => {
            op == other && same_arg(x, u) && same_arg(y, v)
        }
        (a, b) => crate::ir::same_index(a, b),
    }
}

pub(super) struct Transform {
    op: Binary,
    arg: Expr,
    unary: bool,
}

impl Transform {
    pub(super) fn read(expr: &Expr, effects: Effects) -> Option<(&Expr, Self)> {
        if let Expr::Unary(op @ (Op::Add | Op::Sub | Op::Abs), cell) = expr
            && matches!(cell.as_ref(), Expr::Element(..))
        {
            // Multiplication by either sign preserves signed zero.
            let operation = if *op == Op::Abs { Op::Abs } else { Op::Mul };
            let sign = if *op == Op::Sub { -1. } else { 1. };
            return Some((
                cell,
                Self {
                    unary: true,
                    op: Binary::new(operation),
                    arg: Expr::Literal(sign, DOUBLE),
                },
            ));
        }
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
        (scalar(arg) && effects.invariant(arg)).then(|| {
            (
                cell,
                Self {
                    op,
                    arg: arg.clone(),
                    unary: false,
                },
            )
        })
    }

    // Unary signs and absolute value cannot overflow a nonmissing R
    // integer. A binary integer operation still needs its overflow guard.
    pub(super) fn kind(&self, input: i32) -> i32 {
        if self.unary {
            input.max(crate::INTEGER)
        } else {
            DOUBLE
        }
    }

    pub(super) fn same(&self, other: &Self) -> bool {
        self.unary == other.unary
            && self.op.op == other.op.op
            && self.op.reversed == other.op.reversed
            && same_arg(&self.arg, &other.arg)
    }

    pub(super) fn emit(self, e: &mut Emitter, input: usize) -> Option<(usize, Value)> {
        if self.unary && matches!(self.arg, Expr::Literal(-1., _)) {
            // The physical source can alternate inside a symmetric
            // update. Resolve its storage at the point of the load.
            return Some((8, e.b.ins().iconst(I64, 0)));
        }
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
            (Op::Abs, _) => 7,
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
        let code = code & 15;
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
    pub(super) fn apply(self, x: f64, narrow: bool) -> f64 {
        match self.code {
            1 => x + self.arg,
            2 => x - self.arg,
            3 => self.arg - x,
            4 => x * self.arg,
            5 => x / self.arg,
            6 => self.arg / x,
            7 => x.abs(),
            8 if narrow => 0. - x,
            8 => -x,
            _ => x,
        }
    }
}
