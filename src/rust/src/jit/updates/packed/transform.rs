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

pub(super) struct Transform(Vec<Step>);

struct Step {
    op: Binary,
    arg: Expr,
    unary: bool,
}

impl Transform {
    pub(super) fn read(expr: &Expr, effects: Effects) -> Option<(&Expr, Self)> {
        let mut steps = Vec::new();
        let mut x = expr;
        while !matches!(x, Expr::Element(..)) {
            let step = match x {
                Expr::Unary(op @ (Op::Add | Op::Sub | Op::Abs), inner) => {
                    x = inner;
                    Step {
                        unary: true,
                        op: Binary::new(if *op == Op::Abs { Op::Abs } else { Op::Mul }),
                        arg: Expr::Literal(if *op == Op::Sub { -1. } else { 1. }, DOUBLE),
                    }
                }
                Expr::Binary(op, a, b) if op.arithmetic() => {
                    let op = Binary::new(*op);
                    let (inner, arg, op) = if scalar(b) {
                        (a, b, op)
                    } else if scalar(a) {
                        (b, a, op.swapped())
                    } else {
                        return None;
                    };
                    if !effects.invariant(arg) {
                        return None;
                    }
                    x = inner;
                    Step {
                        op,
                        arg: (**arg).clone(),
                        unary: false,
                    }
                }
                _ => return None,
            };
            steps.push(step);
        }
        steps.reverse();
        (!steps.is_empty()).then_some((x, Self(steps)))
    }

    // Unary signs and absolute value cannot overflow a nonmissing R
    // integer. Every binary operation must already produce a double.
    pub(super) fn kind(&self, input: i32) -> i32 {
        if self.0.iter().all(|s| s.unary) {
            input.max(crate::INTEGER)
        } else {
            DOUBLE
        }
    }

    // The final result can be double even when an earlier addition
    // needs R's integer overflow check. Validate both physical inputs
    // of an alternating product before selecting a packed traversal.
    pub(super) fn check(&self, mut kind: i32, types: &[i32]) -> Option<()> {
        for step in &self.0 {
            if step.unary {
                kind = kind.max(crate::INTEGER);
            } else {
                kind = step.op.op.result(kind, step.arg.storage(types)?);
                if kind != DOUBLE {
                    return None;
                }
            }
        }
        Some(())
    }

    pub(super) fn same(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().zip(&other.0).all(|(a, b)| {
                a.unary == b.unary
                    && a.op.op == b.op.op
                    && a.op.reversed == b.op.reversed
                    && same_arg(&a.arg, &b.arg)
            })
    }

    pub(super) fn emit(self, e: &mut Emitter, input: usize) -> Option<(usize, Value)> {
        use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
        let mut kind = e.locals[input].kind;
        if let [one] = self.0.as_slice() {
            return one.emit(e, kind);
        }
        // Capture the chain once on the caller's stack. A zero code
        // terminates it. The synchronous panel call joins all readers.
        let bytes = u32::try_from(self.0.len() * 16 + 8).ok()?;
        let slot =
            e.b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, bytes, 3));
        let base = e.b.ins().stack_addr(I64, slot, 0);
        for (index, step) in self.0.iter().enumerate() {
            let (code, value) = step.emit(e, kind)?;
            let code = e.b.ins().iconst(I64, code as i64);
            e.b.ins().store(MEM, code, base, (16 * index) as i32);
            e.b.ins().store(MEM, value, base, (16 * index + 8) as i32);
            if !step.unary {
                kind = DOUBLE;
            }
        }
        let zero = e.b.ins().iconst(I64, 0);
        e.b.ins().store(MEM, zero, base, (bytes - 8) as i32);
        Some((CHAIN, base))
    }
}

impl Step {
    fn emit(&self, e: &mut Emitter, input: i32) -> Option<(usize, Value)> {
        if self.unary && self.op.op == Op::Mul {
            // The physical source can alternate inside a symmetric
            // update. Resolve its storage at the point of the load.
            let code = if matches!(self.arg, Expr::Literal(-1., _)) {
                8
            } else {
                10
            };
            return Some((code, e.b.ins().iconst(I64, 0)));
        }
        let Number(value, kind) = e.expr(&self.arg)?;
        if self.op.op.result(input, kind) != DOUBLE {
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

const CHAIN: usize = 9;

// A single operation carries the coefficient inline. Longer expressions
// carry the address of the captured operations for this invocation.
#[derive(Clone, Copy, Default)]
pub(super) struct Map {
    code: usize,
    bits: u64,
}

impl Map {
    // SAFETY: a CHAIN operand must point to the terminated stack area
    // produced by Transform::emit for the duration of every panel job.
    pub(super) unsafe fn new(code: usize, bits: u64) -> Self {
        let code = code & 15;
        let unit = code == 10 || (matches!(code, 4 | 5) && f64::from_bits(bits) == 1.);
        Self {
            code: if unit { 0 } else { code },
            bits,
        }
    }

    pub(super) fn active(self) -> bool {
        self.code != 0
    }

    #[inline]
    pub(super) fn apply(self, mut x: f64, mut narrow: bool) -> f64 {
        if self.code != CHAIN {
            return operation(self.code, x, f64::from_bits(self.bits), narrow);
        }
        let mut p = self.bits as *const u64;
        // SAFETY: Map::new requires the immutable operation list and its
        // sentinel to remain live until all workers have returned.
        unsafe {
            while *p != 0 {
                let code = *p as usize;
                x = operation(code, x, f64::from_bits(*p.add(1)), narrow);
                narrow &= matches!(code, 7 | 8 | 10);
                p = p.add(2);
            }
        }
        x
    }
}

#[inline]
fn operation(code: usize, x: f64, arg: f64, narrow: bool) -> f64 {
    match code {
        1 => x + arg,
        2 => x - arg,
        3 => arg - x,
        4 => x * arg,
        5 => x / arg,
        6 => arg / x,
        7 => x.abs(),
        8 if narrow => 0. - x,
        8 => -x,
        _ => x,
    }
}
