//! Numerical IR shared by the R front end, scheduling passes and code generation.
//! Symbols and argument evaluation stay with the R program. Operands here
//! refer to slots and retain source order, including lazy boolean operators.
pub(crate) const MAX_NODES: usize = 512;

pub(crate) mod cost;
mod effects;
mod fold;
mod iteration;
mod ops;
mod reduction;
pub(crate) mod region;
pub(crate) mod shape;
pub(crate) mod types;
pub(crate) mod uniform;
use crate::{DOUBLE, INTEGER, functions, functions::Target};
pub(crate) use effects::{Effects, Selectors};
pub(crate) use fold::{Fold, same_cell, same_index};
pub(crate) use iteration::{Counted, exit_test, literal, shifted, single, split_shift, step_value};
pub(crate) use ops::Op;
pub(crate) use reduction::{
    Contraction, Factor, MatrixInput, Output, Product, Reduction, recurrence,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dimension {
    Length,
    Rows,
    Columns,
}

#[derive(Clone)]
pub enum Expr {
    Literal(f64, i32),
    Scalar(usize),
    // A function argument or private local. References retain the
    // defining expression for type and shape analysis and share one SSA value.
    Temporary(usize, Box<Expr>),
    Element(usize, Vec<Expr>),
    Size(Dimension, usize),
    Call(Box<functions::Target>, Vec<Expr>),
    Helper(usize, Vec<Expr>),
    Unary(Op, Box<Expr>),
    Binary(Op, Box<Expr>, Box<Expr>),
}

#[derive(Clone)]
pub enum Sequence {
    Count(Expr),
    Elements(usize),
    Range(Expr, Expr),
    Seq {
        from: Expr,
        to: Expr,
        by: Option<Expr>,
        seq_int: bool,
        order: [usize; 3],
    },
}

impl Sequence {
    pub(crate) fn can_be_empty(&self) -> bool {
        matches!(self, Self::Count(_) | Self::Elements(_))
    }
}

#[derive(Clone)]
pub enum Stmt {
    Block(Vec<Stmt>),
    Output(Expr),
    Set(usize, Vec<Expr>, Expr),
    If(Expr, Box<Stmt>, Option<Box<Stmt>>),
    For(usize, Sequence, Box<Stmt>),
    While(Option<Expr>, Box<Stmt>),
    Break,
    Next,
}

pub(crate) fn square<'a>(target: &Target, args: &'a [Expr]) -> Option<&'a Expr> {
    match args {
        [base, Expr::Literal(2., DOUBLE | INTEGER)] if target.power => Some(base),
        _ => None,
    }
}

// Only operations that propagate a missing double through every enclosing
// expression can defer the validity check to the next assignment.
// Count the numeric operations while proving that every access is safe.
pub(crate) fn arithmetic_cost(
    expr: &Expr,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    arithmetic(expr, None, access)
}

// Only move packed terms past definitions that cannot change their
// inputs, including every subscript and the base of a square.
pub(crate) fn invariant_cost(expr: &Expr, writes: Effects) -> Option<usize> {
    arithmetic(expr, Some(&mut 0), &mut |id, at| {
        !writes.writes(id) && at.iter().all(|x| writes.invariant(x))
    })
}

fn unchanged(expr: &Expr, writes: Effects) -> bool {
    invariant_cost(expr, writes).is_some()
}

pub(crate) fn arithmetic(
    expr: &Expr,
    mut sizes: Option<&mut u64>,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    match expr {
        Expr::Temporary(_, x) => arithmetic(x, sizes, access),
        Expr::Literal(_, kind) if sizes.is_some() || *kind == DOUBLE => Some(0),
        Expr::Size(_, id) => {
            *sizes? |= 1 << id;
            Some(0)
        }
        Expr::Scalar(id) => access(*id, &[]).then_some(0),
        Expr::Element(id, at) => access(*id, at).then_some(0),
        Expr::Call(target, args) => Some(1 + arithmetic(square(target, args)?, sizes, access)?),
        Expr::Unary(op, x)
            if matches!(*op, Op::Add | Op::Sub | Op::Abs)
                || (sizes.is_some() && *op == Op::Not) =>
        {
            Some(1 + arithmetic(x, sizes.as_deref_mut(), access)?)
        }
        Expr::Binary(op, x, y) if op.arithmetic() || (sizes.is_some() && op.tests_values()) => {
            // Allow less duplication for a high-latency packed divide.
            let cost = if *op == Op::Div { 4 } else { 1 };
            Some(
                cost + arithmetic(x, sizes.as_deref_mut(), access)? + arithmetic(y, sizes, access)?,
            )
        }
        _ => None,
    }
}

pub(crate) fn operands(x: &Expr, operator: Op) -> Option<[(&Expr, &Expr); 2]> {
    let Expr::Binary(op, a, b) = x else {
        return None;
    };
    (*op == operator).then_some([(a, b), (b, a)])
}

pub(crate) fn fixed_sequence(seq: &Sequence, effects: Effects) -> bool {
    let fixed = |x| effects.invariant(x);
    match seq {
        Sequence::Count(n) => fixed(n),
        Sequence::Elements(src) => !effects.writes(*src),
        Sequence::Range(a, b) => fixed(a) && fixed(b),
        Sequence::Seq { from, to, by, .. } => {
            fixed(from) && fixed(to) && by.as_ref().is_none_or(fixed)
        }
    }
}

pub(crate) fn statements(stmt: &Stmt) -> &[Stmt] {
    match stmt {
        Stmt::Block(stmts) => stmts,
        _ => std::slice::from_ref(stmt),
    }
}

pub(crate) fn cell(at: &[Expr], i: usize, j: usize) -> bool {
    matches!(at, [Expr::Scalar(r), Expr::Scalar(c)] if *r == i && *c == j)
}

// Only an explicit product in this expression may be contracted.
// A scalar reference can point at the very same SSA instruction, but
// the R assignment has already rounded that value.
pub(crate) fn multiply(x: &Expr) -> bool {
    matches!(x,Expr::Binary(op,_,_) if *op == Op::Mul)
}

impl Expr {
    // R parses signs as unary operations. Negating the literal directly
    // preserves signed zero without widening integer seeds.
    pub(crate) fn double_literal(&self) -> Option<f64> {
        match self {
            Self::Literal(value, DOUBLE) => Some(*value),
            Self::Unary(Op::Add, x) => x.double_literal(),
            Self::Unary(Op::Sub, x) => Some(-x.double_literal()?),
            _ => None,
        }
    }

    // A scalar that is established later by the emitter has no type on
    // entry. Keep the original schedule until its storage is known.
    pub(crate) fn storage(&self, types: &[i32]) -> Option<i32> {
        let kind = match self {
            Self::Literal(_, kind) => *kind,
            Self::Scalar(id) | Self::Element(id, _) => types[*id],
            Self::Size(..) => INTEGER,
            Self::Temporary(_, x) => x.storage(types)?,
            Self::Unary(op, x) => {
                let a = x.storage(types)?;
                op.result(a, a)
            }
            Self::Binary(op, x, y) => op.result(x.storage(types)?, y.storage(types)?),
            Self::Call(target, args) if target.reorderable => {
                if target.preserve_integer {
                    args.iter()
                        .try_fold(INTEGER, |kind, x| Some(kind.max(x.storage(types)?)))?
                } else {
                    DOUBLE
                }
            }
            _ => return None,
        };
        (kind != crate::UNBOUND).then_some(kind)
    }
}

pub(crate) fn pure(x: &Expr) -> bool {
    worker_expr(x, false)
}

// Inspect the whole expression, including selectors and scalar tails.
// In particular is.nan(double) calls R_IsNaN on the R thread.
pub(crate) fn worker_expr(x: &Expr, indexed: bool) -> bool {
    let allowed = |x| worker_expr(x, indexed);
    match x {
        Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..) => true,
        Expr::Temporary(_, x) => allowed(x),
        Expr::Unary(op, x) => {
            matches!(
                *op,
                Op::Add | Op::Sub | Op::Not | Op::Abs | Op::IsNa | Op::Finite | Op::Infinite
            ) && allowed(x)
        }
        Expr::Binary(op, a, b) => !op.lazy() && allowed(a) && allowed(b),
        Expr::Call(target, args) => crate::ir::square(target, args).is_some_and(allowed),
        Expr::Element(_, at) => indexed && at.iter().all(pure),
        _ => false,
    }
}
