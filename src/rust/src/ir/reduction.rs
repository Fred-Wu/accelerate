//! Separate the value carried on a reduction edge from its uses after
//! the loop. An output can consume the value more than once, use it in
//! further assignments, or store it without any intervening arithmetic.
use super::{Expr, Op, Sequence, Stmt, same_cell, single};

use std::borrow::Cow;

// The destination and the expression producing its value are independent.
// Preserve intermediate scalar assignments and their rounding boundaries.
#[derive(Clone, Copy)]
pub(crate) struct Output<'a> {
    pub acc: usize,
    loads: &'a [Stmt],
    defs: &'a [Stmt],
    pub value: &'a Expr,
    pub inputs: u64,
}

pub(crate) struct Store<'a> {
    pub dst: usize,
    pub at: &'a [Expr],
    pub mirror: bool,
    pub output: Option<Output<'a>>,
}

pub(crate) struct Reduction<'a> {
    pub acc: usize,
    pub seed: &'a Expr,
    pub counter: usize,
    pub sequence: &'a Sequence,
    pub update: Cow<'a, Expr>,
    results: &'a [Stmt],
    inputs: &'a [Stmt],
}

// A common iteration space may carry several distinct reductions.
// Consumers must still prove independence of their terms and results.
pub(crate) struct Chains<'a> {
    pub seeds: &'a [Stmt],
    pub counter: usize,
    pub sequence: &'a Sequence,
    pub inner: &'a Stmt,
    pub results: &'a [Stmt],
}

impl<'a> Chains<'a> {
    pub(crate) fn read(body: &'a [Stmt]) -> Option<Self> {
        let count = body
            .iter()
            .take_while(|s| matches!(s,Stmt::Set(_,at,_) if at.is_empty()))
            .count();
        let (seeds, tail) = body.split_at(count);
        let [Stmt::For(counter, sequence, inner), results @ ..] = tail else {
            return None;
        };
        let mut defined = 1u64 << counter;
        for seed in seeds {
            let Stmt::Set(s, ..) = seed else { return None };
            let bit = 1u64 << s;
            if defined & bit != 0 {
                return None;
            }
            defined |= bit;
        }
        (count != 0 && !results.is_empty()).then_some(Self {
            seeds,
            counter: *counter,
            sequence,
            inner,
            results,
        })
    }
}

impl<'a> Reduction<'a> {
    pub fn read(body: &'a [Stmt], types: impl FnOnce() -> Vec<i32>) -> Option<Self> {
        let Chains {
            seeds,
            counter,
            sequence,
            inner,
            results,
        } = Chains::read(body)?;
        let [Stmt::Set(acc, _, seed)] = seeds else {
            return None;
        };
        let (update, inputs) = match single(inner) {
            Stmt::Set(id, pos, rhs) if id == acc && pos.is_empty() => (Cow::Borrowed(rhs), &[][..]),
            _ => {
                let (expr, defs) = forward_inputs(inner, counter, sequence, *acc, types())?;
                (Cow::Owned(expr), defs)
            }
        };
        Some(Self {
            acc: *acc,
            seed,
            counter,
            sequence,
            update,
            results,
            inputs,
        })
    }

    pub fn store(&self, axes: &[usize]) -> Option<Store<'a>> {
        let (rest, mirror) = match self.results {
            [
                defs @ ..,
                Stmt::Set(dst, at, value),
                Stmt::Set(other, pos, copy),
            ] if dst == other
                && matches!(at.as_slice(), [Expr::Scalar(i),Expr::Scalar(j)] if super::cell(pos,*j,*i))
                && (matches!(copy, Expr::Element(t,p) if t==dst && same_cell(p,at))
                    || matches!((value,copy), (Expr::Scalar(v),Expr::Scalar(w)) if v==w)) =>
            {
                (&self.results[..defs.len() + 1], true)
            }
            _ => (self.results, false),
        };
        let (Stmt::Set(dst, at, value), defs) = rest.split_last()? else {
            return None;
        };
        if at.is_empty() {
            return None;
        }
        let mut store = Store {
            dst: *dst,
            at,
            mirror,
            output: None,
        };
        if self.inputs.is_empty()
            && defs.is_empty()
            && matches!(value, Expr::Scalar(s) if *s==self.acc)
        {
            return Some(store);
        }
        let mut inputs = 0u64;
        let mut locals = 0u64;
        // A temporary must be defined before use at each output cell.
        // Only the original value at that same cell may feed its store.
        let read = |expr: &Expr| {
            if !super::worker_expr(expr, true) {
                return None;
            }
            super::arithmetic(expr, Some(&mut 0), &mut |id, pos| {
                id != *dst || same_cell(pos, at)
            })?;
            Some(expr.bindings())
        };
        for def in self.inputs.iter().chain(defs) {
            let Stmt::Set(id, pos, rhs) = def else {
                return None;
            };
            inputs |= read(rhs)? & !locals;
            let bit = 1u64 << id;
            if !pos.is_empty()
                || axes.contains(id)
                || [self.acc, self.counter, *dst].contains(id)
                || (locals | inputs) & bit != 0
            {
                return None;
            }
            locals |= bit;
        }
        inputs |= read(value)? & !locals;
        if inputs & (1 << self.acc) == 0
            || self.update.bindings() & locals != 0
            || self.seed.bindings() & locals != 0
        {
            return None;
        }
        store.output = Some(Output {
            acc: self.acc,
            defs,
            value,
            inputs,
            loads: self.inputs,
        });
        Some(store)
    }
}

impl<'a> Output<'a> {
    pub fn definitions(self) -> impl Iterator<Item = &'a Stmt> {
        self.loads.iter().chain(self.defs)
    }
}

// Inline private reduction inputs only in the optimized expression.
// The ordinary loop retains the source statements and zero-trip behavior.
fn forward_inputs<'a>(
    inner: &'a Stmt,
    counter: usize,
    seq: &Sequence,
    accumulator: usize,
    mut kinds: Vec<i32>,
) -> Option<(Expr, &'a [Stmt])> {
    let (k, acc) = (&counter, &accumulator);
    let stmts = super::statements(inner);
    if stmts.len() < 2 {
        return None;
    }
    let start = stmts
        .iter()
        .position(|stmt| matches!(stmt,Stmt::Set(id,..) if id==acc))?;
    let (defs, updates) = stmts.split_at(start);
    let [Stmt::Set(_, at, update), rest_updates @ ..] = updates else {
        return None;
    };
    if !at.is_empty() || (!rest_updates.is_empty() && recurrence(update, *acc, at).is_none()) {
        return None;
    }
    let mut value = update.clone();
    // Join consecutive arithmetic recurrences in source order. No
    // operation may discard an invalid intermediate or turn a rounded
    // product from a prior assignment into a fused multiply-add.
    for stmt in rest_updates {
        let Stmt::Set(dst, at, rhs) = stmt else {
            return None;
        };
        if dst != acc || !at.is_empty() {
            return None;
        }
        let (op, term) = recurrence(rhs, *acc, at)?;
        if (super::multiply(&value) && matches!(op, Op::Add | Op::Sub))
            || term.bindings() & (1 << acc) != 0
        {
            return None;
        }
        let Expr::Binary(_, left, _) = rhs else {
            return None;
        };
        let (left, right) = if matches!(**left,Expr::Scalar(s) if s==*acc) {
            (value, term.clone())
        } else {
            (term.clone(), value)
        };
        value = Expr::Binary(*op, Box::new(left), Box::new(right));
    }
    let mut unused = 0u64;
    if !defs.is_empty() {
        kinds[*k] = seq.index_kind(&kinds)?;
    }
    for def in defs {
        let Stmt::Set(tmp, pos, input) = def else {
            return None;
        };
        if !pos.is_empty()
            || tmp == k
            || tmp == acc
            || unused & (1 << tmp) != 0
            || input.bindings() & (1 << acc) != 0
        {
            return None;
        }
        unused |= 1 << tmp;
        // Integer arithmetic retains its intermediate overflow guards.
        // A whole literal offset of an integer is also exact in double
        // storage. Keep floating-point product assignments explicit so
        // moving an input cannot introduce a fused multiply-add.
        let kind = input.storage(&kinds)?;
        let exact = kind == crate::INTEGER
            || super::shifted(input).is_some_and(|(id, _)| kinds[id] == crate::INTEGER);
        match input {
            Expr::Element(..) | Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..) => {}
            Expr::Unary(Op::Add | Op::Sub | Op::Abs, _) if exact => {}
            Expr::Binary(op, ..) if op.arithmetic() && exact => {}
            _ => return None,
        }
        kinds[*tmp] = kind;
    }
    if !defs.is_empty() {
        let mut budget = super::MAX_NODES;
        forward_loads(&mut value, defs, &mut unused, &mut budget)?;
        if unused != 0 {
            return None;
        }
    }
    Some((value, defs))
}

// A chain such as p <- ix[q, q] can duplicate a subscript at each
// substitution. Bound the expanded expression by the front-end budget.
fn forward_loads(x: &mut Expr, defs: &[Stmt], unused: &mut u64, budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    let children = match x {
        Expr::Scalar(slot) => {
            // An input sees only definitions preceding its assignment.
            for (i, def) in defs.iter().enumerate() {
                if let Stmt::Set(id, _, input) = def
                    && id == slot
                {
                    *unused &= !(1 << id);
                    *x = input.clone();
                    return forward_loads(x, &defs[..i], unused, budget);
                }
            }
            return Some(());
        }
        Expr::Unary(_, v) => return forward_loads(v, defs, unused, budget),
        Expr::Binary(op, a, b) if !op.lazy() => {
            forward_loads(a, defs, unused, budget)?;
            return forward_loads(b, defs, unused, budget);
        }
        Expr::Element(_, indices) => indices,
        Expr::Call(target, args) if target.reorderable => args,
        _ => return Some(()),
    };
    for child in children {
        forward_loads(child, defs, unused, budget)?;
    }
    Some(())
}

// A register and an indexed cell have the same recurrence relation.
// Retain the order of non-commutative operands and of successive updates.
pub(crate) fn recurrence<'a>(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<(&'a Op, &'a Expr)> {
    let Expr::Binary(op, a, b) = expr else {
        return None;
    };
    let prior = |x: &Expr| match x {
        Expr::Scalar(s) => *s == id && at.is_empty(),
        Expr::Element(s, p) => *s == id && same_cell(p, at),
        _ => false,
    };
    match *op {
        Op::Add | Op::Sub | Op::Mul | Op::Div if prior(a) => Some((op, b)),
        Op::Add | Op::Mul if prior(b) => Some((op, a)),
        _ => None,
    }
}

/// Keep both operators and operand order through scheduling. A product
/// with an additive recurrence is one possible register implementation.
pub(crate) struct BinaryUpdate<'a> {
    pub update: Op,
    pub combine: Op,
    pub factors: [&'a Expr; 2],
}

impl<'a> BinaryUpdate<'a> {
    pub(crate) fn read(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<Self> {
        let (op, x) = recurrence(expr, id, at)?;
        Self::term(*op, x)
    }

    pub(crate) fn term(update: Op, x: &'a Expr) -> Option<Self> {
        let Expr::Binary(combine, a, b) = x else {
            return None;
        };
        (update.arithmetic() && combine.arithmetic()).then_some(Self {
            update,
            combine: *combine,
            factors: [a, b],
        })
    }
}

/// A product independent of the layout and of the storage of its sum.
pub(crate) struct Product<'a> {
    pub subtract: bool,
    pub factors: [&'a Expr; 2],
}

impl<'a> Product<'a> {
    pub fn read(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<Self> {
        let BinaryUpdate {
            update,
            combine: Op::Mul,
            factors,
        } = BinaryUpdate::read(expr, id, at)?
        else {
            return None;
        };
        matches!(update, Op::Add | Op::Sub).then_some(Self {
            subtract: update == Op::Sub,
            factors,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MatrixInput {
    pub slot: usize,
    pub offset: isize,
    pub transposed: bool,
}

impl MatrixInput {
    pub fn read(x: &Expr, row: usize, column: usize) -> Option<Self> {
        let (input, offsets) = Self::layout(x, row, column)?;
        (offsets == [0, 0]).then_some(input)
    }

    pub(super) fn layout(x: &Expr, row: usize, column: usize) -> Option<(Self, [i64; 2])> {
        let Expr::Element(slot, at) = x else {
            return None;
        };
        Self::subscripts(*slot, at, row, column)
    }

    pub(super) fn subscripts(
        slot: usize,
        at: &[Expr],
        row: usize,
        column: usize,
    ) -> Option<(Self, [i64; 2])> {
        let [a, b] = at else { return None };
        let ((i, u), (j, v)) = (super::shifted(a)?, super::shifted(b)?);
        let transposed = (i, j) != (row, column);
        if transposed && (j, i) != (row, column) {
            return None;
        }
        let offsets = if transposed { [v, u] } else { [u, v] };
        Some((
            Self {
                slot,
                offset: 0,
                transposed,
            },
            offsets,
        ))
    }
}

// A missing factor is the multiplicative identity. A vector varies
// only along the reduction axis and broadcasts across output cells.
#[derive(Clone, Copy)]
pub(crate) enum Factor {
    Matrix(MatrixInput),
    Vector(usize),
    One,
}

impl Factor {
    fn read(
        x: Option<&Expr>,
        axis: usize,
        k: usize,
        shift: i64,
        left: bool,
    ) -> Option<(Self, i64, Option<i64>)> {
        let Some(x) = x else {
            return Some((Self::One, 0, None));
        };
        if let Expr::Element(id, at) = x
            && let [index] = at.as_slice()
            && let (counter, offset) = super::shifted(index)?
            && counter == k
        {
            return Some((Self::Vector(*id), 0, Some(offset)));
        }
        let (mut input, [d, p]) = MatrixInput::layout(x, axis, k)?;
        input.transposed ^= !left;
        Some((Self::Matrix(input), d - shift, Some(p)))
    }
}

/// The logical axes describe the computation. Loop order and the
/// physical layout of each input are independent scheduling choices.
pub(crate) struct Contraction {
    pub left: Factor,
    pub right: Factor,
    pub subtract: bool,
    pub symmetric: bool,
    pub offsets: [i64; 3],
    // Translate the destination row/column and common pass coordinates
    // independently for each factor, before physical transposition.
    pub shifts: [[i64; 2]; 2],
}

impl Contraction {
    pub fn read(
        rhs: &Expr,
        id: usize,
        at: &[Expr],
        [row, column, reduce]: [usize; 3],
        [i, j]: [i64; 2],
        saved: Option<(usize, &Expr)>,
    ) -> Option<Self> {
        let mut used = false;
        let mut layout = |a: &Expr, b: Option<&Expr>| {
            let [a, b] = [Some(a), b].map(|x| match (x, saved) {
                (Some(Expr::Scalar(id)), Some((s, value))) if *id == s => {
                    used = true;
                    Some(value)
                }
                _ => x,
            });
            let ordered = |x, y| {
                let (x, dx, k) = Factor::read(x, row, reduce, i, true)?;
                let (y, dy, l) = Factor::read(y, column, reduce, j, false)?;
                Some((x, y, [[dx, k.or(l)?], [dy, l.or(k)?]]))
            };
            ordered(a, b).or_else(|| ordered(b, a))
        };
        let (subtract, first, other) =
            if let Some((op @ (Op::Add | Op::Sub), term)) = recurrence(rhs, id, at) {
                let terms = if let Expr::Binary(Op::Mul, a, b) = term {
                    layout(a, Some(b))?
                } else {
                    layout(term, None)?
                };
                (*op == Op::Sub, terms, None)
            } else {
                // Symmetric rank-two update. Keep both operations in order.
                let Expr::Binary(op, prior, next) = rhs else {
                    return None;
                };
                let first = Product::read(prior, id, at)?;
                let Expr::Binary(Op::Mul, a, b) = next.as_ref() else {
                    return None;
                };
                if !matches!(op, Op::Add | Op::Sub) || first.subtract != (*op == Op::Sub) {
                    return None;
                }
                let [x, y] = first.factors;
                (
                    first.subtract,
                    layout(x, Some(y))?,
                    Some(layout(a, Some(b))?),
                )
            };
        let (left, right, [[dx, k], [dy, l]]) = first;
        if let Some((u, v, other)) = other {
            let [
                Factor::Matrix(x),
                Factor::Matrix(y),
                Factor::Matrix(u),
                Factor::Matrix(v),
            ] = [left, right, u, v]
            else {
                return None;
            };
            if [[dy, l], [dx, k]] != other
                || u.slot != y.slot
                || v.slot != x.slot
                || u.transposed == y.transposed
                || v.transposed == x.transposed
            {
                return None;
            }
        }
        if saved.is_some() && !used {
            return None;
        }
        Some(Self {
            left,
            right,
            subtract,
            symmetric: other.is_some(),
            offsets: [i, j, k],
            shifts: [[dx, 0], [l - k, dy]],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_subscripts_respect_the_expression_budget() {
        let defs: Vec<_> = (1..=12)
            .map(|i| {
                let prior = Expr::Scalar(i - 1);
                Stmt::Set(i, vec![], Expr::Element(13, vec![prior.clone(), prior]))
            })
            .collect();
        for (depth, fits) in [(3, true), (12, false)] {
            let mut value = Expr::Scalar(depth);
            let mut unused = (2u64 << depth) - 2;
            let mut budget = crate::ir::MAX_NODES;
            let result = forward_loads(&mut value, &defs[..depth], &mut unused, &mut budget);
            assert_eq!(result.is_some(), fits);
            if fits {
                assert_eq!(unused, 0);
            }
        }
    }
}
