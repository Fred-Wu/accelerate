//! Separate the value carried on a reduction edge from its uses after
//! the loop. An output can consume the value more than once, use it in
//! further assignments, or store it without any intervening arithmetic.
use super::{Binary, Expr, Op, Sequence, Stmt, same_cell, single};

use std::borrow::Cow;

// The destination and the expression producing its value are independent.
// Preserve intermediate scalar assignments and their rounding boundaries.
#[derive(Clone, Copy)]
pub(crate) struct Output<'a> {
    pub acc: usize,
    pub(crate) loads: &'a [Stmt],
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

impl<'a> Reduction<'a> {
    pub fn read(body: &'a [Stmt], types: impl FnOnce() -> Vec<i32>) -> Option<Self> {
        Self::read_with(body, types, 0, |_| false)
    }

    // Only packed callers can preflight a predicate and preserve the
    // separate rounding of a saved operand while packing each strip.
    pub fn read_with(
        body: &'a [Stmt],
        types: impl FnOnce() -> Vec<i32>,
        guard_inputs: u64,
        mapped: impl Fn(&Expr) -> bool,
    ) -> Option<Self> {
        let [
            Stmt::Set(acc, at, seed),
            Stmt::For(counter, sequence, inner),
            results @ ..,
        ] = body
        else {
            return None;
        };
        if !at.is_empty() || acc == counter || results.is_empty() {
            return None;
        }
        let (update, inputs) = match single(inner) {
            Stmt::Set(id, pos, rhs) if id == acc && pos.is_empty() => (Cow::Borrowed(rhs), &[][..]),
            _ => {
                let (expr, defs) = forward_inputs(
                    inner,
                    *counter,
                    sequence,
                    *acc,
                    types(),
                    mapped,
                    guard_inputs,
                )?;
                (Cow::Owned(expr), defs)
            }
        };
        Some(Self {
            acc: *acc,
            seed,
            counter: *counter,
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
        for (index, def) in self.inputs.iter().chain(defs).enumerate() {
            let Stmt::Set(id, pos, rhs) = def else {
                return None;
            };
            inputs |= read(rhs)? & !locals;
            let bit = 1u64 << id;
            if !pos.is_empty()
                || axes.contains(id)
                || [self.acc, self.counter, *dst].contains(id)
                || inputs & bit != 0
                || (index >= self.inputs.len() && locals & bit != 0)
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
    mapped: impl Fn(&Expr) -> bool,
    guard_inputs: u64,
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
    let [Stmt::Set(first, at, update), rest_updates @ ..] = updates else {
        return None;
    };
    if first != acc
        || !at.is_empty()
        || (!rest_updates.is_empty() && recurrence(update, *acc, at).is_none())
    {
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
        if (super::multiply(&value) && matches!(op.op, Op::Add | Op::Sub))
            || term.bindings() & (1 << acc) != 0
        {
            return None;
        }
        let (left, right) = if op.reversed {
            (term.clone(), value)
        } else {
            (value, term.clone())
        };
        value = Expr::Binary(op.op, Box::new(left), Box::new(right));
    }
    let mut unused = 0u64;
    if !defs.is_empty() {
        kinds[*k] = seq.index_kind(&kinds)?;
    }
    for (index, def) in defs.iter().enumerate() {
        let Stmt::Set(tmp, pos, input) = def else {
            return None;
        };
        if !pos.is_empty() || tmp == k || tmp == acc || input.bindings() & (1 << acc) != 0 {
            return None;
        }
        if unused & (1 << tmp) != 0 {
            let mut prior = 1 << tmp;
            let mut operand = input.clone();
            forward_saved(&mut operand, &defs[..index], &mut prior)?;
            if prior != 0 || input.storage(&kinds)? != kinds[*tmp] || !mapped(&operand) {
                return None;
            }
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
            _ => {
                let mut operand = input.clone();
                forward_saved(&mut operand, &defs[..index], &mut 0)?;
                if !mapped(&operand) {
                    return None;
                }
            }
        }
        kinds[*tmp] = kind;
    }
    if !defs.is_empty() {
        unused &= !guard_inputs;
        forward_saved(&mut value, defs, &mut unused)?;
        if unused != 0 {
            return None;
        }
    }
    Some((value, defs))
}

// A chain such as p <- ix[q, q] can duplicate a subscript at each
// substitution. Bound the expanded expression by the front-end budget.
pub(crate) fn forward_saved(x: &mut Expr, defs: &[Stmt], unused: &mut u64) -> Option<()> {
    let mut budget = super::MAX_NODES;
    forward_loads(x, defs, defs.len(), unused, &mut budget, None)
}

// The selected branch can run only if its full test succeeds. Count
// just the saved inputs that every successful evaluation must read.
pub(crate) fn forward_condition(test: &mut Expr, defs: &[Stmt]) -> Option<u64> {
    let mut budget = super::MAX_NODES;
    let mut unused = u64::MAX;
    forward_loads(test, defs, defs.len(), &mut unused, &mut budget, Some(true))?;
    Some(!unused)
}

fn forward_loads(
    x: &mut Expr,
    defs: &[Stmt],
    end: usize,
    unused: &mut u64,
    budget: &mut usize,
    required: Option<bool>,
) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    let children = match x {
        Expr::Scalar(slot) => {
            // Each read sees the latest preceding assignment. Its own
            // inputs are resolved relative to that earlier program point.
            for (i, def) in defs[..end].iter().enumerate().rev() {
                if let Stmt::Set(id, _, input) = def
                    && id == slot
                {
                    // An alias can reach an older definition. It cannot
                    // account for a newer assignment of the same name.
                    if !defs[end..]
                        .iter()
                        .any(|s| matches!(s,Stmt::Set(later,..) if later==id))
                    {
                        *unused &= !(1 << id);
                    }
                    *x = input.clone();
                    return forward_loads(x, defs, i, unused, budget, required);
                }
            }
            return Some(());
        }
        Expr::Unary(op, v) => {
            let needed = required.filter(|_| *op == Op::Not).map(|v| !v);
            return forward_loads(v, defs, end, unused, budget, needed);
        }
        Expr::Binary(op, a, b) => {
            // A true conjunction or a false disjunction requires both
            // operands. In every other lazy case the right side may be
            // skipped, including when only the left side fixes the result.
            let needed = match (*op, required) {
                (Op::AndThen | Op::And, Some(true)) | (Op::OrElse | Op::Or, Some(false)) => {
                    required
                }
                _ => None,
            };
            forward_loads(a, defs, end, unused, budget, needed)?;
            if op.lazy() && needed.is_none() {
                return forward_loads(b, defs, end, &mut 0, budget, None);
            }
            return forward_loads(b, defs, end, unused, budget, needed);
        }
        Expr::Element(_, indices) => indices,
        Expr::Call(target, args) if target.reorderable => args,
        _ => return Some(()),
    };
    for child in children {
        forward_loads(child, defs, end, unused, budget, None)?;
    }
    Some(())
}

pub(crate) fn recurrence<'a>(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<(Binary, &'a Expr)> {
    let Expr::Binary(op, a, b) = expr else {
        return None;
    };
    if !op.arithmetic() {
        return None;
    }
    let prior = |x: &Expr| match x {
        Expr::Scalar(s) => *s == id && at.is_empty(),
        Expr::Element(s, p) => *s == id && same_cell(p, at),
        _ => false,
    };
    let op = Binary::new(*op);
    if prior(a) {
        Some((op, b))
    } else if prior(b) {
        Some((op.swapped(), a))
    } else {
        None
    }
}

/// Two ordered operations on three values, independent of where the
/// inputs and the running value are stored.
#[derive(Clone, Copy)]
pub(crate) struct FoldOps {
    pub term: Binary,
    pub update: Binary,
}

impl FoldOps {
    pub fn read<'a>(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<(Self, [&'a Expr; 2])> {
        let (update, Expr::Binary(op, a, b)) = recurrence(expr, id, at)? else {
            return None;
        };
        op.arithmetic().then_some((
            Self {
                term: Binary::new(*op),
                update,
            },
            [a, b],
        ))
    }

    pub fn product(self) -> Option<bool> {
        if self.term.op != Op::Mul {
            return None;
        }
        self.update.additive()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MatrixInput {
    pub slot: usize,
    pub transposed: bool,
}

impl MatrixInput {
    pub fn read(x: &Expr, row: usize, column: usize) -> Option<Self> {
        let (input, offsets) = Self::layout(x, row, column)?;
        (offsets == [0, 0]).then_some(input)
    }

    fn layout(x: &Expr, row: usize, column: usize) -> Option<(Self, [i64; 2])> {
        let Expr::Element(slot, at) = x else {
            return None;
        };
        let [a, b] = at.as_slice() else { return None };
        let ((i, u), (j, v)) = (super::shifted(a)?, super::shifted(b)?);
        let transposed = (i, j) != (row, column);
        if transposed && (j, i) != (row, column) {
            return None;
        }
        let offsets = if transposed { [v, u] } else { [u, v] };
        Some((
            Self {
                slot: *slot,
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
pub(crate) struct Contraction<T> {
    pub left: Factor,
    pub right: Factor,
    pub ops: FoldOps,
    pub symmetric: bool,
    // Source transformations follow the physical operand, even when
    // the term is reversed to resolve a broadcast or transposed input.
    pub maps: [[Option<T>; 2]; 2],
    pub offsets: [i64; 3],
    // Translate the destination row/column and common pass coordinates
    // independently for each factor, before physical transposition.
    pub shifts: [[i64; 2]; 2],
}

impl<T> Contraction<T> {
    pub fn read<'a>(
        rhs: &'a Expr,
        id: usize,
        at: &[Expr],
        [row, column, reduce]: [usize; 3],
        [i, j]: [i64; 2],
        mut resolve: impl FnMut(&'a Expr) -> Option<(&'a Expr, Option<T>)>,
    ) -> Option<Self> {
        let mut layout = |op: Op, a: &'a Expr, b: Option<&'a Expr>| {
            let (a, sa) = resolve(a)?;
            let a = Some(a);
            let (b, sb) = if let Some(b) = b {
                let (cell, map) = resolve(b)?;
                (Some(cell), map)
            } else {
                (None, None)
            };
            let ordered = |x, y| {
                let (x, dx, k) = Factor::read(x, row, reduce, i, true)?;
                let (y, dy, l) = Factor::read(y, column, reduce, j, false)?;
                Some((x, y, [[dx, k.or(l)?], [dy, l.or(k)?]]))
            };
            let term = Binary::new(op);
            if let Some(pair) = ordered(a, b) {
                Some((term, (pair, [sa, sb])))
            } else {
                Some((term.swapped(), (ordered(b, a)?, [sb, sa])))
            }
        };
        let (update, (term, first), other) = if let Some((update, term)) = recurrence(rhs, id, at) {
            let terms = match term {
                // A single transformed input broadcasts over the missing
                // dimension. Resolve it as one operand when the scalar
                // coefficient cannot itself supply a varying factor.
                Expr::Binary(op, a, b) if op.arithmetic() => {
                    layout(*op, a, Some(b)).or_else(|| layout(Op::Mul, term, None))?
                }
                _ => layout(Op::Mul, term, None)?,
            };
            (update, terms, None)
        } else {
            // Symmetric rank-two update. Keep both operations in order.
            let Expr::Binary(op, prior, next) = rhs else {
                return None;
            };
            let (first, [x, y]) = FoldOps::read(prior, id, at)?;
            let Expr::Binary(Op::Mul, a, b) = next.as_ref() else {
                return None;
            };
            if !matches!(op, Op::Add | Op::Sub) || first.product()? != (*op == Op::Sub) {
                return None;
            }
            (
                Binary::new(*op),
                layout(Op::Mul, x, Some(y))?,
                Some(layout(Op::Mul, a, Some(b))?.1),
            )
        };
        let ((left, right, [[dx, k], [dy, l]]), inputs) = first;
        let symmetric = other.is_some();
        let second = if let Some(((u, v, other), maps)) = other {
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
            maps
        } else {
            [None, None]
        };
        Some(Self {
            left,
            right,
            ops: FoldOps { term, update },
            symmetric,
            maps: [inputs, second],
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
            let result = forward_saved(&mut value, &defs[..depth], &mut unused);
            assert_eq!(result.is_some(), fits);
            if fits {
                assert_eq!(unused, 0);
            }
        }
    }
}
