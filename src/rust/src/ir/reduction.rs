//! Separate the value carried on a reduction edge from its uses after
//! the loop. An output can consume the value more than once, use it in
//! further assignments, or store it without any intervening arithmetic.
use super::{Expr, Op, Sequence, Stmt, same_cell, single};

pub(crate) struct Reduction<'a> {
    pub acc: usize,
    pub seed: &'a Expr,
    pub counter: usize,
    pub sequence: &'a Sequence,
    pub update: &'a Expr,
    pub results: &'a [Stmt],
}

impl<'a> Reduction<'a> {
    pub fn read(body: &'a [Stmt]) -> Option<Self> {
        let [
            Stmt::Set(acc, at, seed),
            Stmt::For(counter, sequence, update),
            results @ ..,
        ] = body
        else {
            return None;
        };
        if !at.is_empty() || acc == counter || results.is_empty() {
            return None;
        }
        let Stmt::Set(id, target, update) = single(update) else {
            return None;
        };
        (*id == *acc && target.is_empty()).then_some(Self {
            acc: *acc,
            seed,
            counter: *counter,
            sequence,
            update,
            results,
        })
    }

    // A direct result can optionally fill the reflected cell of a
    // triangle. Every other use belongs to the consumer traversal.
    pub fn store(&self) -> Option<(usize, &'a [Expr], bool)> {
        let [Stmt::Set(dst, at, Expr::Scalar(s)), rest @ ..] = self.results else {
            return None;
        };
        if *s != self.acc || at.is_empty() {
            return None;
        }
        if rest.is_empty() {
            return Some((*dst, at, false));
        }
        let ([Expr::Scalar(i), Expr::Scalar(j)], [Stmt::Set(other, pos, value)]) =
            (at.as_slice(), rest)
        else {
            return None;
        };
        (*other == *dst
            && super::cell(pos, *j, *i)
            && (matches!(value, Expr::Scalar(r) if *r==self.acc)
                || matches!(value, Expr::Element(t,p) if *t==*dst && super::cell(p,*i,*j))))
        .then_some((*dst, at, true))
    }
}

// Propagate private loads through a reduction, retaining each definition
// for replay at the final reduction index. The ordinary dependence checks
// then see both the actual input expressions and every observable store.
pub(super) fn forward_inputs(body: &[Stmt], types: &[i32]) -> Option<(Vec<Stmt>, usize)> {
    let [
        seed @ Stmt::Set(acc, _, _),
        Stmt::For(k, seq, inner),
        rest @ ..,
    ] = body
    else {
        return None;
    };
    let stmts = super::statements(inner);
    if stmts.len() < 2 {
        return None;
    }
    let start = stmts
        .iter()
        .position(|stmt| matches!(stmt,Stmt::Set(id,..) if id==acc))?;
    let (defs, updates) = stmts.split_at(start);
    let [Stmt::Set(id, at, update), rest_updates @ ..] = updates else {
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
            || super::Reads::bindings(term) & (1 << acc) != 0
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
    let mut kinds = Vec::new();
    if !defs.is_empty() {
        kinds.extend_from_slice(types);
        kinds[*k] = seq.index_kind(types)?;
    }
    for def in defs {
        let Stmt::Set(tmp, pos, input) = def else {
            return None;
        };
        if !pos.is_empty()
            || tmp == k
            || tmp == acc
            || unused & (1 << tmp) != 0
            || super::Reads::bindings(input) & (1 << acc) != 0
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
    let mut rewritten = vec![
        seed.clone(),
        Stmt::For(*k, seq.clone(), Box::new(Stmt::Set(*id, vec![], value))),
    ];
    rewritten.extend_from_slice(defs);
    rewritten.extend_from_slice(rest);
    Some((rewritten, defs.len()))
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

pub(crate) fn accumulator_term(rhs: &Expr, id: usize) -> Option<(&Op, &Expr)> {
    let (op, term) = recurrence(rhs, id, &[])?;
    (*op != Op::Div).then_some((op, term))
}

/// A product independent of the layout and of the storage of its sum.
pub(crate) struct Product<'a> {
    pub subtract: bool,
    pub factors: [&'a Expr; 2],
}

impl<'a> Product<'a> {
    pub fn read(expr: &'a Expr, id: usize, at: &[Expr]) -> Option<Self> {
        let (op, Expr::Binary(Op::Mul, a, b)) = recurrence(expr, id, at)? else {
            return None;
        };
        matches!(op, Op::Add | Op::Sub).then_some(Self {
            subtract: *op == Op::Sub,
            factors: [a, b],
        })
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

/// The logical axes describe the computation. Loop order and the
/// physical layout of each input are independent scheduling choices.
pub(crate) struct Contraction {
    pub left: MatrixInput,
    pub right: MatrixInput,
    pub subtract: bool,
    pub symmetric: bool,
    pub offsets: [i64; 3],
}

impl Contraction {
    pub fn read(
        rhs: &Expr,
        id: usize,
        at: &[Expr],
        [row, column, reduce]: [usize; 3],
        saved: Option<(usize, &Expr)>,
    ) -> Option<Self> {
        let mut used = false;
        let mut layout = |[a, b]: [&Expr; 2]| {
            let [a, b] = [a, b].map(|x| match (x, saved) {
                (Expr::Scalar(id), Some((s, value))) if *id == s => {
                    used = true;
                    value
                }
                _ => x,
            });
            let ordered = |x, y| {
                let (x, [i, k]) = MatrixInput::layout(x, row, reduce)?;
                let (y, [l, j]) = MatrixInput::layout(y, reduce, column)?;
                (k == l).then_some((x, y, [i, j, k]))
            };
            ordered(a, b).or_else(|| ordered(b, a))
        };
        let (product, other) = if let Some(first) = Product::read(rhs, id, at) {
            (first, None)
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
            (first, Some([a.as_ref(), b.as_ref()]))
        };
        let (left, right, offsets) = layout(product.factors)?;
        if let Some(second) = other {
            let (u, v, other) = layout(second)?;
            if offsets != other
                || u.slot != right.slot
                || v.slot != left.slot
                || u.transposed == right.transposed
                || v.transposed == left.transposed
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
            subtract: product.subtract,
            symmetric: other.is_some(),
            offsets,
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
