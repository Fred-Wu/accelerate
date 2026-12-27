//! Strip-mine the common iteration space of a set of ordered recurrences.
//! Preserve separate reduction seeds until the final expression. Consecutive
//! updates to the same cell instead share one chain in source order.

use super::*;
use crate::ir::reduction::{BinaryUpdate, Chains};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Shape {
    All,
    Upper,
    Lower,
}

#[derive(Clone, Copy)]
pub(crate) struct Term {
    pub(crate) x: MatrixInput,
    pub(crate) y: MatrixInput,
    pub(crate) scale: Option<f64>,
    pub(crate) inline_scale: Option<f64>,
    pub(crate) combine: Op,
    pub(crate) update: Op,
    pub(crate) swap: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Mask {
    All,
    Nonzero(MatrixInput, Option<MatrixInput>),
    Split(MatrixInput),
}

#[derive(Clone, Copy)]
pub(crate) enum Seed {
    Constant(f64),
    Old(Option<f64>),
    Element(MatrixInput, MatrixInput, f64, Option<f64>),
}

#[derive(Clone, Copy)]
pub(crate) struct Output {
    // Index two denotes the original output cell.
    pub(crate) items: [(usize, Option<f64>); 3],
    pub(crate) len: usize,
}

impl Output {
    const DIRECT: Self = Self {
        items: [(0, None); 3],
        len: 1,
    };
}
#[derive(Clone, Copy)]
pub(crate) struct Product {
    pub(crate) dst: MatrixInput,
    pub(crate) rows: usize,
    pub(crate) depth: usize,
    // A descending outer axis peels its first physical row or column.
    // The reduction axis always visits its source order.
    pub(crate) first_row: usize,
    pub(crate) reverse_passes: Option<usize>,
    pub(crate) shape: Shape,
    pub(crate) terms: [Term; 2],
    pub(crate) count: usize,
    pub(crate) separate: bool,
    pub(crate) seed: [Seed; 2],
    pub(crate) output: Output,
    pub(crate) mask: Mask,
    pub(crate) fuse: bool,
}

fn bounds<'a>(x: &'a Expr, defs: &'a [Stmt]) -> &'a Expr {
    if let Expr::Scalar(s) = x {
        for stmt in defs.iter().rev() {
            if let Stmt::Set(t, _, v) = stmt
                && t == s
            {
                return v;
            }
        }
    }
    x
}

fn rows(d: &Domain, seq: &Sequence, defs: &[Stmt]) -> Option<Shape> {
    let (a, b) = seq.bounds()?;
    let (a, b) = (bounds(a, defs), bounds(b, defs));
    let reverse = d.size(a) == Some(d.rows) || d.size(b) == Some(1);
    if !seq.unit_step(reverse, true, |x| d.integer(bounds(x, defs))) {
        return None;
    }
    let (a, b) = if reverse { (b, a) } else { (a, b) };
    if d.size(a) == Some(1) {
        if d.size(b) == Some(d.rows) {
            return Some(Shape::All);
        }
        if scalar(b, d.j) && d.cols <= d.rows {
            return Some(Shape::Upper);
        }
    } else if scalar(a, d.j) && d.size(b) == Some(d.rows) && d.cols <= d.rows {
        return Some(Shape::Lower);
    }
    None
}

fn scaled<'a>(d: &Domain, x: &'a Expr) -> (Option<f64>, &'a Expr) {
    if let Expr::Binary(Op::Mul, a, b) = x {
        if let Some(n) = d.number(a) {
            return (Some(n), b);
        }
        if let Some(n) = d.number(b) {
            return (Some(n), a);
        }
    }
    (None, x)
}

fn term(d: &Domain, operation: BinaryUpdate<'_>, axes: [usize; 3], saved: &[Stmt]) -> Option<Term> {
    let [i, k, depth] = axes;
    let BinaryUpdate {
        update,
        combine,
        factors: [a, b],
    } = operation;
    for (x, y, swap) in [(a, b, false), (b, a, true)] {
        let Some(left) = d.input(x, [i, k], [d.rows, depth]) else {
            continue;
        };
        let inline = d.fuse && matches!(combine, Op::Add | Op::Sub) && crate::ir::multiply(y);
        let (scale, y) = scaled(d, bounds(y, saved));
        let right = d.input(y, [k, d.j], [depth, d.cols])?;
        if d.narrow(left) && d.narrow(right) && scale.is_none() && combine != Op::Div {
            return None;
        }
        return Some(Term {
            x: left,
            y: right,
            scale: scale.filter(|_| !inline),
            inline_scale: scale.filter(|_| inline),
            combine,
            update,
            swap,
        });
    }
    None
}

fn seed(d: &Domain, i: usize, x: &Expr) -> Option<Seed> {
    let (scale, v) = scaled(d, x);
    if element(v, d.dst, i, d.j) {
        Some(Seed::Old(scale))
    } else {
        Some(Seed::Constant(d.number(x)?))
    }
}

fn output(d: &Domain, i: usize, acc: &[usize], x: &Expr) -> Option<Output> {
    let mut out = Output::DIRECT;
    let mut rest = x;
    let mut used = 0;
    for pos in (0..3).rev() {
        let (arg, prior) = match rest {
            Expr::Binary(Op::Add, a, b) => (&**b, Some(&**a)),
            x => (x, None),
        };
        let (factor, v) = scaled(d, arg);
        let index = if element(v, d.dst, i, d.j) {
            2
        } else {
            acc.iter().position(|&s| scalar(v, s))?
        };
        used |= 1 << index;
        out.items[pos] = (index, factor);
        if let Some(a) = prior {
            rest = a
        } else {
            out.items.rotate_left(pos);
            out.len = 3 - pos;
            return (used & ((1 << acc.len()) - 1) == (1 << acc.len()) - 1).then_some(out);
        }
    }
    None
}

fn dot(d: &Domain, defs: &[Stmt], stmt: &Stmt) -> Option<Product> {
    let Stmt::For(i, seq, inner) = stmt else {
        return None;
    };
    let Chains {
        seeds: init,
        counter: k,
        sequence: passes,
        inner,
        results,
    } = Chains::read(statements(inner))?;
    let [Stmt::Set(z, at, post)] = results else {
        return None;
    };
    let steps = statements(inner);
    if *z != d.dst
        || !cell(at, *i, d.j)
        || *i == d.j
        || k == d.j
        || *i == k
        || steps.len() > 2
        || init.len() != steps.len()
    {
        return None;
    }
    let shape = rows(d, seq, defs)?;
    let (depth, reverse) = d.extent(passes)?;
    let mut seeds = [Seed::Constant(0.); 2];
    let mut acc = Vec::new();
    let mut terms = Vec::new();
    for (p, (init, step)) in init.iter().zip(steps).enumerate() {
        let (Stmt::Set(s, _, first), Stmt::Set(t, at, x)) = (init, step) else {
            return None;
        };
        if s != t || !at.is_empty() || [*i, d.j].contains(s) {
            return None;
        }
        seeds[p] = seed(d, *i, first)?;
        terms.push(term(
            d,
            BinaryUpdate::read(x, *s, at)?,
            [*i, k, depth],
            &[],
        )?);
        acc.push(*s);
    }
    let count = terms.len();
    Some(Product {
        dst: d.matrix(d.dst, d.rows, d.cols, false)?,
        rows: d.rows,
        depth,
        first_row: 0,
        reverse_passes: reverse.then_some(depth),
        shape,
        terms: [terms[0], terms[count - 1]],
        count,
        separate: count == 2,
        seed: seeds,
        output: output(d, *i, &acc, post)?,
        mask: Mask::All,
        fuse: d.fuse,
    })
}

fn guard(d: &Domain, test: &Expr, k: usize, depth: usize) -> Option<Mask> {
    let nonzero = |x: &Expr| d.input(unequal(x, 0)?, [k, d.j], [depth, d.cols]);
    if let Expr::Binary(Op::OrElse, a, b) = test {
        Some(Mask::Nonzero(nonzero(a)?, Some(nonzero(b)?)))
    } else {
        Some(Mask::Nonzero(nonzero(test)?, None))
    }
}

fn update(d: &Domain, defs: &[Stmt], seq: &[Stmt]) -> Option<Product> {
    let [init @ .., Stmt::For(k, passes, inner)] = seq else {
        return None;
    };
    let (depth, reverse) = d.extent(passes)?;
    let (mask, body) = match statements(inner) {
        [Stmt::If(test, yes, None)] => (guard(d, test, *k, depth)?, statements(yes)),
        body => (Mask::All, body),
    };
    let [saved @ .., Stmt::For(i, seq, store)] = body else {
        return None;
    };
    let shape = rows(d, seq, defs)?;
    if *i == d.j || *k == d.j || i == k || saved.len() > 2 {
        return None;
    }
    let [Stmt::Set(z, at, rhs)] = statements(store) else {
        return None;
    };
    if *z != d.dst || !cell(at, *i, d.j) {
        return None;
    }
    let seed = match init {
        [] => Seed::Old(None),
        [Stmt::For(r, range, body)] if r == i && rows(d, range, defs)? == shape => {
            let [Stmt::Set(s, idx, expr)] = statements(body) else {
                return None;
            };
            if s != z || !cell(idx, *i, d.j) {
                return None;
            }
            seed(d, *i, expr)?
        }
        _ => return None,
    };
    let mut terms = Vec::new();
    let (first, second) = if let Some(op) = BinaryUpdate::read(rhs, *z, at) {
        (op, None)
    } else {
        let Expr::Binary(op, prior, x) = rhs else {
            return None;
        };
        (
            BinaryUpdate::read(prior, *z, at)?,
            Some(BinaryUpdate::term(*op, x)?),
        )
    };
    for op in std::iter::once(first).chain(second) {
        terms.push(term(d, op, [*i, *k, depth], saved)?);
    }
    for (pos, s) in saved.iter().enumerate() {
        let Stmt::Set(t, at, x) = s else { return None };
        if !at.is_empty()
            || [*i, d.j, *k].contains(t)
            || rhs.bindings() & (1 << t) == 0
            || saved[..pos]
                .iter()
                .any(|s| matches!(s,Stmt::Set(u,..) if t==u))
        {
            return None;
        }
        let (_, v) = scaled(d, x);
        d.input(v, [*k, d.j], [depth, d.cols])?;
    }
    let count = terms.len();
    if count == 2
        && !(terms[0].ordinary() && terms[1].ordinary()
            || terms[0].combine == terms[1].combine
                && terms[0].update == terms[1].update
                && terms[0].swap == terms[1].swap
                && terms[0].inline_scale.map(f64::to_bits)
                    == terms[1].inline_scale.map(f64::to_bits))
    {
        return None;
    }
    // A lazy test's right input must be read unconditionally on every
    // active pass so that the suffix reproduces its first-read flag.
    if let Mask::Nonzero(_, Some(b)) = mask
        && !terms
            .iter()
            .any(|t| t.x.slot == b.slot || t.y.slot == b.slot)
    {
        return None;
    }
    Some(Product {
        dst: d.matrix(d.dst, d.rows, d.cols, false)?,
        rows: d.rows,
        depth,
        first_row: 0,
        reverse_passes: reverse.then_some(depth),
        shape,
        terms: [terms[0], terms[count - 1]],
        count,
        separate: false,
        seed: [seed; 2],
        output: Output::DIRECT,
        mask,
        fuse: d.fuse,
    })
}

// Canonicalise all six permutations of a rectangular cell recurrence.
// Only the reduction axis carries a dependence. Retain its direction,
// both operand orders and the outermost sequence for the exit state.
pub(super) fn rectangle(d: &Domain, outer: &Sequence, body: &[Stmt]) -> Option<Plan> {
    let [Stmt::For(mid, middle, inner)] = body else {
        return None;
    };
    let [Stmt::For(last, end, store)] = statements(inner) else {
        return None;
    };
    let [Stmt::Set(dst, at, rhs)] = statements(store) else {
        return None;
    };
    let [Expr::Scalar(i), Expr::Scalar(j)] = at.as_slice() else {
        return None;
    };
    if *dst != d.dst || i == j || d.j == *mid || d.j == *last || mid == last {
        return None;
    }
    let axes = [(d.j, outer), (*mid, middle), (*last, end)];
    let extent = |id| {
        let (_, seq) = axes.iter().find(|(axis, _)| *axis == id)?;
        d.extent(seq)
    };
    let (k, _) = *axes.iter().find(|(axis, _)| axis != i && axis != j)?;
    let ((rows, ri), (cols, rj), (depth, rk)) = (extent(*i)?, extent(*j)?, extent(k)?);
    if rows < 16 || cols < 8 || !(12..=8192).contains(&depth) || rows > d.rows || cols > d.cols {
        return None;
    }
    let view = Domain {
        j: *j,
        cols,
        rows,
        ..*d
    };
    let op = BinaryUpdate::read(rhs, *dst, at)?;
    let step = term(&view, op, [*i, k, depth], &[])?;
    if !(d.selected || ri || rj || rk) && step.ordinary() && step.scale.is_none() {
        return None;
    }
    let p = Product {
        dst: d.matrix(*dst, rows, cols, false)?,
        rows: rows - usize::from(*i == d.j && !ri),
        first_row: usize::from(*i == d.j && ri),
        reverse_passes: rk.then_some(depth),
        depth: depth - usize::from(k == d.j),
        shape: Shape::All,
        terms: [step; 2],
        count: 1,
        separate: false,
        seed: [Seed::Old(None); 2],
        output: Output::DIRECT,
        mask: Mask::All,
        fuse: d.fuse,
    };
    Some(Plan {
        outer: d.j,
        columns: cols - usize::from(*j == d.j),
        schedule: Schedule::Product(Box::new(p)),
        completed: Some(extent(d.j)?.0 - 1),
        reverse_columns: (rj && *j == d.j).then_some(cols),
    })
}

pub(super) fn plan(d: &Domain, body: &[Stmt]) -> Option<Schedule> {
    let n = body
        .iter()
        .take_while(|s| {
            let Stmt::Set(_, at, x) = s else { return false };
            at.is_empty() && (scalar(x, d.j) || d.size(x).is_some())
        })
        .count();
    let (defs, steps) = body.split_at(n);
    let changes = Effects::inspect(steps);
    if defs
        .iter()
        .any(|s| matches!(s,Stmt::Set(t,..) if changes.writes(*t)))
    {
        return None;
    }
    let p = match steps {
        [s] => dot(d, defs, s).or_else(|| update(d, defs, steps))?,
        _ => update(d, defs, steps).or_else(|| split(d, body))?,
    };
    if p.depth < 12 || p.depth > 8192 {
        return None;
    }
    let regular = p.count == 1
        && p.terms[0].combine == Op::Mul
        && matches!(p.terms[0].update, Op::Add | Op::Sub);
    // The existing packed planner sees the original loop, including
    // invariant branches. Only defer unchanged perfect product nests.
    if !d.selected
        && p.reverse_passes.is_none()
        && regular
        && defs.is_empty()
        && matches!(p.mask, Mask::All)
        && p.terms[0].scale.is_none()
        && steps.len() == 1
    {
        return None;
    }
    Some(Schedule::Product(Box::new(p)))
}

// Two adjacent ranges separated by a diagonal. Each side may select
// a different orientation of the same coefficient matrix.
fn split(d: &Domain, body: &[Stmt]) -> Option<Product> {
    let [
        Stmt::Set(t, at, diag),
        Stmt::For(i, seq, init),
        Stmt::For(k, Sequence::Count(end), first),
        Stmt::If(Expr::Binary(Op::Lt, j, n), tail, None),
    ] = body
    else {
        return None;
    };
    let [Stmt::For(q, Sequence::Range(start, last), second)] = statements(tail) else {
        return None;
    };
    if !at.is_empty()
        || k != q
        || !scalar(j, d.j)
        || d.size(n) != Some(d.cols)
        || d.size(last) != Some(d.cols)
        || shifted(start) != Some((d.j, 1))
        || shifted(end) != Some((d.j, -1))
        || rows(d, seq, &[])? != Shape::All
        || *i == d.j
        || *k == d.j
        || i == k
        || [*i, *k, d.j].contains(t)
    {
        return None;
    }
    let (Some(alpha), Expr::Element(a, idx)) = scaled(d, diag) else {
        return None;
    };
    if !cell(idx, d.j, d.j) || *a == d.dst {
        return None;
    }
    let y = d.matrix(*a, d.cols, d.cols, false)?;
    let [Stmt::Set(z, at, expr)] = statements(init) else {
        return None;
    };
    if *z != d.dst || !cell(at, *i, d.j) {
        return None;
    }
    let (beta, product) = match expr {
        Expr::Binary(Op::Add, x, y) => {
            let (b, v) = scaled(d, x);
            if !element(v, *z, *i, d.j) {
                return None;
            }
            (Some(b.unwrap_or(1.)), &**y)
        }
        x => (None, x),
    };
    let Expr::Binary(Op::Mul, temp, base) = product else {
        return None;
    };
    if !scalar(temp, *t) {
        return None;
    }
    let x = d.input(base, [*i, d.j], [d.rows, d.cols])?;
    let part = |block: &Stmt| {
        let [s @ Stmt::Set(u, at, _), Stmt::For(r, range, body)] = statements(block) else {
            return None;
        };
        if t != u || !at.is_empty() || i != r || rows(d, range, &[])? != Shape::All {
            return None;
        }
        let [Stmt::Set(dst, idx, Expr::Binary(op, old, v))] = statements(body) else {
            return None;
        };
        if z != dst
            || !cell(idx, *i, d.j)
            || !element(old, *z, *i, d.j)
            || v.bindings() & (1 << t) == 0
        {
            return None;
        }
        term(
            d,
            BinaryUpdate::term(*op, v)?,
            [*i, *k, d.cols],
            std::slice::from_ref(s),
        )
    };
    let (l, r) = (part(first)?, part(second)?);
    if l.update != r.update
        || l.combine != r.combine
        || l.swap != r.swap
        || l.scale.map(f64::to_bits) != r.scale.map(f64::to_bits)
        || l.x.slot != r.x.slot
        || l.x.transposed != r.x.transposed
        || l.y.slot != r.y.slot
    {
        return None;
    }
    Some(Product {
        dst: d.matrix(*z, d.rows, d.cols, false)?,
        rows: d.rows,
        depth: d.cols,
        first_row: 0,
        reverse_passes: None,
        shape: Shape::All,
        terms: [l, r],
        count: 1,
        separate: false,
        seed: [Seed::Element(x, y, alpha, beta); 2],
        output: Output::DIRECT,
        mask: Mask::Split(r.y),
        fuse: d.fuse,
    })
}

impl Term {
    pub(crate) fn ordinary(self) -> bool {
        self.combine == Op::Mul && matches!(self.update, Op::Add | Op::Sub)
    }
}
