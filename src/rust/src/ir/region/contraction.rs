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
    pub(crate) integer: bool,
    pub(crate) integer_sum: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Mask {
    All,
    Nonzero(MatrixInput, Option<MatrixInput>),
    Split(MatrixInput),
}

#[derive(Clone, Copy)]
pub(crate) enum Seed {
    Constant(f64, bool),
    Old(MatrixInput, Option<f64>),
    Element(MatrixInput, MatrixInput, f64, Option<f64>),
}

pub(crate) struct Output {
    pub(crate) dst: MatrixInput,
    // None denotes the previous value of this output cell.
    pub(crate) integer_prefix: usize,
    pub(crate) items: Vec<(Option<usize>, Option<f64>, Op)>,
}

impl Output {
    fn direct(dst: MatrixInput) -> Self {
        Self {
            dst,
            integer_prefix: 0,
            items: vec![(Some(0), None, Op::Add)],
        }
    }
}

pub(crate) struct Product {
    pub(crate) rows: Axis,
    pub(crate) columns: Axis,
    pub(crate) passes: Axis,
    pub(crate) shape: Shape,
    pub(crate) terms: Vec<Term>,
    pub(crate) seed: Vec<Seed>,
    pub(crate) outputs: Vec<Output>,
    pub(crate) mask: Mask,
    pub(crate) fuse: bool,
}

impl Product {
    // A narrow term can overflow even when accumulated into a double.
    // A narrow destination must retain its representation on every pass.
    fn typed(mut self, d: &Domain, cell: bool) -> Option<Self> {
        let mut integer = 0u64;
        for (i, seed) in self.seed.iter().enumerate() {
            let narrow = match seed {
                Seed::Old(m, None) => d.narrow(*m),
                Seed::Constant(_, int) => *int,
                _ => false,
            };
            let sum = if cell {
                d.narrow(self.outputs[0].dst)
            } else {
                narrow
            };
            if cell && sum && !narrow {
                return None;
            }
            let steps = self.terms.len() / self.seed.len();
            for t in &mut self.terms[i * steps..(i + 1) * steps] {
                t.integer_sum = sum && t.integer && t.update != Op::Div;
                if cell && sum && !t.integer_sum {
                    return None;
                }
                if t.integer_sum {
                    integer |= 1 << i
                }
            }
        }
        for output in &mut self.outputs {
            let mut narrow = true;
            for (pos, &(id, scale, _)) in output.items.iter().enumerate() {
                narrow &= scale.is_none()
                    && id.map_or_else(|| d.narrow(output.dst), |n| integer & (1 << n) != 0);
                if narrow {
                    output.integer_prefix = pos + 1;
                }
            }
            if !narrow && d.narrow(output.dst) {
                return None;
            }
        }
        Some(self)
    }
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

fn rows(d: &Domain, seq: &Sequence, defs: &[Stmt]) -> Option<(Shape, Axis)> {
    if let Some(axis) = d.axis(seq) {
        return (axis.bound() <= d.rows).then_some((Shape::All, axis));
    }
    let dense = Axis::dense(d.rows);
    let (a, b) = seq.bounds()?;
    let (a, b) = (bounds(a, defs), bounds(b, defs));
    let reverse = d.size(a) == Some(d.rows) || d.size(b) == Some(1);
    if !seq.unit_step(reverse, true, |x| d.integer(bounds(x, defs))) {
        return None;
    }
    let (a, b) = if reverse { (b, a) } else { (a, b) };
    if d.size(a) == Some(1) {
        if d.size(b) == Some(d.rows) {
            return Some((Shape::All, dense));
        }
        if scalar(b, d.j) && d.cols <= d.rows {
            return Some((Shape::Upper, dense));
        }
    } else if scalar(a, d.j) && d.size(b) == Some(d.rows) && d.cols <= d.rows {
        return Some((Shape::Lower, dense));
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

fn term(
    d: &Domain,
    operation: BinaryUpdate<'_>,
    indices: [usize; 2],
    axes: [Axis; 3],
    saved: &[Stmt],
) -> Option<Term> {
    let [i, k] = indices;
    let [rows, passes, columns] = axes;
    let BinaryUpdate {
        update,
        combine,
        factors: [a, b],
    } = operation;
    for (x, y, swap) in [(a, b, false), (b, a, true)] {
        let Some(left) = d.window(x, [i, k], [rows, passes]) else {
            continue;
        };
        let inline = d.fuse && matches!(combine, Op::Add | Op::Sub) && crate::ir::multiply(y);
        let (scale, y) = scaled(d, bounds(y, saved));
        let right = d.window(y, [k, d.j], [passes, columns])?;
        return Some(Term {
            integer: d.narrow(left) && d.narrow(right) && scale.is_none() && combine != Op::Div,
            integer_sum: false,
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
    if let Expr::Element(id, at) = v
        && cell(at, i, d.j)
    {
        Some(Seed::Old(d.destination(*id)?, scale))
    } else {
        match x {
            Expr::Literal(n, crate::INTEGER) => Some(Seed::Constant(*n, true)),
            Expr::Scalar(s) if d.integer(x) && d.effects.invariant(x) => {
                Some(Seed::Constant(d.slots[*s].scalar, true))
            }
            _ => Some(Seed::Constant(d.number(x)?, false)),
        }
    }
}

// A post-expression is a left-associated chain of scalar operations.
// All reductions finish before the first write. Each store may consume
// its own previous cell, with no dependence on a different destination.
fn output(d: &Domain, i: usize, acc: &[usize], stmt: &Stmt, used: &mut u64) -> Option<Output> {
    let Stmt::Set(dst, at, x) = stmt else {
        return None;
    };
    if !cell(at, i, d.j) {
        return None;
    }
    let mut items = Vec::new();
    let mut rest = x;
    loop {
        let (arg, prior, op) = match rest {
            Expr::Binary(op @ (Op::Add | Op::Sub), a, b) => (&**b, Some(&**a), *op),
            x => (x, None, Op::Add),
        };
        let (factor, v) = scaled(d, arg);
        let index = if element(v, *dst, i, d.j) {
            None
        } else {
            let pos = acc.iter().position(|&s| scalar(v, s))?;
            *used |= 1 << pos;
            Some(pos)
        };
        items.push((index, factor, op));
        if let Some(a) = prior {
            rest = a
        } else {
            break;
        }
    }
    items.reverse();
    Some(Output {
        dst: d.destination(*dst)?,
        integer_prefix: 0,
        items,
    })
}

fn dot(d: &Domain, defs: &[Stmt], stmt: &Stmt, columns: Axis) -> Option<Product> {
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
    let steps = statements(inner);
    if *i == d.j || k == d.j || *i == k || init.len() != steps.len() || init.len() >= 64 {
        return None;
    }
    let (shape, rows) = rows(d, seq, defs)?;
    let domain = Domain {
        rows: rows.bound(),
        ..*d
    };
    let d = &domain;
    let passes = d.axis(passes)?;
    let mut seeds = Vec::new();
    let mut acc = Vec::new();
    let mut terms = Vec::new();
    for init in init {
        let Stmt::Set(s, _, first) = init else {
            return None;
        };
        if [*i, d.j].contains(s) {
            return None;
        }
        let Stmt::Set(_, at, x) = steps
            .iter()
            .find(|u| matches!(u, Stmt::Set(t,at,_) if s==t && at.is_empty()))?
        else {
            return None;
        };
        seeds.push(seed(d, *i, first)?);
        terms.push(term(
            d,
            BinaryUpdate::read(x, *s, at)?,
            [*i, k],
            [rows, passes, columns],
            &[],
        )?);
        acc.push(*s);
    }
    let mut used = 0u64;
    let mut writes = 0u64;
    let mut outputs = Vec::new();
    for result in results {
        let out = output(d, *i, &acc, result, &mut used)?;
        let bit = 1u64 << out.dst.slot;
        if writes & bit != 0 {
            return None;
        }
        writes |= bit;
        outputs.push(out);
    }
    if used != (1 << acc.len()) - 1 {
        return None;
    }
    Product {
        rows,
        columns,
        passes,
        shape,
        terms,
        seed: seeds,
        outputs,
        mask: Mask::All,
        fuse: d.fuse,
    }
    .typed(d, false)
}

fn guard(d: &Domain, test: &Expr, k: usize, axes: [Axis; 2]) -> Option<Mask> {
    let nonzero = |x: &Expr| d.window(unequal(x, 0)?, [k, d.j], axes);
    if let Expr::Binary(Op::OrElse, a, b) = test {
        Some(Mask::Nonzero(nonzero(a)?, Some(nonzero(b)?)))
    } else {
        Some(Mask::Nonzero(nonzero(test)?, None))
    }
}

fn update(d: &Domain, defs: &[Stmt], seq: &[Stmt], columns: Axis) -> Option<Product> {
    let [init @ .., Stmt::For(k, passes, inner)] = seq else {
        return None;
    };
    let passes = d.axis(passes)?;
    let (mask, body) = match statements(inner) {
        [Stmt::If(test, yes, None)] => (guard(d, test, *k, [passes, columns])?, statements(yes)),
        body => (Mask::All, body),
    };
    let [saved @ .., Stmt::For(i, seq, store)] = body else {
        return None;
    };
    let (shape, indices) = rows(d, seq, defs)?;
    let domain = Domain {
        rows: indices.bound(),
        ..*d
    };
    let d = &domain;
    if *i == d.j || *k == d.j || i == k {
        return None;
    }
    let [Stmt::Set(z, at, rhs)] = statements(store) else {
        return None;
    };
    if *z != d.dst || !cell(at, *i, d.j) {
        return None;
    }
    let seed = match init {
        [] => Seed::Old(d.destination(*z)?, None),
        [Stmt::For(r, range, body)] if r == i && rows(d, range, defs)? == (shape, indices) => {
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
    let mut rest = rhs;
    loop {
        if let Some(op) = BinaryUpdate::read(rest, *z, at) {
            terms.push(term(d, op, [*i, *k], [indices, passes, columns], saved)?);
            break;
        }
        let Expr::Binary(op, prior, x) = rest else {
            return None;
        };
        terms.push(term(
            d,
            BinaryUpdate::term(*op, x)?,
            [*i, *k],
            [indices, passes, columns],
            saved,
        )?);
        rest = prior;
    }
    terms.reverse();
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
        d.window(v, [*k, d.j], [passes, columns])?;
    }
    let first = terms[0];
    // The packed stream applies one operation to the interleaved terms.
    // Ordinary subtraction has its sign folded into the packed factor.
    if !terms.iter().all(|t| {
        first.ordinary() && t.ordinary()
            || first.integer == t.integer
                && first.combine == t.combine
                && first.update == t.update
                && first.swap == t.swap
                && first.inline_scale.map(f64::to_bits) == t.inline_scale.map(f64::to_bits)
    }) {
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
    Product {
        rows: indices,
        columns,
        passes,
        shape,
        terms,
        seed: vec![seed],
        outputs: vec![Output::direct(d.destination(*z)?)],
        mask,
        fuse: d.fuse,
    }
    .typed(d, true)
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
        d.axis(seq)
    };
    let (k, _) = *axes.iter().find(|(axis, _)| axis != i && axis != j)?;
    let (mut rows, mut columns, mut passes) = (extent(*i)?, extent(*j)?, extent(k)?);
    if rows.len < 16
        || columns.len < 8
        || passes.len < 12
        || rows.bound() > d.rows
        || columns.bound() > d.cols
    {
        return None;
    }
    let view = Domain {
        j: *j,
        cols: columns.bound(),
        rows: rows.bound(),
        ..*d
    };
    let op = BinaryUpdate::read(rhs, *dst, at)?;
    let step = term(&view, op, [*i, k], [rows, passes, columns], &[])?;
    if !d.selected
        && [rows, columns, passes]
            .iter()
            .all(|a| a.step == 1 && a.first == 0)
        && step.x.offset == 0
        && step.y.offset == 0
        && step.ordinary()
        && step.scale.is_none()
    {
        return None;
    }
    let dst = view.destination(*dst)?;
    for (id, axis) in [(*i, &mut rows), (*j, &mut columns), (k, &mut passes)] {
        if id == d.j {
            axis.len -= 1;
        }
    }
    let p = Product {
        rows,
        columns,
        passes,
        shape: Shape::All,
        terms: vec![step],
        seed: vec![Seed::Old(dst, None)],
        outputs: vec![Output::direct(dst)],
        mask: Mask::All,
        fuse: d.fuse,
    };
    Some(Plan {
        outer: d.j,
        induction_step: None,
        columns: columns.len,
        schedule: Schedule::Product(Box::new(p.typed(&view, true)?)),
        completed: Some(extent(d.j)?.len - 1),
        reverse_columns: None,
    })
}

pub(super) fn plan(d: &Domain, body: &[Stmt], columns: Axis) -> Option<Schedule> {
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
        [s] => dot(d, defs, s, columns).or_else(|| update(d, defs, steps, columns))?,
        _ => update(d, defs, steps, columns).or_else(|| split(d, body, columns))?,
    };
    if p.passes.len < 12 {
        return None;
    }
    let regular = p.terms.len() == 1
        && p.outputs.len() == 1
        && p.terms[0].ordinary()
        && matches!(p.outputs[0].items.as_slice(), [(Some(0), None, _)]);

    // The existing packed planner sees the original loop, including
    // invariant branches. Only defer unchanged perfect product nests.
    if !d.selected
        && [p.rows, p.columns, p.passes]
            .iter()
            .all(|a| a.first == 0 && a.step == 1)
        && regular
        && p.terms[0].x.offset == 0
        && p.terms[0].y.offset == 0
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
fn split(d: &Domain, body: &[Stmt], columns: Axis) -> Option<Product> {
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
        || rows(d, seq, &[])? != (Shape::All, Axis::dense(d.rows))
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
        if t != u
            || !at.is_empty()
            || i != r
            || rows(d, range, &[])? != (Shape::All, Axis::dense(d.rows))
        {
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
            [*i, *k],
            [Axis::dense(d.rows), Axis::dense(d.cols), columns],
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
        || l.x.offset != r.x.offset
        || l.y.slot != r.y.slot
    {
        return None;
    }
    if columns.first != 0 || columns.step != 1 {
        return None;
    }
    Product {
        rows: Axis::dense(d.rows),
        columns,
        passes: Axis::dense(d.cols),
        shape: Shape::All,
        terms: vec![l],
        seed: vec![Seed::Element(x, y, alpha, beta)],
        outputs: vec![Output::direct(d.destination(*z)?)],
        mask: Mask::Split(r.y),
        fuse: d.fuse,
    }
    .typed(d, true)
}

impl Term {
    pub(crate) fn ordinary(self) -> bool {
        !self.integer && self.combine == Op::Mul && matches!(self.update, Op::Add | Op::Sub)
    }
}
