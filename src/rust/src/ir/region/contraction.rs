//! Strip-mine the common iteration space of a set of ordered recurrences.
//! Preserve separate reduction seeds until the final expression. Consecutive
//! updates to the same cell instead share one chain in source order.

use super::*;
use crate::ir::reduction::{BinaryUpdate, Chains};
use crate::ir::same_cell;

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
    pub(crate) left_scale: Option<f64>,
    pub(crate) inline_scale: Option<(f64, bool)>,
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
            // A read of an output through a different window could
            // depend on an earlier column or another worker's store.
            if let Seed::Old(input, _) = seed
                && self
                    .outputs
                    .iter()
                    .any(|o| o.dst.slot == input.slot && o.dst.offset != input.offset)
            {
                return None;
            }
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
        return Some((Shape::All, axis));
    }
    let dense = Axis::dense(d.rows);
    let (a, b) = seq.bounds()?;
    let (a, b) = (bounds(a, defs), bounds(b, defs));
    let reverse = d.size(a) == Some(d.rows) || d.size(b) == Some(1);
    if !d.unit_step(seq, reverse) {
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
        let (mut left_scale, x) = scaled(d, x);
        let Some(left) = d.window(x, [i, k], [rows, passes]) else {
            continue;
        };
        let inline_y = crate::ir::multiply(y);
        let (mut scale, y) = scaled(d, bounds(y, saved));
        let right = d.window(y, [k, d.j], [passes, columns])?;
        let integer = d.narrow(left)
            && d.narrow(right)
            && left_scale.is_none()
            && scale.is_none()
            && combine != Op::Div;
        // Match the emitter's preference for the second explicit
        // product. A scale saved in a local has already rounded.
        let inline_scale = if d.fuse && matches!(combine, Op::Add | Op::Sub) {
            if inline_y && (!swap || left_scale.is_none()) {
                scale.take().map(|a| (a, false))
            } else {
                left_scale.take().map(|a| (a, true))
            }
        } else {
            None
        };
        return Some(Term {
            integer,
            integer_sum: false,
            x: left,
            y: right,
            scale,
            left_scale,
            inline_scale,
            combine,
            update,
            swap,
        });
    }
    None
}

fn seed(d: &Domain, i: usize, x: &Expr, axes: [Axis; 2]) -> Option<Seed> {
    let (scale, v) = scaled(d, x);
    if let Expr::Element(id, at) = v {
        Some(Seed::Old(d.destination(*id, at, i, axes)?, scale))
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
fn output(
    d: &Domain,
    i: usize,
    acc: &[usize],
    stmt: &Stmt,
    used: &mut u64,
    axes: [Axis; 2],
) -> Option<Output> {
    let Stmt::Set(dst, at, x) = stmt else {
        return None;
    };
    let mut items = Vec::new();
    let mut rest = x;
    loop {
        let (arg, prior, op) = match rest {
            Expr::Binary(op @ (Op::Add | Op::Sub), a, b) => (&**b, Some(&**a), *op),
            x => (x, None, Op::Add),
        };
        let (factor, v) = scaled(d, arg);
        let index = if matches!(v, Expr::Element(id, idx) if id == dst && same_cell(idx,at)) {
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
        dst: d.destination(*dst, at, i, axes)?,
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
        seeds.push(seed(d, *i, first, [rows, columns])?);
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
        let out = output(d, *i, &acc, result, &mut used, [rows, columns])?;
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
    if *z != d.dst {
        return None;
    }
    let dst = d.destination(*z, at, *i, [indices, columns])?;
    let seed = match init {
        [] => Seed::Old(dst, None),
        [Stmt::For(r, range, body)] if r == i && rows(d, range, defs)? == (shape, indices) => {
            let [Stmt::Set(s, idx, expr)] = statements(body) else {
                return None;
            };
            if s != z || !same_cell(idx, at) {
                return None;
            }
            seed(d, *i, expr, [indices, columns])?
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
    if !terms
        .iter()
        .all(|t| (first.ordinary() && t.ordinary()) || first.same_operation(*t))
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
    Product {
        rows: indices,
        columns,
        passes,
        shape,
        terms,
        seed: vec![seed],
        outputs: vec![Output::direct(dst)],
        mask,
        fuse: d.fuse,
    }
    .typed(d, true)
}

// Canonicalise all six permutations of a direct cell recurrence.
// Only the reduction axis carries a dependence. Retain its direction,
// both operand orders and the outermost sequence for the exit state.
pub(super) fn direct(d: &Domain, outer: &Sequence, body: &[Stmt]) -> Option<Plan> {
    let [Stmt::For(mid, middle, inner)] = body else {
        return None;
    };
    let [Stmt::For(last, end, store)] = statements(inner) else {
        return None;
    };
    let [Stmt::Set(dst, at, rhs)] = statements(store) else {
        return None;
    };
    let [row, col] = at.as_slice() else {
        return None;
    };
    let (i, j) = (&shifted(row)?.0, &shifted(col)?.0);
    if *dst != d.dst || i == j || d.j == *mid || d.j == *last || mid == last {
        return None;
    }
    let axes = [(d.j, outer), (*mid, middle), (*last, end)];
    let position = |id| axes.iter().position(|(axis, _)| axis == id);
    let (k, reduction) = *axes.iter().find(|(axis, _)| axis != i && axis != j)?;
    let mut passes = d.axis(reduction)?;
    // Schedule the moving edge as logical rows. Its enclosing counter
    // must already be bound when R evaluates the edge. For a moving
    // column the two input views and the destination exchange axes.
    let transposed = d.axis(axes[position(j)?].1).is_none();
    let (i, j, height) = if transposed {
        (j, i, d.cols)
    } else {
        (i, j, d.rows)
    };
    let mut columns = d.axis(axes[position(j)?].1)?;
    let view = Domain {
        j: *j,
        cols: columns.bound(),
        rows: height,
        transposed,
        ..*d
    };
    let (shape, mut rows) = rows(&view, axes[position(i)?].1, &[])?;
    if rows.len < 16
        || columns.len < 8
        || passes.len < 12
        || (shape != Shape::All && position(j)? > position(i)?)
    {
        return None;
    }
    let op = BinaryUpdate::read(rhs, *dst, at)?;
    let step = term(&view, op, [*i, k], [rows, passes, columns], &[])?;
    if d.planned_product
        && !d.selected
        && [rows, columns, passes]
            .iter()
            .all(|a| a.step == 1 && a.first == 0)
        && step.x.offset == 0
        && step.y.offset == 0
        && step.ordinary()
        && step.scale.is_none()
        && step.left_scale.is_none()
    {
        return None;
    }
    let dst = view.destination(*dst, at, *i, [rows, columns])?;
    let completed = d.axis(outer)?.len - 1;
    for (id, axis) in [(*i, &mut rows), (*j, &mut columns), (k, &mut passes)] {
        if id == d.j {
            axis.len -= 1;
        }
    }
    let p = Product {
        rows,
        columns,
        passes,
        shape,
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
        completed: Some(completed),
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

    // Resolved values alone cannot prove a handoff. An argument can
    // supply a unit stride or constant seed unknown at compile time.
    if d.planned_product
        && !d.selected
        && [p.rows, p.columns, p.passes]
            .iter()
            .all(|a| a.first == 0 && a.step == 1)
        && regular
        && p.terms[0].x.offset == 0
        && p.terms[0].y.offset == 0
        && defs.is_empty()
        && matches!(p.mask, Mask::All)
        && p.terms[0].scale.is_none()
        && p.terms[0].left_scale.is_none()
        && steps.len() == 1
    {
        return None;
    }
    Some(Schedule::Product(Box::new(p)))
}

// Two adjacent ranges separated by a diagonal. Each side may select
// a different orientation of the same coefficient matrix.
fn split(d: &Domain, body: &[Stmt], columns: Axis) -> Option<Product> {
    let [Stmt::Set(t, at, diag), Stmt::For(i, seq, init), left, right] = body else {
        return None;
    };
    let domain = Domain { rows: d.cols, ..*d };
    let (k, true, first) = sweep::edge(&domain, d.j, &[], left)? else {
        return None;
    };
    let (q, false, second) = sweep::edge(&domain, d.j, &[], right)? else {
        return None;
    };
    if !at.is_empty()
        || k != q
        || rows(d, seq, &[])? != (Shape::All, Axis::dense(d.rows))
        || *i == d.j
        || *i == k
        || [*i, k, d.j].contains(t)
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
    if *z != d.dst {
        return None;
    }
    let dst = d.destination(*z, at, *i, [Axis::dense(d.rows), columns])?;
    let (beta, product) = match expr {
        Expr::Binary(Op::Add, x, y) => {
            let (b, v) = scaled(d, x);
            if !matches!(v, Expr::Element(id, idx) if id==z && same_cell(idx,at)) {
                return None;
            }
            (Some(b.unwrap_or(1.)), &**y)
        }
        x => (None, x),
    };
    let Expr::Binary(Op::Mul, temp, base) = product else {
        return None;
    };
    let base = other_factor(temp, base, |v| scalar(v, *t))?;
    let x = d.input(base, [*i, d.j], [d.rows, d.cols])?;
    let target = at;
    let part = |block: &[Stmt]| {
        let [s @ Stmt::Set(u, at, _), Stmt::For(r, range, body)] = block else {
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
            || !same_cell(idx, target)
            || !matches!(&**old, Expr::Element(id, at) if id==z && same_cell(idx,at))
            || v.bindings() & (1 << t) == 0
        {
            return None;
        }
        term(
            d,
            BinaryUpdate::term(*op, v)?,
            [*i, k],
            [Axis::dense(d.rows), Axis::dense(d.cols), columns],
            std::slice::from_ref(s),
        )
    };
    let (l, r) = (part(first)?, part(second)?);
    // Only the right matrix view changes at the diagonal. Both sides
    // share the reduction operation and both packed scale factors.
    if !l.same_operation(r)
        || l.scale.map(f64::to_bits) != r.scale.map(f64::to_bits)
        || l.left_scale.map(f64::to_bits) != r.left_scale.map(f64::to_bits)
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
        outputs: vec![Output::direct(dst)],
        mask: Mask::Split(r.y),
        fuse: d.fuse,
    }
    .typed(d, true)
}

impl Term {
    fn same_operation(self, other: Self) -> bool {
        let inline = |t: Self| t.inline_scale.map(|(a, left)| (a.to_bits(), left));
        self.integer == other.integer
            && self.combine == other.combine
            && self.update == other.update
            && self.swap == other.swap
            && inline(self) == inline(other)
    }

    pub(crate) fn ordinary(self) -> bool {
        !self.integer && self.combine == Op::Mul && matches!(self.update, Op::Add | Op::Sub)
    }
}
