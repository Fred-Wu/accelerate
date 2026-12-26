//! Loop distribution over an injective output domain. The reduction
//! and its consumers retain their own expression trees and each passes
//! through the ordinary legality, cost and emission machinery.
use super::{
    Dimension, Effects, Expr, Op, Reads, Reduction, Sequence, Stmt, cost, fixed_sequence, single,
    statements, step_value,
};
use crate::{DOUBLE, INTEGER, LOGICAL, Slot, VECTOR, WRITE};

use super::effects::Stores;
use std::borrow::Cow;

// A shifted count becomes an inclusive range only for a nonempty
// window. In R a:b descends when a > b, whereas a while loop skips it.
enum Guard {
    Stride(Expr),
    Window {
        from: Expr,
        to: Expr,
        by: Expr,
        descending: bool,
        exact: bool,
    },
}

impl Guard {
    fn stable(&self, writes: Effects) -> bool {
        match self {
            Self::Stride(x) => writes.invariant(x),
            Self::Window { from, to, by, .. } => {
                [from, to, by].into_iter().all(|x| writes.invariant(x))
            }
        }
    }

    fn holds(&self, slots: &[Slot]) -> bool {
        let integer = |x| cost::prepared_integer(x, slots);
        match self {
            Self::Stride(x) => integer(x).is_some_and(|n| n != 0),
            Self::Window {
                from,
                to,
                by,
                descending,
                exact,
            } => {
                let (Some(a), Some(b), Some(step)) = (integer(from), integer(to), integer(by))
                else {
                    return false;
                };
                if *exact {
                    // 'to' is the last visited value, one step before
                    // the equality exit for a trailing increment.
                    step != 0 && (b - a) % step == 0 && (b - a) / step >= 0
                } else if *descending {
                    step < 0 && a >= b
                } else {
                    step > 0 && a <= b
                }
            }
        }
    }
}

enum Layout {
    Physical(Dimension),
    Logical(Option<i64>),
}

// Smaller projections can avoid a layout restriction. They cannot
// recover the cost of compilation for a short standalone reduction.
enum Skip {
    Cost,
    Layout,
}

// Each site gets a private layout. A zero length selects the original
// traversal before evaluating any R operand. Sequential sites reuse the
// same allocation and a write-only result needs only the selection flag.
pub(crate) struct Buffer {
    shape: usize,
    kind: i32,
    reuse: bool,
    product: bool,
    axes: Vec<(Sequence, Layout)>,
    guards: Vec<Guard>,
    reduction: Option<Sequence>,
    needs_iteration: bool,
    initial: Option<(usize, f64)>,
}

impl Buffer {
    pub fn layout(&self) -> Slot {
        Slot {
            kind: self.kind,
            ..Slot::default()
        }
    }

    pub fn slot(&self, slots: &[Slot]) -> Slot {
        self.select(slots).unwrap_or_else(|_| self.layout())
    }

    fn select(&self, slots: &[Slot]) -> Result<Slot, Skip> {
        let mut slot = self.layout();
        if self.initial.is_some_and(|(id, n)| slots[id].scalar != n)
            || self.guards.iter().any(|guard| !guard.holds(slots))
        {
            return Err(Skip::Layout);
        }
        let depth = self
            .reduction
            .as_ref()
            .and_then(|seq| cost::footprint(seq, slots));
        // Forwarded inputs are restored at the final reduction index.
        // An empty loop must preserve the incoming bindings.
        if self.needs_iteration
            && !self
                .reduction
                .as_ref()
                .is_some_and(|seq| cost::nonempty(seq, slots))
        {
            return Err(Skip::Layout);
        }
        let shape = &slots[self.shape];
        if shape.len == 0
            || !cost::worth_distributing(depth, self.product, self.axes.len(), self.reuse)
        {
            return Err(Skip::Cost);
        }
        let mut dims = [1; 2];
        let mut cells = Some(1u64);
        for (pos, (seq, dim)) in self.axes.iter().enumerate() {
            let capacity = match dim {
                Layout::Physical(Dimension::Length) => shape.len,
                Layout::Physical(Dimension::Rows) => shape.rows,
                Layout::Physical(Dimension::Columns) => shape.cols,
                Layout::Logical(offset) => {
                    cost::axis_limit(seq, slots, *offset).ok_or(Skip::Layout)?
                }
            };
            let visits = cost::footprint(seq, slots);
            cells = cells.zip(visits).map(|(n, m)| n.saturating_mul(m));
            if visits.is_some_and(|n| n == 0 || (self.product && n < cost::MIN_PRODUCT_AXIS as u64))
            {
                return Err(Skip::Cost);
            }
            // A slice must not pay for the untouched part of a large
            // destination. Reject sparse or uncertain large footprints.
            if !self.reuse && capacity as u64 > visits.unwrap_or(0).saturating_mul(4).max(256) {
                return Err(Skip::Layout);
            }
            dims[pos] = capacity;
        }
        if self.product
            && let Some((n, k)) = cells.zip(depth)
            && n < cost::MIN_PRODUCT_CELLS as u64
            && n.saturating_mul(k) < cost::MIN_PRODUCT_WORK as u64
        {
            return Err(Skip::Cost);
        }
        if self.reuse {
            slot.len = 1;
        } else {
            let len = dims[0].checked_mul(dims[1]).ok_or(Skip::Layout)?;
            // Matching a shifted input can require padding before a
            // panel. Bound padding by one destination and keep repeated
            // sweeps over a smaller output in their original order.
            if len > shape.len
                && (!self.product
                    || cells.is_none_or(|n| n > shape.len as u64)
                    || len > shape.len.saturating_mul(2))
            {
                return Err(Skip::Layout);
            }
            slot.len = len;
            if self.axes.len() == 2 {
                slot.rows = dims[0];
                slot.cols = dims[1];
                slot.matrix = 1;
            }
        }
        Ok(slot)
    }

    // Private layouts and costs use values prepared on entry.
    // An enclosing write can invalidate them before this site runs.
    fn stable(&self, writes: Effects) -> bool {
        self.guards.iter().all(|guard| guard.stable(writes))
            && self.axes.iter().all(|(seq, _)| fixed_sequence(seq, writes))
            && self
                .reduction
                .as_ref()
                .is_none_or(|seq| fixed_sequence(seq, writes))
    }

    pub fn requires_storage(&self) -> bool {
        !self.reuse
    }
}

pub(crate) struct Schedule {
    pub body: Stmt,
    pub roles: Vec<u8>,
    pub buffers: Vec<Buffer>,
}

impl Schedule {
    pub fn plan(body: &Stmt, roles: &[u8], slots: &[Slot], single_use: bool) -> Self {
        let mut buffers = Vec::new();
        let mut body = body.clone();
        flatten(&mut body);
        distribute(&mut body, slots, &mut buffers, None, single_use);
        let mut roles = roles.to_vec();
        roles.resize(roles.len() + buffers.len(), VECTOR | WRITE);
        Self {
            body,
            roles,
            buffers,
        }
    }
}

// R braces group statements in the same environment. Flatten nested
// statement lists in source order, retaining loop and branch boundaries.
fn flatten(stmt: &mut Stmt) {
    match stmt {
        Stmt::Block(body) => {
            for child in body.iter_mut() {
                flatten(child)
            }
            if body.iter().any(|s| matches!(s, Stmt::Block(_))) {
                let old = std::mem::take(body);
                for child in old {
                    match child {
                        Stmt::Block(inner) => body.extend(inner),
                        s => body.push(s),
                    }
                }
            }
        }
        Stmt::If(_, yes, no) => {
            flatten(yes);
            if let Some(no) = no {
                flatten(no)
            }
        }
        Stmt::For(_, _, body) | Stmt::While(_, body) => flatten(body),
        _ => {}
    }
}

fn choice(temp: usize, yes: Stmt, no: Stmt) -> Stmt {
    Stmt::If(
        Expr::Size(Dimension::Length, temp),
        Box::new(yes),
        Some(Box::new(no)),
    )
}

fn distribute(
    stmt: &mut Stmt,
    slots: &[Slot],
    buffers: &mut Vec<Buffer>,
    enclosing: Option<Effects>,
    single_use: bool,
) {
    let temp = slots.len() + buffers.len();
    if let Some((replacement, buffer)) = schedule(stmt, slots, temp, enclosing.is_none()) {
        let Some(buffer) = buffer else {
            *stmt = replacement;
            return;
        };
        if enclosing.is_some_and(|writes| !buffer.stable(writes)) {
            return children(stmt, slots, buffers, enclosing, single_use);
        }
        if single_use {
            match buffer.select(slots) {
                Err(Skip::Cost) => return,
                Err(Skip::Layout) => return children(stmt, slots, buffers, enclosing, single_use),
                Ok(_) => {}
            }
        }
        // On a cache hit a smaller reduction can fit the vector cost
        // threshold even when the complete matrix is unprofitable.
        let inner = !single_use && buffer.axes.len() == 2;
        // Reserve this site's slot before planning its alternative.
        // A one-shot kernel knows which layout can be used at entry.
        buffers.push(buffer);
        let mut fallback = stmt.clone();
        if inner {
            children(&mut fallback, slots, buffers, enclosing, single_use);
            // Keep the original nest intact for tiling and SIMD. Test
            // the vector choice once when it implies outer loop entry.
            if let Stmt::For(_, seq, body) = &mut fallback
                && let Stmt::If(Expr::Size(Dimension::Length, id), yes, _) = &**body
                && *id == temp + 1
                && (!seq.can_be_empty()
                    || matches!(seq, Sequence::Count(Expr::Size(_, dst)) if *dst == buffers[*id - slots.len()].shape))
            {
                **body = (**yes).clone();
                fallback = choice(temp + 1, fallback, stmt.clone());
            }
        }
        let choice = choice(temp, replacement, fallback);
        // Only the initialisation of an outer counted loop happens
        // outside the kernel. Preserve an untouched binding on a failed
        // entry test, including missing() on a formal with a default.
        *stmt = match single(stmt) {
            Stmt::While(Some(test), _) => Stmt::If(test.clone(), Box::new(choice), None),
            Stmt::While(None, body) => match statements(body).first().and_then(super::exit_test) {
                Some(test) => Stmt::If(
                    test.clone(),
                    Box::new(Stmt::Block(vec![])),
                    Some(Box::new(choice)),
                ),
                None => choice,
            },
            _ => choice,
        };
        return;
    }
    children(stmt, slots, buffers, enclosing, single_use);
}

fn children(
    stmt: &mut Stmt,
    slots: &[Slot],
    buffers: &mut Vec<Buffer>,
    enclosing: Option<Effects>,
    single_use: bool,
) {
    let enclosing = enclosing.or_else(|| Some(Effects::inspect(std::slice::from_ref(stmt))));
    match stmt {
        Stmt::Block(body) => {
            for child in body {
                distribute(child, slots, buffers, enclosing, single_use)
            }
        }
        Stmt::If(_, yes, no) => {
            distribute(yes, slots, buffers, enclosing, single_use);
            if let Some(no) = no {
                distribute(no, slots, buffers, enclosing, single_use)
            }
        }
        Stmt::For(_, _, body) | Stmt::While(_, body) => {
            distribute(body, slots, buffers, enclosing, single_use)
        }
        _ => {}
    }
}

struct Exit {
    restore: Option<Stmt>,
    window: Option<Guard>,
}

struct Axis<'a> {
    id: usize,
    sequence: Cow<'a, Sequence>,
    exit: Option<Exit>,
}

impl<'a> Axis<'a> {
    fn read(stmts: &'a [Stmt], types: &[i32], outer: &[Self]) -> Option<(Self, &'a [Stmt])> {
        match stmts {
            [Stmt::For(id, seq, body)] => Some((
                Self {
                    id: *id,
                    sequence: Cow::Borrowed(seq),
                    exit: None,
                },
                statements(single(body)),
            )),
            [reset, loop_stmt] => Self::reset(reset, loop_stmt, types, outer),
            _ => None,
        }
    }

    fn reset(
        reset: &Stmt,
        loop_stmt: &'a Stmt,
        types: &[i32],
        outer: &[Self],
    ) -> Option<(Self, &'a [Stmt])> {
        let Stmt::Set(id, at, first) = reset else {
            return None;
        };
        let Stmt::While(test, body) = loop_stmt else {
            return None;
        };
        if !at.is_empty() || first.storage(types) != Some(INTEGER) {
            return None;
        }
        let c = super::Counted::parse(test.as_ref(), body, false)?;
        if c.id != *id {
            return None;
        }
        Some((Self::counted(&c, types, outer, first)?, c.payload))
    }

    // A count starts at one. Other integer inductions need a guard
    // for the interval, direction and reachability of an equality exit.
    fn counted(
        c: &super::Counted<'a>,
        types: &[i32],
        outer: &[Self],
        reset: &Expr,
    ) -> Option<Self> {
        let (amount, subtract) = c.step;
        if c.stop.storage(types) != Some(INTEGER) || amount.storage(types) != Some(INTEGER) {
            return None;
        }
        let by = if subtract {
            Expr::Unary(Op::Sub, Box::new(amount.clone()))
        } else {
            amount.clone()
        };
        let descending = match c.enter {
            Op::Gt | Op::Ge => true,
            Op::Lt | Op::Le => false,
            Op::Ne => false,
            _ => return None,
        };
        let unit = !descending && step_value(&by) == Some(1);
        let count = unit
            && !c.after
            && c.enter != Op::Ne
            && super::literal(reset) == Some(i64::from(!c.leading));
        let advance = |x| Expr::Binary(Op::Add, Box::new(x), Box::new(by.clone()));
        let adjust =
            |op, x: Expr, n| Expr::Binary(op, Box::new(x), Box::new(Expr::Literal(n, INTEGER)));
        let strict = matches!(c.enter, Op::Lt | Op::Gt | Op::Ne);
        // Preserve every operation in the original bound. Clamp counts
        // at their zero-trip boundary before subtracting a strict edge.
        let floor = f64::from(strict) - f64::from(c.leading);
        let proven = match c.stop {
            Expr::Literal(n, _) => *n >= floor,
            Expr::Size(..) => floor <= 0.,
            Expr::Scalar(id) => outer
                .iter()
                .any(|a| a.id == *id && matches!(a.sequence.as_ref(), Sequence::Count(_))),
            _ => false,
        };
        let mut to = c.stop.clone();
        if count && !proven {
            to = adjust(Op::Max, to, floor);
        }
        if unit {
            if floor != 0. {
                to = adjust(Op::Sub, to, floor);
            }
        } else if c.enter == Op::Ne {
            if !c.leading {
                to = Expr::Binary(Op::Sub, Box::new(to), Box::new(by.clone()));
            }
        } else {
            if strict {
                to = adjust(Op::Sub, to, if descending { -1. } else { 1. });
            }
            if c.leading {
                to = advance(to);
            }
        }
        let set = |value| Stmt::Set(c.id, vec![], value);
        // For a strided window the last index may fall short of 'to'.
        // Advance the actual value left by the generated sequence.
        let restore = if unit {
            Some(set(if c.leading {
                to.clone()
            } else {
                advance(to.clone())
            }))
        } else if c.leading {
            None
        } else {
            Some(set(advance(Expr::Scalar(c.id))))
        };
        let mut window = None;
        let sequence = if count {
            Sequence::Count(to)
        } else {
            let from = if c.leading {
                advance(reset.clone())
            } else {
                reset.clone()
            };
            window = Some(Guard::Window {
                from: from.clone(),
                to: to.clone(),
                by: by.clone(),
                descending,
                exact: c.enter == Op::Ne,
            });
            if unit {
                Sequence::Range(from, to)
            } else {
                Sequence::Seq {
                    from,
                    to,
                    by: Some(by),
                    seq_int: true,
                    order: [0, 1, 2],
                }
            }
        };
        Some(Self {
            id: c.id,
            sequence: Cow::Owned(sequence),
            exit: Some(Exit { restore, window }),
        })
    }

    fn wrap(&self, body: Stmt, restore: bool) -> Stmt {
        let traversal = Stmt::For(self.id, self.sequence.as_ref().clone(), Box::new(body));
        match self.exit.as_ref().and_then(|exit| exit.restore.as_ref()) {
            Some(exit) if restore => Stmt::Block(vec![traversal, exit.clone()]),
            _ => traversal,
        }
    }

    fn unique(&self, effects: Effects, types: &[i32], guards: &mut Vec<Guard>) -> bool {
        // A direct element loop may repeat values. Fractional steps can
        // truncate to one subscript, even when successive values differ.
        let injective = match self.sequence.as_ref() {
            Sequence::Elements(_) => false,
            Sequence::Seq { by: Some(step), .. } => match step_value(step) {
                Some(n) => n != 0,
                // The sequence emitter checks direction, zero and length.
                // A double step also needs a per-invocation integrality
                // proof, even if a triangular layout uses the outer span.
                None => match step.storage(types) {
                    Some(INTEGER) => true,
                    Some(DOUBLE) => {
                        guards.push(Guard::Stride(step.clone()));
                        true
                    }
                    _ => false,
                },
            },
            _ => true,
        };
        injective && fixed_sequence(&self.sequence, effects)
    }
}

fn schedule(
    stmt: &Stmt,
    slots: &[Slot],
    temp: usize,
    root: bool,
) -> Option<(Stmt, Option<Buffer>)> {
    if !matches!(stmt, Stmt::For(..) | Stmt::While(..) | Stmt::Block(_)) {
        return None;
    }
    let mut types: Vec<_> = slots.iter().map(|s| s.kind).collect();
    let mut axes = Vec::new();
    let mut region = statements(single(stmt));
    let mut initial = None;
    // The R front end passes the outer loop on its own. Its reset
    // happened in R, so check the prepared counter on every invocation.
    if root && let [Stmt::While(test, body)] = region {
        let c = super::Counted::parse(test.as_ref(), body, false)?;
        let first = slots[c.id].scalar;
        if slots[c.id].kind != INTEGER {
            return None;
        }
        initial = Some((c.id, first));
        axes.push(Axis::counted(
            &c,
            &types,
            &axes,
            &Expr::Literal(first, INTEGER),
        )?);
        region = c.payload;
    }
    while let Some((axis, inner)) = Axis::read(region, &types, &axes) {
        if axes.len() == 2 || axes.iter().any(|a: &Axis| a.id == axis.id) {
            return None;
        }
        // Establish each induction before reading dependent inner
        // bounds. A for counter has no storage type on frame entry.
        types[axis.id] = axis.sequence.index_kind(&types)?;
        axes.push(axis);
        region = inner;
    }
    if axes.is_empty() {
        return None;
    }
    let mut normal;
    let mut exit = None;
    if let [
        a @ Stmt::Set(..),
        b @ Stmt::Set(..),
        loop_stmt @ Stmt::While(..),
        rest @ ..,
    ] = region
    {
        // A reset commutes with an independent seed. The proof below
        // checks both the seed and the original reset expression.
        let (seed, (axis, update)) = [(a, b), (b, a)].into_iter().find_map(|(seed, reset)| {
            Some((seed, Axis::reset(reset, loop_stmt, &types, &axes)?))
        })?;
        normal = vec![seed.clone(), axis.wrap(Stmt::Block(update.to_vec()), false)];
        normal.extend_from_slice(rest);
        region = &normal;
        exit = axis.exit;
    }
    let forwarded = super::reduction::forward_inputs(region, &types);
    let mut saves = 0;
    if let Some((body, n)) = &forwarded {
        region = body;
        saves = *n;
    }
    let r = Reduction::read(region)?;
    let mut guards: Vec<_> = axes
        .iter_mut()
        .filter_map(|axis| axis.exit.as_mut())
        .chain(exit.as_mut())
        .filter_map(|exit| exit.window.take())
        .collect();
    let nest = |stmts, restore| {
        axes.iter()
            .rev()
            .fold(Stmt::Block(stmts), |body, axis| axis.wrap(body, restore))
    };
    let acc = r.acc;
    let k = r.counter;
    let mut step = Reads::default();
    step.record(r.update);
    let offsets = match axes.as_slice() {
        [outer, inner] => {
            super::Contraction::read(r.update, acc, &[], [inner.id, outer.id, k], None)
                .map(|c| c.offsets)
        }
        _ => None,
    };
    let translated = |at: &[Expr]| {
        offsets.is_some_and(|shifts| {
            axes.iter().rev().zip(shifts).any(|(axis, shift)| {
                !at.iter()
                    .any(|x| super::shifted(x) == Some((axis.id, shift)))
            })
        })
    };
    // Direct and mirrored stores need only one pass when each physical
    // coordinate agrees with the corresponding factor. Other layouts
    // can use the same private product as an arithmetic consumer.
    if let Some((_, at, _)) = r.store()
        && !translated(at)
        && exit.is_none()
        && axes.iter().all(|a| a.exit.is_none())
    {
        return (forwarded.is_some() && !step.ordered)
            .then(|| (nest(region.to_vec(), false), None));
    }
    if temp >= 64 {
        return None;
    }
    let mut seed = Reads::default();
    seed.record(r.seed);
    let writes = Effects::inspect(r.results);
    let changed = writes.with_counter(acc).with_counter(k);
    let mut bounds = changed;
    for axis in &axes {
        bounds = bounds.with_counter(axis.id);
    }
    let fixed_exit = fixed_sequence(r.sequence, bounds);
    if saves > 0 && !fixed_exit {
        return None;
    }
    let entry = bounds;
    for axis in &axes {
        if changed.writes(axis.id) || !axis.unique(bounds, &types, &mut guards) {
            return None;
        }
        bounds = bounds.without_counter(axis.id);
    }
    if guards.iter().any(|guard| !guard.stable(entry))
        || writes.writes(k)
        || !fixed_sequence(r.sequence, changed)
        || !step.uses(acc)
        || !step.stable(writes.without_counter(acc))
    {
        return None;
    }
    let mut results = Reads::default();
    let stores = Stores::inspect(r.results, &mut results)?;
    if !results.uses(acc) || results.ordered || (results.uses(k) && !fixed_exit && exit.is_none()) {
        return None;
    }
    // Use the exact accumulator storage type. The original consumer
    // assignment still checks a mixed-type replacement separately.
    let kind = r.seed.storage(&types)?;
    if !matches!(kind, DOUBLE | INTEGER | LOGICAL) {
        return None;
    }
    let injective = |at: &[Expr]| {
        axes.iter()
            .all(|a| at.iter().any(|e| affine_axis(e) == Some(a.id)))
            && at.iter().all(|e| changed.invariant(e))
    };
    let once = |id: usize| stores.repeated & (1 << id) == 0;
    // A seed can read its original cell if exactly one injective store
    // writes that address. Another output can still hold the reduction.
    if !seed.stable(changed) {
        let Expr::Element(id, indices) = r.seed else {
            return None;
        };
        if !once(*id)
            || !injective(indices)
            || !stores
                .guaranteed
                .iter()
                .any(|s| s.id == *id && super::same_cell(indices, s.at))
        {
            return None;
        }
    }

    // Prefer a write-only destination of the right type over any
    // temporary. Keep a physical address when the producer can use it.
    let multiple = stores.guaranteed.len() > 1;
    let (dst, at, reuse, logical) = stores
        .guaranteed
        .into_iter()
        // A carried address can change without a visible output axis.
        .filter(|s| changed.changes(s.indices) || axes.iter().all(|a| s.indices & (1 << a.id) != 0))
        .map(|s| {
            let logical = !injective(s.at) || translated(s.at);
            let reuse = !logical && slots[s.id].kind == kind && !results.uses(s.id) && once(s.id);
            (s.id, s.at, reuse, logical)
        })
        .max_by_key(|(_, _, reuse, logical)| (*reuse, !*logical))?;
    // A diagonal can project onto either dimension. Size one private
    // vector from the traversed interval, independently of the matrix
    // aspect ratio or which of several stores came last.
    let diagonal =
        axes.len() == 1 && at.len() == 2 && at.iter().all(|e| affine_axis(e) == Some(axes[0].id));
    let logical = logical || (!reuse && (diagonal || multiple));
    // Project onto one physical dimension per axis. A diagonal or
    // a single row/column requires a vector, even for matrix output.
    let mut projected = Vec::new();
    let mut layout = Vec::new();
    let mut project = |axis: &Axis, index: Expr, dimension: Option<Dimension>| {
        // A moving triangular endpoint spans the enclosing axis.
        // Use this envelope only for sizing. The emitted sequence
        // retains the original endpoints, direction and step.
        let outer = &axes[0];
        let span = axis.sequence.as_ref();
        let moving = |x: &Expr| matches!(x,Expr::Scalar(s) if *s==outer.id);
        let envelope;
        let span = match span.bounds() {
            Some((a, b)) if moving(a) || moving(b) => {
                let fixed = if moving(a) { b } else { a };
                let (lo, hi) = outer.sequence.bounds()?;
                if logical && ![lo, hi].iter().any(|edge| super::same_index(edge, fixed)) {
                    // Cover both ends of the enclosing interval and
                    // the fixed edge, regardless of traversal direction.
                    let edge = |op| {
                        let ends = Expr::Binary(op, Box::new(lo.clone()), Box::new(hi.clone()));
                        Expr::Binary(op, Box::new(ends), Box::new(fixed.clone()))
                    };
                    envelope = Sequence::Range(edge(Op::Min), edge(Op::Max));
                    &envelope
                } else {
                    outer.sequence.as_ref()
                }
            }
            _ => span,
        };
        if logical && !fixed_sequence(span, Effects::default().with_counter(outer.id)) {
            return None;
        }
        let storage = if let Some(dim) = dimension {
            projected.push(index);
            Layout::Physical(dim)
        } else {
            let offset = offsets.map(|all| all[layout.len()]);
            projected.push(cost::coordinate(span, axis.id, offset)?);
            Layout::Logical(offset)
        };
        layout.push((span.clone(), storage));
        Some(())
    };
    if logical {
        for axis in axes.iter().rev() {
            project(axis, Expr::Scalar(axis.id), None)?
        }
    } else {
        for (pos, x) in at.iter().enumerate() {
            if let Some(axis) = axes.iter().find(|a| affine_axis(x) == Some(a.id)) {
                let dim = if at.len() == 1 {
                    Dimension::Length
                } else if pos == 0 {
                    Dimension::Rows
                } else {
                    Dimension::Columns
                };
                project(axis, x.clone(), Some(dim))?;
                if axes.len() == 1 {
                    break;
                }
            }
        }
    }
    let allocation = Buffer {
        shape: dst,
        kind,
        reuse,
        product: offsets.is_some(),
        axes: layout,
        guards,
        reduction: fixed_exit.then(|| r.sequence.clone()),
        needs_iteration: saves > 0,
        initial,
    };
    let (temp, at) = if reuse { (dst, at) } else { (temp, &projected) };
    let mut producer = region[..2].to_vec();
    producer.push(Stmt::Set(temp, at.clone(), Expr::Scalar(acc)));
    let mut consumer = vec![Stmt::Set(acc, vec![], Expr::Element(temp, at.clone()))];
    let mut restore = exit.and_then(|exit| exit.restore);
    if let Sequence::Seq { by: Some(by), .. } = r.sequence
        && let Some(advance) = &restore
    {
        // Each point has the same guarded sequence. Publish its actual
        // exit once, undoing the step only while replaying private loads.
        producer.push(advance.clone());
        if saves == 0 {
            restore = None;
        } else {
            let prev = Expr::Binary(Op::Sub, Box::new(Expr::Scalar(k)), Box::new(by.clone()));
            consumer.push(Stmt::Set(k, vec![], prev));
        }
    } else if saves > 0 && restore.is_some() {
        let (_, last) = r.sequence.bounds()?;
        consumer.push(Stmt::Set(k, vec![], last.clone()));
    }
    consumer.extend_from_slice(&r.results[..saves]);
    consumer.extend(restore);
    consumer.extend_from_slice(&r.results[saves..]);
    Some((
        Stmt::Block(vec![nest(producer, false), nest(consumer, true)]),
        Some(allocation),
    ))
}

fn affine_axis(expr: &Expr) -> Option<usize> {
    let (base, _) = super::split_shift(expr);
    if let Expr::Scalar(id) = base {
        return Some(*id);
    }
    if let Expr::Binary(Op::Mul, a, b) = base {
        for (x, c) in [(a, b), (b, a)] {
            if let Expr::Scalar(id) = x.as_ref()
                && step_value(c).is_some_and(|n| n != 0)
            {
                return Some(*id);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_size_follows_the_selected_domain_and_storage_type() {
        let mut slots = [
            Slot {
                rows: 10_000,
                cols: 10_000,
                len: 100_000_000,
                matrix: 1,
                kind: DOUBLE,
                ..Slot::default()
            },
            Slot {
                kind: INTEGER,
                scalar: 4.,
                ..Slot::default()
            },
        ];
        let mut b = Buffer {
            shape: 0,
            kind: DOUBLE,
            reuse: false,
            product: false,
            axes: vec![(
                Sequence::Count(Expr::Size(Dimension::Rows, 0)),
                Layout::Physical(Dimension::Rows),
            )],
            guards: Vec::new(),
            reduction: Some(Sequence::Count(Expr::Scalar(1))),
            needs_iteration: false,
            initial: None,
        };
        assert_eq!(b.slot(&slots).byte_len(), 80_000);
        for kind in [INTEGER, LOGICAL] {
            b.kind = kind;
            assert_eq!(b.slot(&slots).byte_len(), 40_000);
        }
        let empty = Slot {
            cols: 0,
            len: 0,
            ..slots[0]
        };
        assert_eq!(b.slot(&[empty, slots[1]]).byte_len(), 0);
        slots[1].scalar = 1.;
        assert_eq!(b.slot(&slots).len, 0);
        slots[1].scalar = 4.;
        b.axes[0].0 = Sequence::Count(Expr::Literal(5., INTEGER));
        assert_eq!(b.slot(&slots).len, 0);
    }
}
