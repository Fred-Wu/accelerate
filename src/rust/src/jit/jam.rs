//! Combine independent outer iterations of numerical R loops. Earlier copies
//! use private scalar registers. The final copy uses the original R bindings,
//! so the ordinary emitters also handle the last group and all visible locals.
use super::{
    Emitter, Expr, I, I32, I64, InstBuilder, Local, Number, Stmt, UNBOUND, Value, bounds, counted,
    dependence::Effects, sequence::Items, variable,
};
use crate::syntax::Sequence;

enum Phase<'a> {
    Statements(Vec<Stmt>),
    Counted(Stmt, Vec<Stmt>),
    For(usize, &'a Sequence, Stmt),
    Varying {
        row: usize,
        suffix: bool,
        common: Stmt,
        edges: Vec<(usize, Sequence, Stmt)>,
    },
}

pub(super) struct Plan<'a> {
    counters: Vec<usize>,
    phases: Vec<Phase<'a>>,
    partitions: Vec<Partition>,
    slots: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Partition {
    Axis {
        rank: usize,
        axis: usize,
        scale: Extent,
        offset: Option<(Extent, bool)>,
        shift: i64,
    },
    Block {
        rows: Rows,
        pitch: Extent,
        shift: i64,
    },
}

#[derive(Clone, Copy, PartialEq)]
struct Rows {
    first: Extent,
    limit: Extent,
    induction: Option<Induction>,
}

#[derive(Clone, Copy, PartialEq)]
struct Induction {
    enter: I,
    amount: Extent,
    subtract: bool,
    // A leading step shifts the entire interval by one step. Include
    // that shift in comparisons between traversals of the same output.
    leading: bool,
}

impl Rows {
    fn sequence(seq: &Sequence) -> Option<Self> {
        let (first, limit) = match seq {
            Sequence::Count(n) => (Extent::Literal(1), extent(n)?),
            Sequence::Range(a, b) | Sequence::Seq { from: a, to: b, .. } => {
                (extent(a)?, extent(b)?)
            }
            Sequence::Elements(_) => return None,
        };
        Some(Self {
            first,
            limit,
            induction: None,
        })
    }

    fn counted(start: &Expr, plan: &counted::Inner) -> Option<Self> {
        plan.fixed.then_some(())?;
        Some(Self {
            first: extent(start)?,
            limit: extent(plan.limit)?,
            induction: Some(Induction {
                enter: plan.enter,
                amount: extent(plan.amount.0)?,
                subtract: plan.amount.1,
                leading: plan.leading,
            }),
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Extent {
    Size(usize, usize),
    Count(usize),
    Literal(i64),
}

fn extent(x: &Expr) -> Option<Extent> {
    Some(match x {
        Expr::Size(op, id) => Extent::Size(*id, super::size_offset(op)?),
        Expr::Scalar(id) => Extent::Count(*id),
        _ => Extent::Literal(bounds::literal(x)?),
    })
}

fn operands<'a>(x: &'a Expr, operator: &str) -> Option<[(&'a Expr, &'a Expr); 2]> {
    let Expr::Binary(op, a, b) = x else {
        return None;
    };
    (op == operator).then_some([(a, b), (b, a)])
}

fn fixed_sequence(seq: &Sequence, effects: Effects) -> bool {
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

struct Builder<'a> {
    outer: usize,
    selectors: [Option<&'a Expr>; 64],
    effects: Effects,
    // Every access to a writable binding must select the same partition
    // (linear index, row or column, including the same stable offset).
    partitions: [Vec<Partition>; 64],
    block: Option<(usize, Rows)>,
    defined: u64,
    uniform: u64,
    names: Vec<[usize; 64]>,
    slots: usize,
    work: usize,
    streams: usize,
    peak: usize,
    doubles: u64,
    reads: u64,
    stores: u64,
    shared: Vec<(&'a Expr, usize)>,
    reuse: bool,
    shared_call: bool,
}

fn list(stmt: &Stmt) -> &[Stmt] {
    match stmt {
        Stmt::Block(body) => body,
        _ => std::slice::from_ref(stmt),
    }
}

impl<'a> Builder<'a> {
    fn temporary(&mut self) -> Option<usize> {
        let id = self.slots;
        self.slots += 1;
        (id < 64).then_some(id)
    }

    fn private(&mut self, id: usize) -> Option<()> {
        if self.names[0][id] == id {
            for lane in 0..self.names.len() - 1 {
                self.names[lane][id] = self.temporary()?;
            }
        }
        self.defined |= 1 << id;
        Some(())
    }

    // Resolve an unchanged setup value for the proof only. The emitted
    // loop still evaluates the assignment and retains the visible local.
    fn selector<'b>(&self, x: &'b Expr) -> &'b Expr
    where
        'a: 'b,
    {
        match x {
            Expr::Scalar(id) => self.selectors[*id].unwrap_or(x),
            _ => x,
        }
    }

    fn stable_extent(&self, x: &Expr) -> Option<Extent> {
        match extent(self.selector(x))? {
            Extent::Count(id) if self.effects.writes(id) || self.defined & (1 << id) != 0 => None,
            n => Some(n),
        }
    }

    fn partitions(&self, at: &[Expr]) -> Vec<Partition> {
        let mut keys = Vec::new();
        let counter = |e: &Expr| matches!(self.selector(e), Expr::Scalar(k) if *k == self.outer);
        for (axis, x) in at.iter().enumerate() {
            let (base, shift) = bounds::split_shift(self.selector(x));
            let mut scale = Extent::Literal(1);
            let mut offset = None;
            if !counter(base) {
                let Expr::Binary(op, a, b) = base else {
                    continue;
                };
                let (term, reversed) = if counter(a) {
                    (b, false)
                } else if counter(b) {
                    (a, true)
                } else {
                    continue;
                };
                let Some(n) = self.stable_extent(term) else {
                    continue;
                };
                match op.as_str() {
                    "*" => scale = n,
                    "+" => offset = Some((n, false)),
                    "-" => {
                        if reversed {
                            scale = Extent::Literal(-1);
                        }
                        offset = Some((n, !reversed));
                    }
                    _ => continue,
                }
            }
            keys.push(Partition::Axis {
                rank: at.len(),
                axis,
                scale,
                offset,
                shift,
            });
        }
        if keys.is_empty()
            && let [x] = at
        {
            keys.extend(self.block_partition(x));
        }
        keys
    }

    fn block_partition(&self, x: &Expr) -> Option<Partition> {
        // In linear storage, the distance between adjacent blocks must
        // cover every row visited, including any padding in the pitch.
        let (row, rows) = self.block?;
        let (_, offset) = operands(x, "+")?
            .into_iter()
            .find(|(i, _)| matches!(i, Expr::Scalar(k) if *k == row))?;
        for (n, col) in operands(self.selector(offset), "*")? {
            if let Some(pitch) = self.stable_extent(n)
                && let Some((id, shift)) = bounds::shifted(self.selector(col))
                && id == self.outer
            {
                return Some(Partition::Block { rows, pitch, shift });
            }
        }
        None
    }

    fn access(&mut self, id: usize, at: &[Expr], write: bool) -> Option<()> {
        if write {
            self.streams += self.names.len();
            self.stores |= 1 << id;
        } else {
            self.streams += 1;
            self.reads |= 1 << id;
        }
        if self.effects.writes(id) {
            // A diagonal element belongs to both a row and a column.
            // Keep every partition consistent with all accesses so far.
            let keys = self.partitions(at);
            let prior = &mut self.partitions[id];
            if prior.is_empty() {
                *prior = keys;
            } else {
                prior.retain(|key| keys.contains(key));
            }
            if prior.is_empty() {
                return None;
            }
        }
        Some(())
    }

    // Only unconditional arithmetic can move out of a copy. In particular,
    // keep a short-circuit operand and a missing-value predicate intact.
    fn expr(&mut self, x: &'a Expr, lane: usize, share: Option<Effects>) -> Option<Expr> {
        if let Some(stable) = share
            && match x {
                Expr::Element(..) | Expr::Unary(..) | Expr::Binary(..) => stable.invariant(x),
                Expr::Call(target, args) => {
                    target.reorderable && args.iter().all(|a| stable.invariant(a))
                }
                _ => false,
            }
        {
            if lane == 0 {
                let id = self.temporary()?;
                self.shared.push((x, id));
                self.shared_call |= matches!(x, Expr::Call(..));
                self.reuse = true;
                return Some(Expr::Scalar(id));
            }
            let (_, id) = self.shared.iter().find(|(a, _)| std::ptr::eq(*a, x))?;
            return Some(Expr::Scalar(*id));
        }
        self.work += 1;
        let mut args = |xs: &'a [Expr]| {
            xs.iter()
                .map(|v| self.expr(v, lane, None))
                .collect::<Option<_>>()
        };
        Some(match x {
            Expr::Literal(n, k) => Expr::Literal(*n, *k),
            Expr::Size(op, id) => Expr::Size(op.clone(), *id),
            Expr::Scalar(id) => {
                if self.effects.writes(*id) && self.defined & (1 << id) == 0 {
                    return None;
                }
                Expr::Scalar(self.names[lane][*id])
            }
            Expr::Element(id, at) => {
                let indices = args(at)?;
                self.access(*id, at, false)?;
                Expr::Element(*id, indices)
            }
            Expr::Unary(op, a) => {
                let eager = share.filter(|_| !op.starts_with("is."));
                Expr::Unary(op.clone(), Box::new(self.expr(a, lane, eager)?))
            }
            Expr::Binary(op, a, b) => {
                let eager = share.filter(|_| !matches!(op.as_str(), "&&" | "||"));
                Expr::Binary(
                    op.clone(),
                    Box::new(self.expr(a, lane, eager)?),
                    Box::new(self.expr(b, lane, eager)?),
                )
            }
            Expr::Call(target, xs) if target.reorderable => {
                self.work += 4;
                Expr::Call(
                    target.clone(),
                    xs.iter()
                        .map(|v| self.expr(v, lane, share))
                        .collect::<Option<_>>()?,
                )
            }
            _ => return None,
        })
    }

    fn assignments(&mut self, body: &'a [Stmt], common: Option<usize>) -> Option<Vec<Stmt>> {
        let mut result = Vec::new();
        let initial = common.map(|id| self.effects.without_counter(id));
        let mut stable = initial;
        for stmt in body {
            // A row-local value stays common along a straight-line path.
            // Branches and nested loops can overwrite it on just one path.
            if !matches!(stmt, Stmt::Set(..)) {
                stable = initial;
            }
            if let Stmt::Block(block) = stmt {
                result.extend(self.assignments(block, common)?);
                continue;
            }
            if let Stmt::For(id, seq, inner) = stmt {
                let enclosing = stable?;
                if !fixed_sequence(seq, enclosing) {
                    return None;
                }
                self.defined |= 1 << id;
                let saved = std::mem::replace(&mut self.effects, enclosing);
                let rows = self.assignments(list(inner), Some(*id))?;
                self.effects = saved;
                result.push(Stmt::For(*id, seq.clone(), Box::new(Stmt::Block(rows))));
                continue;
            }
            if let Stmt::If(test, yes, no) = stmt
                && stable.is_some_and(|s| s.invariant(test))
            {
                self.reuse |= !matches!(test, Expr::Literal(..));
                // The same rows execute in every copy. Keep any shared
                // expressions inside the branch that actually uses them.
                let before = self.defined;
                let yes = self.assignments(list(yes), common)?;
                let after_yes = std::mem::replace(&mut self.defined, before);
                let no = match no {
                    Some(no) => Some(Box::new(Stmt::Block(self.assignments(list(no), common)?))),
                    None => None,
                };
                self.defined &= after_yes;
                self.uniform = 0;
                self.work += 1;
                result.push(Stmt::If(test.clone(), Box::new(Stmt::Block(yes)), no));
                continue;
            }
            if let Stmt::If(test, yes, no) = stmt {
                // Decisions can differ across copies. Keep each load under
                // its own guard. A skipped scalar write could leave a value
                // from the preceding copy visible in R.
                let width = self.names.len();
                let before = self.streams;
                let yes = self.assignments(list(yes), None)?;
                let taken = std::mem::replace(&mut self.streams, before);
                let no = match no {
                    Some(no) => self.assignments(list(no), None)?,
                    None => vec![],
                };
                self.streams = self.streams.max(taken);
                if !yes
                    .iter()
                    .chain(&no)
                    .all(|s| matches!(s, Stmt::Set(_, at, _) if !at.is_empty()))
                {
                    return None;
                }
                for lane in 0..width {
                    let branch = |body: &[Stmt]| {
                        Box::new(Stmt::Block(
                            body.iter().skip(lane).step_by(width).cloned().collect(),
                        ))
                    };
                    result.push(Stmt::If(
                        self.expr(test, lane, None)?,
                        branch(&yes),
                        (!no.is_empty()).then(|| branch(&no)),
                    ));
                }
                self.reuse |= common.is_some() && self.reads & !self.stores != 0;
                continue;
            }
            let Stmt::Set(id, at, rhs) = stmt else {
                return None;
            };
            let mut copies = Vec::new();
            for lane in 0..self.names.len() {
                let value = self.expr(rhs, lane, stable)?;
                let indices = at
                    .iter()
                    .map(|x| self.expr(x, lane, stable))
                    .collect::<Option<_>>()?;
                copies.push((indices, value));
            }
            for (x, temp) in std::mem::take(&mut self.shared) {
                result.push(Stmt::Set(temp, vec![], self.expr(x, 0, None)?));
            }
            if at.is_empty() {
                self.private(*id)?;
                stable = stable.map(|s| {
                    if s.invariant(rhs) {
                        s.without_counter(*id)
                    } else {
                        s.with_counter(*id)
                    }
                });
                self.uniform &= !(1 << id);
                if self.effects.invariant(rhs) {
                    self.uniform |= 1 << id;
                }
            } else {
                self.access(*id, at, true)?;
            }
            for (lane, (indices, value)) in copies.into_iter().enumerate() {
                result.push(Stmt::Set(self.names[lane][*id], indices, value));
            }
        }
        Some(result)
    }

    fn sequence(&mut self, seq: &'a Sequence, lane: usize) -> Option<Sequence> {
        let mut copy = |x| self.expr(x, lane, None);
        Some(match seq {
            Sequence::Count(n) => Sequence::Count(copy(n)?),
            Sequence::Range(a, b) => Sequence::Range(copy(a)?, copy(b)?),
            Sequence::Seq {
                from,
                to,
                by,
                seq_int,
                order,
            } => Sequence::Seq {
                from: copy(from)?,
                to: copy(to)?,
                by: match by {
                    Some(x) => Some(copy(x)?),
                    None => None,
                },
                seq_int: *seq_int,
                order: *order,
            },
            Sequence::Elements(_) => return None,
        })
    }

    fn counted(&mut self, plan: counted::Inner<'a>, repeat: bool) -> Option<Phase<'a>> {
        let id = plan.id;
        if self.uniform & (1 << id) == 0 {
            return None;
        }
        for names in &mut self.names {
            names[id] = id;
        }
        let before = self.defined;
        let mut rows = self.assignments(plan.payload, Some(id))?;
        let step = plan.step.clone();
        if plan.leading {
            rows.insert(0, step);
        } else {
            rows.push(step);
        }
        let width = self.names.len();
        let mut condition = self.expr(plan.condition, 0, None)?;
        if !plan.fixed {
            for lane in 1..width {
                let test = self.expr(plan.condition, lane, None)?;
                let op = if repeat { "||" } else { "&&" };
                condition = Expr::Binary(op.into(), Box::new(condition), Box::new(test));
            }
        }
        let guard = if repeat {
            let exit = Stmt::If(condition, Box::new(Stmt::Break), None);
            if plan.after {
                rows.push(exit);
            } else {
                rows.insert(0, exit);
            }
            None
        } else {
            Some(condition)
        };
        let common = Stmt::While(guard, Box::new(Stmt::Block(rows)));
        let mut loops = Vec::new();
        if !plan.fixed {
            // A lane which never executes cannot supply the visible value
            // of a conditional assignment made by an earlier lane.
            if !plan.after && self.defined != before {
                return None;
            }
            self.private(id)?;
            self.peak = self.peak.max(self.streams);
            self.streams = 0;
            let rest = self.assignments(plan.body, None)?;
            for lane in 0..width {
                let dest = self.names[lane][id];
                if dest != id {
                    loops.push(Stmt::Set(dest, vec![], Expr::Scalar(id)));
                }
                let test = self.expr(plan.condition, lane, None)?;
                let enter = if repeat {
                    Expr::Unary("!".into(), Box::new(test))
                } else {
                    test
                };
                let body = rest.iter().skip(lane).step_by(width).cloned().collect();
                loops.push(Stmt::While(Some(enter), Box::new(Stmt::Block(body))));
            }
        }
        self.defined = before;
        self.uniform = 0;
        Some(Phase::Counted(common, loops))
    }

    fn build(mut self, body: &'a [Stmt]) -> Option<Plan<'a>> {
        let slots = self.slots;
        self.private(self.outer)?;
        let mut phases = Vec::new();
        let mut can_resume = true;
        for stmt in body {
            let setup = self.selectors;
            // A selector may depend only on the column and stable inputs.
            // Invalidate it before a loop that can change it on any row.
            if matches!(
                stmt,
                Stmt::For(..) | Stmt::While(..) | Stmt::If(..) | Stmt::Block(..)
            ) {
                let changes = Effects::inspect(std::slice::from_ref(stmt));
                for (id, selector) in self.selectors.iter_mut().enumerate().take(slots) {
                    if changes.writes(id) {
                        *selector = None;
                    }
                }
            }
            self.streams = 0;
            self.stores = 0;
            self.shared_call = false;
            self.reads = 0;
            phases.push(match stmt {
                Stmt::For(id, seq, inner) => {
                    let fixed = |x| self.effects.invariant(x);
                    if fixed_sequence(seq, self.effects) {
                        self.defined |= 1 << id;
                        self.reuse |= matches!(seq, Sequence::Elements(_));
                        self.block = Rows::sequence(seq).map(|rows| (*id, rows));
                        let rows = self.assignments(list(inner), Some(*id))?;
                        Phase::For(*id, seq, Stmt::Block(rows))
                    } else {
                        // A shared endpoint aligns unit ranges. With different
                        // starts, finish each private prefix before the common
                        // suffix. Otherwise finish the private tails last.
                        let suffix = match seq {
                            Sequence::Count(_) => false,
                            Sequence::Seq {
                                from,
                                by: Some(step),
                                ..
                            } if fixed(from) && fixed(step) => false,
                            Sequence::Seq {
                                to, by: Some(step), ..
                            } if can_resume && fixed(to) && fixed(step) => true,
                            Sequence::Range(a, b)
                            | Sequence::Seq {
                                from: a,
                                to: b,
                                by: None,
                                ..
                            } if fixed(a) || fixed(b) => fixed(b),
                            _ => return None,
                        };
                        let sequences = (0..self.names.len())
                            .map(|lane| self.sequence(seq, lane))
                            .collect::<Option<Vec<_>>>()?;
                        self.defined |= 1 << id;
                        let common = Stmt::Block(self.assignments(list(inner), Some(*id))?);
                        self.private(*id)?;
                        let width = self.names.len();
                        let mut edges = Vec::new();
                        self.peak = self.peak.max(self.streams);
                        self.streams = 0;
                        let rows = self.assignments(list(inner), None)?;
                        for (lane, seq) in sequences.into_iter().enumerate() {
                            let body = rows.iter().skip(lane).step_by(width).cloned().collect();
                            edges.push((self.names[lane][*id], seq, Stmt::Block(body)));
                        }
                        Phase::Varying {
                            row: *id,
                            suffix,
                            common,
                            edges,
                        }
                    }
                }
                Stmt::While(test, inner) => {
                    let plan = counted::inner(test.as_ref(), inner, self.effects)?;
                    self.block = setup[plan.id]
                        .and_then(|x| Rows::counted(x, &plan))
                        .map(|rows| (plan.id, rows));
                    self.counted(plan, test.is_none())?
                }
                _ => Phase::Statements(self.assignments(std::slice::from_ref(stmt), None)?),
            });
            self.block = None;
            // Only private scalar setup may be repeated when a dynamic
            // suffix proof transfers control to the ordinary outer loop.
            can_resume &= matches!(stmt, Stmt::Set(_, at, _) if at.is_empty());
            if let Stmt::Set(id, at, rhs) = stmt
                && at.is_empty()
            {
                let x = self.selector(rhs);
                self.selectors[*id] = self
                    .effects
                    .without_counter(self.outer)
                    .invariant(x)
                    .then_some(x);
            }
            // Concurrent stores to multiple double arrays cost more
            // than the shared loads save in the sweep benchmarks.
            if !self.shared_call && (self.doubles & self.stores).count_ones() >= 2 {
                return None;
            }
            self.peak = self.peak.max(self.streams);
        }
        if !self.reuse
            || !fits(
                self.work,
                self.peak + self.slots - slots,
                cfg!(target_arch = "aarch64"),
            )
        {
            return None;
        }
        Some(Plan {
            counters: self.names.iter().map(|names| names[self.outer]).collect(),
            phases,
            partitions: self
                .partitions
                .into_iter()
                .filter_map(|keys| keys.into_iter().next())
                .collect(),
            slots: self.slots,
        })
    }
}

// Reserve room for addressing, validity checks and interrupt polling.
// AArch64 has 32 vector registers and baseline x86-64 has 16. Estimate
// pressure from the expanded body's streams and private scalar registers.
fn fits(work: usize, live: usize, arm64: bool) -> bool {
    work <= 128 && live <= if arm64 { 28 } else { 14 }
}

impl Emitter<'_, '_> {
    pub(super) fn jam_plan<'a>(&self, id: usize, body: &'a [Stmt]) -> Option<Plan<'a>> {
        if self.checked_path
            || self.compact_updates
            || self.counts.is_some()
            || self.locals.len() != self.initial_slots.len()
        {
            return None;
        }
        let body = match body {
            [one] => list(one),
            _ => body,
        };
        if !body
            .iter()
            .any(|s| matches!(s, Stmt::For(..) | Stmt::While(..)))
        {
            return None;
        }
        let effects = Effects::inspect(body);
        if effects.writes(id) {
            return None;
        }
        for width in [4, 2] {
            let builder = Builder {
                outer: id,
                selectors: [None; 64],
                effects: effects.with_counter(id),
                defined: 0,
                uniform: 0,
                partitions: std::array::from_fn(|_| Vec::new()),
                block: None,
                names: vec![std::array::from_fn(|i| i); width],
                slots: self.locals.len(),
                work: 0,
                streams: 0,
                peak: 0,
                doubles: self.locals.iter().enumerate().fold(0, |mask, (id, l)| {
                    mask | (u64::from(l.kind == super::DOUBLE) << id)
                }),
                reads: 0,
                stores: 0,
                shared: Vec::new(),
                reuse: false,
                shared_call: false,
            };
            if let Some(plan) = builder.build(body) {
                return Some(plan);
            }
        }
        None
    }

    // Inspect the prepared value without marking a promise as read.
    // A failed proof leaves the ordinary loop to evaluate its subscript.
    fn extent_value(&mut self, n: Extent, resume: super::Block) -> Value {
        match n {
            Extent::Size(id, dim) => self.dim(id, dim),
            Extent::Literal(n) => self.b.ins().iconst(I64, n),
            Extent::Count(id) => {
                let local = self.locals[id];
                if let Some(index) = local.index {
                    return index.one_based;
                }
                let v = self.scalar_value(local);
                let (whole, valid) = self.whole_number(v);
                self.loop_test(valid, resume);
                whole
            }
        }
    }

    // The pitch must exceed the maximum distance between any two rows.
    // The endpoint can be exclusive, and a post-tested loop always visits
    // its first row. Moving the step before the body preserves this span.
    fn row_distance(&mut self, rows: Rows, resume: super::Block) -> Value {
        let first = self.extent_value(rows.first, resume);
        let limit = self.extent_value(rows.limit, resume);
        let distance = if let Some(step) = rows.induction {
            let mut delta = self.extent_value(step.amount, resume);
            if step.subtract {
                delta = self.b.ins().ineg(delta);
            }
            let count = self.counted_steps(step.enter, first, limit, delta, resume);
            self.b.ins().imul(count, delta)
        } else {
            self.b.ins().isub(limit, first)
        };
        self.b.ins().iabs(distance)
    }

    pub(super) fn jam_prefix(
        &mut self,
        plan: Plan,
        items: Items,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let width = plan.counters.len() as i64;
        let outer = *plan.counters.last()?;
        let real = self.locals.len();
        let empty = self.b.ins().f64const(0.);
        let clean = self.b.ins().iconst(I32, 0);
        self.locals.resize_with(plan.slots, || {
            Local::new(self.b, 0, Number(empty, UNBOUND), clean)
        });

        let count = self.b.ins().isub(len, start);
        let (_, end) = self.full_groups(start, count, width);
        let position = variable(self.b, start);
        let (top, done) = self.start_loop();
        let k = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, k, end);
        self.loop_test(more, done);
        for partition in plan.partitions {
            match partition {
                Partition::Axis { scale, offset, .. } => {
                    if let Some((n, _)) = offset {
                        self.extent_value(n, done);
                    }
                    let stride = self.extent_value(scale, done);
                    self.loop_test(stride, done);
                }
                Partition::Block { rows, pitch, .. } => {
                    let distance = self.row_distance(rows, done);
                    let step = self.extent_value(pitch, done);
                    let apart = self.b.ins().icmp(I::SignedGreaterThan, step, distance);
                    self.loop_test(apart, done);
                }
            }
        }
        let mut seen = Vec::new();
        for (lane, &id) in plan.counters.iter().enumerate() {
            let index = self.b.ins().iadd_imm_s(k, lane as i64);
            self.bind_item(id, items, index)?;
            if self.locals[outer].kind == super::DOUBLE
                && let Some(item) = self.locals[id].index.take()
            {
                let value = self.b.ins().fcvt_from_sint(super::F64, item.one_based);
                self.assign(id, &[], Number(value, super::DOUBLE))?;
            }
            // Vector iteration can repeat a subscript. A floating step can
            // round or clip at its endpoint. Resume before the first store.
            if !matches!(items, Items::Indices { .. }) {
                let value = self.scalar_value(self.locals[id]);
                let (n, valid) = self.whole_number(value);
                self.loop_test(valid, done);
                for &other in &seen {
                    let distinct = self.b.ins().icmp(I::NotEqual, n, other);
                    self.loop_test(distinct, done);
                }
                seen.push(n);
            }
        }
        let zero = self.b.ins().iconst(I64, 0);
        for phase in plan.phases {
            let before = self.b.use_var(self.simd_elements);
            let mut private = Vec::new();
            match phase {
                Phase::Statements(stmts) => {
                    self.block(&stmts, None)?;
                    continue;
                }
                Phase::Counted(common, tails) => {
                    self.statement(&common, None)?;
                    private = tails;
                }
                Phase::For(i, seq, body) => self.for_from(i, seq, &body, zero)?,
                Phase::Varying {
                    row,
                    suffix,
                    common,
                    edges,
                } => {
                    self.varying_rows(row, suffix, &common, edges, done)?;
                }
            }
            // Each packed row of the combined body represents every
            // copy. Private counted tails already count their own pairs.
            let after = self.b.use_var(self.simd_elements);
            let pairs = self.b.ins().isub(after, before);
            let extra = self.b.ins().imul_imm_s(pairs, width - 1);
            self.add_count(self.simd_elements, extra);
            self.block(&private, None)?;
        }
        self.count_one(if width == 4 {
            self.jammed_by_4
        } else {
            self.jammed_by_2
        });
        let next = self.b.ins().iadd_imm_s(k, width);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(done);
        self.locals[outer].index = None;
        self.locals.truncate(real);
        Some(self.b.use_var(position))
    }

    fn varying_rows(
        &mut self,
        row: usize,
        suffix: bool,
        common: &Stmt,
        edges: Vec<(usize, Sequence, Stmt)>,
        resume: super::Block,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let one = self.b.ins().iconst(I64, 1);
        let mut rows = Vec::new();
        let mut span = None;
        let mut endpoint = None;
        for (id, seq, body) in edges {
            let (n, items) = self.sequence(&seq)?;
            if suffix && matches!(seq, Sequence::Seq { by: Some(_), .. }) {
                // Equal requested limits do not imply that stepped ranges
                // visit the same last element. Floating steps can also round
                // differently when calculated from different origins.
                if let Items::Indices {
                    last: Some(last), ..
                } = items
                {
                    if let Some(previous) = endpoint {
                        let aligned = self.b.ins().icmp(I::Equal, previous, last);
                        self.loop_test(aligned, resume);
                    }
                    endpoint = Some(last);
                } else {
                    self.loop_test(zero, resume);
                }
            }
            let (count, stride) = match items {
                Items::Indices { stride, .. } => (n, stride),
                // The endpoint can clip a double step or supply signed
                // zero. Always leave the last position private.
                Items::Steps { .. } => (self.b.ins().iadd_imm_s(n, -1), one),
                Items::Elements(_) => return None,
            };
            span = Some(if let Some((len, step)) = span {
                let shared = self.b.ins().umin(len, count);
                // Opposite directions still share their common endpoint.
                let same = self.b.ins().icmp(I::Equal, stride, step);
                (self.b.ins().select(same, shared, one), step)
            } else {
                (count, stride)
            });
            rows.push((id, n, items, body));
        }
        let len = span?.0;
        let (_, n, items, _) = rows[0];
        let shared = |this: &mut Self| {
            let (start, stop) = if suffix {
                (this.b.ins().isub(n, len), n)
            } else {
                (zero, len)
            };
            if matches!(items, Items::Steps { .. }) {
                this.for_range(start, stop, 1, |e, k| {
                    e.bind_item(row, items, k)?;
                    e.statement(common, None)?;
                    Some(())
                })
            } else {
                this.emit_iterations(row, common, start, stop, items)
            }
        };
        if !suffix {
            shared(self)?;
        }
        for &(id, n, items, ref body) in &rows {
            let (start, stop) = if suffix {
                (zero, self.b.ins().isub(n, len))
            } else {
                (len, n)
            };
            self.for_range(start, stop, 1, |this, k| {
                this.bind_item(id, items, k)?;
                this.statement(body, None)?;
                this.locals[id].index = None;
                Some(())
            })?;
        }
        if suffix {
            shared(self)?;
        }
        for (id, n, items, _) in rows {
            let last = self.b.ins().iadd_imm_s(n, -1);
            self.bind_item(id, items, last)?;
            if let Some(item) = self.locals[id].index.take() {
                self.assign_integer(id, item.one_based)?;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::fits;

    #[test]
    fn code_size_and_host_register_budget_limit_expansion() {
        assert!(fits(128, 14, false));
        assert!(!fits(128, 15, false));
        assert!(fits(128, 15, true));
        assert!(!fits(128, 29, true));
        assert!(!fits(129, 1, true));
    }
}
