//! Combine independent outer iterations of numerical R loops. Earlier copies
//! use private scalar registers. The final copy uses the original R bindings,
//! so the ordinary emitters also handle the last group and all visible locals.
use super::{
    Emitter, Expr, I, I32, I64, InstBuilder, Local, Number, Stmt, UNBOUND, Value, bounds, counted,
    sequence::Items, variable,
};
use crate::ir::{Effects, Fold, Op, Sequence, fixed_sequence, operands, statements};

#[derive(Clone, Copy, PartialEq)]
enum SharedRows {
    Prefix,
    Suffix,
    Overlap,
}

enum Phase<'a> {
    Statements(Vec<Stmt>),
    Align {
        target: Option<usize>,
        step: Induction,
        limits: Vec<(usize, Expr)>,
        prefixes: Vec<Stmt>,
    },
    Counted(Stmt, Vec<Stmt>),
    For(usize, &'a Sequence, Stmt),
    Varying {
        row: usize,
        part: SharedRows,
        can_resume: bool,
        common: Stmt,
        edges: Vec<(usize, Sequence, Stmt)>,
    },
}

// The grouping guards establish distinct row or column indices for all
// copies. Share this proof with the packed inner traversals.
#[derive(Default)]
pub(super) struct Panel {
    indices: u64,
    excluded: Vec<Extent>,
    pub revisit: bool,
}

#[derive(PartialEq)]
pub(super) enum Slice {
    Lane(usize),
    Outside,
}

impl Panel {
    pub(super) fn partition(&self, at: &[Expr]) -> Option<(usize, Slice)> {
        let [_, _] = at else { return None };
        for (axis, x) in at.iter().enumerate() {
            if let Expr::Scalar(i) = x
                && self.indices & (1 << i) != 0
            {
                return Some((axis, Slice::Lane(*i)));
            }
        }
        // Two outside selectors may coincide. They are distinct only
        // from a guarded lane on the same matrix axis.
        if self.excluded.is_empty() {
            return None;
        }
        at.iter().enumerate().find_map(|(axis, x)| {
            self.excluded
                .contains(&extent(x)?)
                .then_some((axis, Slice::Outside))
        })
    }
}

pub(super) struct Plan<'a> {
    counters: Vec<usize>,
    guards: Vec<(&'a Expr, bool)>,
    phases: Vec<(&'a Stmt, Phase<'a>)>,
    nested: Vec<(&'a Stmt, *const Stmt)>,
    partitions: Vec<Partition>,
    excluded: Vec<(Extent, i64)>,
    sweep: Option<(usize, Rows, &'a [Stmt])>,
    varying_limits: Vec<(usize, &'a [Stmt])>,
    slots: usize,
    reduction: bool,
    pub shares_math: bool,
    remainder: Option<Box<Plan<'a>>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Partition {
    Axis {
        rank: usize,
        axis: usize,
        scale: Extent,
        before_scale: i64,
        offset: Option<(Extent, Offset)>,
        shift: i64,
    },
    Block {
        rows: Option<Rows>,
        pitch: Extent,
        before_scale: i64,
        shift: i64,
        interleaved: bool,
    },
}

#[derive(Clone, Copy, PartialEq)]
enum Offset {
    Add,
    Subtract,
    Reverse,
}

#[derive(Clone, Copy, PartialEq)]
struct Rows {
    first: Extent,
    limit: Extent,
    by: Option<Extent>,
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
    fn sequence(seq: &Sequence, builder: &Builder) -> Option<Self> {
        let (first, limit) = match seq {
            Sequence::Count(n) => (Extent::Literal(1), builder.stable_extent(n)?),
            Sequence::Range(a, b) | Sequence::Seq { from: a, to: b, .. } => {
                (builder.stable_extent(a)?, builder.stable_extent(b)?)
            }
            Sequence::Elements(_) => return None,
        };
        Some(Self {
            first,
            limit,
            by: match seq {
                Sequence::Seq {
                    by: Some(Expr::Unary(op, x)),
                    ..
                } if *op == Op::Sub => builder.stable_extent(x),
                Sequence::Seq { by: Some(by), .. } => builder.stable_extent(by),
                _ => Some(Extent::Literal(1)),
            },
            induction: None,
        })
    }

    fn counted(start: &Expr, plan: &counted::Inner, builder: &Builder) -> Option<Self> {
        // A next can skip the trailing exit test of a repeat.
        if !plan.fixed || (plan.after && Effects::inspect(plan.payload).transfer) {
            return None;
        }
        Some(Self {
            first: builder.stable_extent(start)?,
            limit: builder.stable_extent(plan.limit)?,
            by: Some(Extent::Literal(1)),
            induction: Some(Induction::new(plan, builder)?),
        })
    }
}

impl Induction {
    fn new(plan: &counted::Inner, builder: &Builder) -> Option<Self> {
        Some(Self {
            enter: plan.enter,
            amount: builder.stable_extent(plan.amount.0)?,
            subtract: plan.amount.1,
            leading: plan.leading,
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Extent {
    Size(usize, usize, i64),
    Count(usize, i64),
    Literal(i64),
}

pub(super) fn extent(x: &Expr) -> Option<Extent> {
    let (base, shift) = bounds::split_shift(x);
    Some(match base {
        Expr::Size(op, id) => Extent::Size(*id, op.offset(), shift),
        Expr::Scalar(id) => Extent::Count(*id, shift),
        _ => Extent::Literal(bounds::literal(x)?),
    })
}

// A common expression is evaluated at its original row, inside its
// original guards. Report whether it also saves a numerical call.
fn common_value(effects: Effects, x: &Expr) -> Option<bool> {
    let common = |arg| common_value(effects, arg);
    match x {
        Expr::Call(target, args) if target.reorderable => {
            for arg in args {
                common(arg)?;
            }
            Some(true)
        }
        Expr::Unary(_, arg) => common(arg),
        Expr::Binary(_, a, b) => Some(common(a)? | common(b)?),
        _ => effects.invariant(x).then_some(false),
    }
}

struct Builder<'a> {
    fuse: bool,
    outer: usize,
    nested: Vec<(&'a Stmt, *const Stmt)>,
    selectors: [Option<&'a Expr>; 64],
    row_setup: bool,
    effects: Effects,
    // Every access to a writable binding must select the same partition
    // (linear index, row or column, including the same stable offset).
    partitions: [Vec<Partition>; 64],
    // A stable source slice may share storage with the destinations.
    // Resolve its axis after all stores have selected their partition.
    sources: Vec<(usize, Vec<Option<Extent>>)>,
    // A varying range supplies its actual span at the traversal guard.
    block: Option<(usize, Option<Rows>)>,
    defined: u64,
    names: Vec<[usize; 64]>,
    slots: usize,
    work: usize,
    streams: usize,
    peak: usize,
    doubles: u64,
    stores: u64,
    // Stays active under divergent guards even where moving work is unsafe.
    group: Option<Effects>,
    shared: Vec<(&'a Expr, usize)>,
    reuse: bool,
    shared_call: bool,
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
            Extent::Count(id, _) if self.effects.writes(id) || self.defined & (1 << id) != 0 => {
                None
            }
            n => Some(n),
        }
    }

    // Keep the shifts before and after multiplication distinct. A
    // zero-based block number j - 1 selects a different column from j.
    fn axis_term(&self, x: &Expr) -> Option<(Extent, i64)> {
        let column = |e| {
            let (base, shift) = bounds::split_shift(self.selector(e));
            matches!(self.selector(base), Expr::Scalar(k) if *k == self.outer).then_some(shift)
        };
        if let Some(shift) = column(x) {
            return Some((Extent::Literal(1), shift));
        }
        operands(self.selector(x), Op::Mul)?
            .into_iter()
            .find_map(|(a, b)| Some((self.stable_extent(a)?, column(b)?)))
    }

    fn axis_partition(&self, x: &Expr, rank: usize, axis: usize) -> Option<Partition> {
        let (base, shift) = bounds::split_shift(self.selector(x));
        let mut offset = None;
        let (scale, before_scale) = if let Some(term) = self.axis_term(base) {
            term
        } else {
            let Expr::Binary(op, a, b) = base else {
                return None;
            };
            let (term, other, reversed) = if let Some(term) = self.axis_term(a) {
                (term, b, false)
            } else {
                (self.axis_term(b)?, a, true)
            };
            let op = match *op {
                Op::Add => Offset::Add,
                Op::Sub if reversed => Offset::Reverse,
                Op::Sub => Offset::Subtract,
                _ => return None,
            };
            offset = Some((self.stable_extent(other)?, op));
            term
        };
        Some(Partition::Axis {
            rank,
            axis,
            scale,
            before_scale,
            offset,
            shift,
        })
    }

    fn partitions(&self, at: &[Expr]) -> Vec<Partition> {
        let mut keys: Vec<_> = at
            .iter()
            .enumerate()
            .filter_map(|(axis, x)| self.axis_partition(x, at.len(), axis))
            .collect();
        if keys.is_empty()
            && let [x] = at
        {
            keys.extend(self.block_partition(self.selector(x)));
        }
        keys
    }

    fn block_partition(&self, x: &Expr) -> Option<Partition> {
        let (row, rows) = self.block?;
        // Keep the block number's shift separate from a translation of
        // the whole address. Every access must agree on both.
        let (x, shift) = bounds::split_shift(x);
        for (index, offset) in operands(x, Op::Add)? {
            let Some((base, row_shift)) = bounds::shifted(self.selector(index)) else {
                continue;
            };
            let (offset, padding) = bounds::split_shift(self.selector(offset));
            let Some(product) = operands(offset, Op::Mul) else {
                continue;
            };
            for (n, col) in product {
                if let Some(pitch) = self.stable_extent(n)
                    && let Some((id, before_scale)) = bounds::shifted(self.selector(col))
                    && ((base == row && id == self.outer) || (base == self.outer && id == row))
                    && (id != row || rows.is_none_or(|r| r.by.is_some()))
                {
                    return Some(Partition::Block {
                        rows,
                        pitch,
                        before_scale,
                        shift: shift + row_shift + padding,
                        interleaved: id == row,
                    });
                }
            }
        }
        None
    }

    fn access(&mut self, id: usize, at: &[Expr], write: bool) -> Option<()> {
        if write {
            self.streams += self.names.len();
            self.stores |= 1 << id;
            // A row-local setup must still run once per row. Grouping
            // adjacent rows lets their stores share a cache line without
            // moving that setup into the column loop.
            if let [Expr::Scalar(i), Expr::Scalar(j)] = at
                && *i == self.outer
                && self.block.is_some_and(|(inner, _)| inner == *j)
                && self.row_setup
            {
                self.reuse = true;
            }
        } else {
            self.streams += 1;
        }
        if self.effects.writes(id) {
            // A diagonal element belongs to both a row and a column.
            // Keep every partition consistent with all accesses so far.
            let keys = self.partitions(at);
            if !write && keys.is_empty() {
                let source = (
                    id,
                    at.iter().map(|e| self.stable_extent(e)).collect::<Vec<_>>(),
                );
                if source.1.iter().all(Option::is_none) {
                    return None;
                }
                if !self.sources.contains(&source) {
                    self.sources.push(source);
                }
                self.reuse |= self
                    .group
                    .is_some_and(|s| at.iter().all(|e| s.invariant(e)));
                return Some(());
            }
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
            && !matches!(x, Expr::Literal(..) | Expr::Scalar(..) | Expr::Size(..))
            && let Some(call) = common_value(stable, x)
        {
            if lane == 0 {
                let id = self.temporary()?;
                self.shared.push((x, id));
                self.shared_call |= call;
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
            Expr::Size(op, id) => Expr::Size(*op, *id),
            Expr::Scalar(id) => {
                if self.effects.writes(*id) && self.defined & (1 << id) == 0 {
                    return None;
                }
                Expr::Scalar(self.names[lane][*id])
            }
            Expr::Element(id, at) => {
                let indices = args(at)?;
                self.access(*id, at, false)?;
                // Guarded copies can reuse a cache line without hoisting
                // a load. The whole subscript must agree across copies.
                self.reuse |= self.group.is_some_and(|s| s.invariant(x));
                Expr::Element(*id, indices)
            }
            Expr::Unary(op, a) => {
                let eager = share.filter(|_| !op.predicate());
                Expr::Unary(*op, Box::new(self.expr(a, lane, eager)?))
            }
            Expr::Binary(op, a, b) => {
                let eager = share.filter(|_| !op.lazy());
                // Keep the inline product available to the sum emitter.
                // Sharing its factors preserves a single rounding point.
                let contract = self.fuse && matches!(op, Op::Add | Op::Sub);
                let mut operand = |arg: &'a Expr, contract: bool| {
                    if contract && let Expr::Binary(Op::Mul, x, y) = arg {
                        self.work += 1;
                        return Some(Expr::Binary(
                            Op::Mul,
                            Box::new(self.expr(x, lane, eager)?),
                            Box::new(self.expr(y, lane, eager)?),
                        ));
                    }
                    self.expr(arg, lane, eager)
                };
                let left = contract && !crate::ir::multiply(b);
                Expr::Binary(
                    *op,
                    Box::new(operand(a, left)?),
                    Box::new(operand(b, contract)?),
                )
            }
            Expr::Call(target, xs) if target.reorderable => {
                // Repeating a scalar library call for each column costs
                // more than sharing its operands saves. A packed square
                // uses the existing multiply path.
                // A shared expression is emitted only for lane zero.
                if lane != 0 && self.group.is_some() && crate::ir::square(target, xs).is_none() {
                    return None;
                }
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

    fn fixed_rows(&mut self, id: usize, seq: &Sequence, inner: &'a Stmt) -> Option<Vec<Stmt>> {
        // A previous traversal may have given each copy its own counter.
        // This traversal binds a single shared counter for the entire group.
        for names in &mut self.names {
            names[id] = id;
        }
        self.defined |= 1 << id;
        let before = self.defined;
        let rows = self.assignments(statements(inner), Some(self.effects.without_counter(id)))?;
        // A transfer can bypass every assignment after it. Only bindings
        // defined on entry are guaranteed to exist when the loop exits.
        if seq.can_be_empty() || Effects::inspect(statements(inner)).transfer {
            self.defined = before;
        }
        Some(rows)
    }

    fn assignments(&mut self, body: &'a [Stmt], common: Option<Effects>) -> Option<Vec<Stmt>> {
        let mut result = Vec::new();
        let enclosing = self.group;
        self.group = common.or(enclosing);
        let mut stable = common;
        let setup = self.selectors;
        // Setup selectors that survived the loop's write check can
        // supply a block offset to a row-local index. They can still
        // differ between columns, so only the index proof uses them.
        let mut index_inputs = self.effects.without_counter(self.outer);
        if let Some((row, _)) = self.block {
            index_inputs = index_inputs.without_counter(row);
            for (id, source) in setup.iter().enumerate() {
                if source.is_some() {
                    index_inputs = index_inputs.without_counter(id);
                }
            }
        }
        for stmt in body {
            // A guard and its arms see the incoming row locals. At the
            // join, invalidate every binding that either arm can change.
            let incoming = stable;
            if !matches!(stmt, Stmt::Set(..)) {
                self.selectors = setup;
                stable = stable.map(|s| s.after(stmt));
            }
            if let Stmt::While(test, inner) = stmt {
                // A row-local assignment can seed a deeper counted
                // traversal. Its start and exit must agree in every copy.
                let enclosing = stable?;
                let plan = counted::inner(test.as_ref(), inner, enclosing)?;
                if !plan.fixed || incoming?.writes(plan.id) || self.names[0][plan.id] == plan.id {
                    return None;
                }
                let saved = std::mem::replace(&mut self.effects, enclosing);
                let (rows, exits) = self.counted(plan, test.is_none())?;
                self.effects = saved;
                if let Stmt::While(_, body) = &rows {
                    self.nested.push((stmt, &**body));
                }
                result.push(rows);
                result.extend(exits);
                continue;
            }
            if let Stmt::Block(block) = stmt {
                result.extend(self.assignments(block, incoming)?);
                continue;
            }
            if matches!(stmt, Stmt::Next | Stmt::Break) {
                // Only aligned rows under a common guard may transfer
                // together. Divergent guards and private edges pass None.
                common?;
                result.push(stmt.clone());
                continue;
            }
            if let Stmt::For(id, seq, inner) = stmt {
                let enclosing = stable?;
                // A nested traversal can be skipped by a branch, an
                // empty enclosing loop or a transfer. Only an unconditional
                // phase can replace private counters with one shared value.
                if self.names[0][*id] != *id || !fixed_sequence(seq, enclosing) {
                    return None;
                }
                let saved = std::mem::replace(&mut self.effects, enclosing);
                let rows = self.fixed_rows(*id, seq, inner)?;
                self.effects = saved;
                let body = Box::new(Stmt::Block(rows));
                self.nested.push((stmt, &*body));
                result.push(Stmt::For(*id, seq.clone(), body));
                continue;
            }
            if let Stmt::If(test, yes, no) = stmt
                && let Some(call) = incoming.and_then(|s| common_value(s, test))
            {
                self.reuse |= !matches!(test, Expr::Literal(..));
                self.shared_call |= call;
                // The same rows execute in every copy. Keep any shared
                // expressions inside the branch that actually uses them.
                let before = self.defined;
                let yes = self.assignments(statements(yes), incoming)?;
                let after_yes = std::mem::replace(&mut self.defined, before);
                let no = match no {
                    Some(no) => Some(Box::new(Stmt::Block(
                        self.assignments(statements(no), incoming)?,
                    ))),
                    None => None,
                };
                self.defined &= after_yes;
                self.work += 1;
                result.push(Stmt::If(test.clone(), Box::new(Stmt::Block(yes)), no));
                continue;
            }
            if let Stmt::If(test, yes, no) = stmt {
                // Test the incoming bindings before either arm changes
                // them. A private local needs a seed or a value in both arms.
                let width = self.names.len();
                let tests = (0..width)
                    .map(|lane| self.expr(test, lane, None))
                    .collect::<Option<Vec<_>>>()?;
                let defined = self.defined;
                let before = self.streams;
                let yes = self.assignments(statements(yes), None)?;
                let assigned = std::mem::replace(&mut self.defined, defined);
                let taken = std::mem::replace(&mut self.streams, before);
                let no = match no {
                    Some(no) => self.assignments(statements(no), None)?,
                    None => vec![],
                };
                self.streams = self.streams.max(taken);
                if self.defined != assigned {
                    return None;
                }
                for (lane, condition) in tests.into_iter().enumerate() {
                    let branch = |body: &[Stmt]| {
                        Box::new(Stmt::Block(
                            body.iter().skip(lane).step_by(width).cloned().collect(),
                        ))
                    };
                    result.push(Stmt::If(
                        condition,
                        branch(&yes),
                        (!no.is_empty()).then(|| branch(&no)),
                    ));
                }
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
                // A flat index saved in a local is valid only on this
                // straight-line path through the current row. A leading
                // counted step advances the row itself.
                if let Some((row, _)) = self.block
                    && *id != row
                {
                    self.selectors[*id] = index_inputs.invariant(rhs).then_some(rhs);
                }
                stable = stable.map(|s| {
                    if common_value(s, rhs).is_some() {
                        s.without_counter(*id)
                    } else {
                        s.with_counter(*id)
                    }
                });
            } else {
                self.access(*id, at, true)?;
            }
            for (lane, (indices, value)) in copies.into_iter().enumerate() {
                result.push(Stmt::Set(self.names[lane][*id], indices, value));
            }
        }
        self.selectors = setup;
        self.group = enclosing;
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

    // A counted traversal starting at a different row in each column
    // can reach the common rows using the original private body.
    fn align(&mut self, plan: &counted::Inner<'a>, shared_start: bool) -> Option<Phase<'a>> {
        if self.defined & (1 << plan.id) == 0 {
            return None;
        }
        let width = self.names.len();
        let mut limits = Vec::new();
        for lane in 0..width {
            let id = self.names[lane][plan.id];
            limits.push((id, self.expr(plan.limit, lane, None)?));
        }
        let mut prefixes = Vec::new();
        let mut target = None;
        if !shared_start {
            let first = self.temporary()?;
            target = Some(first);
            let before = self.defined;
            let rows = self.assignments(plan.body, None)?;
            self.defined = before;
            self.peak = self.peak.max(self.streams);
            self.streams = 0;
            for (lane, &(id, _)) in limits.iter().enumerate() {
                let more = Expr::Binary(
                    Op::Ne,
                    Box::new(Expr::Scalar(id)),
                    Box::new(Expr::Scalar(first)),
                );
                let body = rows.iter().skip(lane).step_by(width).cloned().collect();
                prefixes.push(Stmt::While(Some(more), Box::new(Stmt::Block(body))));
            }
        }
        Some(Phase::Align {
            target,
            step: Induction::new(plan, self)?,
            limits,
            prefixes,
        })
    }

    fn counted(&mut self, plan: counted::Inner<'a>, repeat: bool) -> Option<(Stmt, Vec<Stmt>)> {
        let id = plan.id;
        let counters: Vec<_> = self
            .names
            .iter_mut()
            .map(|names| std::mem::replace(&mut names[id], id))
            .collect();
        let before = self.defined;
        let mut rows = self.assignments(plan.payload, Some(self.effects.without_counter(id)))?;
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
                let op = if repeat { Op::OrElse } else { Op::AndThen };
                condition = Expr::Binary(op, Box::new(condition), Box::new(test));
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
        // A later branch may overwrite only some counters. Seed every
        // private binding with the exit value, including on a zero-trip loop.
        for (names, counter) in self.names.iter_mut().zip(counters) {
            names[id] = counter;
            if counter != id {
                loops.push(Stmt::Set(counter, vec![], Expr::Scalar(id)));
            }
        }
        if !plan.fixed {
            // A lane which never executes cannot supply the visible value
            // of a conditional assignment made by an earlier lane.
            if !plan.after && self.defined != before {
                return None;
            }
            self.peak = self.peak.max(self.streams);
            self.streams = 0;
            let rest = self.assignments(plan.body, None)?;
            for lane in 0..width {
                let test = self.expr(plan.condition, lane, None)?;
                let enter = if repeat {
                    Expr::Unary(Op::Not, Box::new(test))
                } else {
                    test
                };
                let body = rest.iter().skip(lane).step_by(width).cloned().collect();
                loops.push(Stmt::While(Some(enter), Box::new(Stmt::Block(body))));
            }
        }
        // A post-tested repeat completes its first body before testing
        // the limit unless a break or next bypasses an assignment.
        if !plan.after || Effects::inspect(plan.payload).transfer {
            self.defined = before;
        }
        Some((common, loops))
    }

    fn build(mut self, body: &'a [Stmt]) -> Option<(Plan<'a>, usize)> {
        let slots = self.slots;
        self.private(self.outer)?;
        let mut phases = Vec::new();
        let mut can_resume = true;
        let mut shares_math = false;
        let mut reduction = false;
        let mut sweep = None;
        let mut varying_limits = Vec::new();
        let mut pending: Vec<_> = body.iter().rev().collect();
        let mut guards = Vec::new();
        while let Some(stmt) = pending.pop() {
            // Braces introduce no scope in R. A stable guard enclosing
            // a traversal can use the same phases and setup bindings as
            // the unconditional loop. Leave the other path to R's native
            // loop order, before inspecting any guarded bounds.
            if let Stmt::Block(block) = stmt {
                pending.extend(block.iter().rev());
                continue;
            }
            if can_resume
                && let Stmt::If(test, yes, no) = stmt
                && self.effects.invariant(test)
            {
                let yes = statements(yes);
                let no = no.as_deref().map_or(&[][..], statements);
                let take = Effects::inspect(yes).nested;
                if take != Effects::inspect(no).nested {
                    guards.push((test, take));
                    pending.extend(if take { yes } else { no }.iter().rev());
                    continue;
                }
            }
            let setup = self.selectors;
            let outer = self.effects;
            // A selector may depend only on the column and stable inputs.
            // Invalidate it before a loop that can change it on any row.
            if matches!(stmt, Stmt::For(..) | Stmt::While(..) | Stmt::If(..)) {
                let changes = Effects::inspect(std::slice::from_ref(stmt));
                for (id, selector) in self.selectors.iter_mut().enumerate().take(slots) {
                    if changes.writes(id) {
                        *selector = None;
                    } else if selector.is_some_and(|x| outer.invariant(x)) {
                        // Stable setup values can supply either endpoint.
                        // Pre-loop guards use their source via stable_extent.
                        self.effects = self.effects.without_counter(id);
                    }
                }
            }
            self.streams = 0;
            self.stores = 0;
            self.shared_call = false;
            let mut payload = None;
            let phase = match stmt {
                Stmt::For(id, seq, inner) => {
                    let fixed = |x| self.effects.invariant(x);
                    if fixed_sequence(seq, self.effects) {
                        self.reuse |= matches!(seq, Sequence::Elements(_));
                        self.block = Rows::sequence(seq, &self).map(|rows| (*id, Some(rows)));
                        payload = Some(statements(inner));
                        let rows = self.fixed_rows(*id, seq, inner)?;
                        Phase::For(*id, seq, Stmt::Block(rows))
                    } else {
                        let part = match seq {
                            Sequence::Count(_) => SharedRows::Prefix,
                            Sequence::Seq {
                                from,
                                by: Some(step),
                                ..
                            } if fixed(from) && fixed(step) => SharedRows::Prefix,
                            Sequence::Seq {
                                to, by: Some(step), ..
                            } if can_resume && fixed(to) && fixed(step) => SharedRows::Suffix,
                            Sequence::Range(a, b)
                            | Sequence::Seq {
                                from: a,
                                to: b,
                                by: None,
                                ..
                            } if fixed(a) || fixed(b) => {
                                if fixed(b) {
                                    SharedRows::Suffix
                                } else {
                                    SharedRows::Prefix
                                }
                            }
                            Sequence::Range(..) | Sequence::Seq { .. } if can_resume => {
                                SharedRows::Overlap
                            }
                            _ => return None,
                        };
                        let sequences = (0..self.names.len())
                            .map(|lane| self.sequence(seq, lane))
                            .collect::<Option<Vec<_>>>()?;
                        self.block = can_resume.then_some((*id, None));
                        // Each lane needs a fresh common counter even after
                        // earlier loops with the same R variable.
                        for names in &mut self.names {
                            names[*id] = *id;
                        }
                        self.defined |= 1 << id;
                        let entered = self.defined;
                        let common = Stmt::Block(self.assignments(
                            statements(inner),
                            Some(self.effects.without_counter(*id)),
                        )?);
                        // A skipped copy must not hide the last write of
                        // a preceding lane to an unseeded scalar.
                        if seq.can_be_empty() && self.defined != entered && !can_resume {
                            return None;
                        }
                        self.private(*id)?;
                        let width = self.names.len();
                        let mut edges = Vec::new();
                        self.peak = self.peak.max(self.streams);
                        self.streams = 0;
                        let before = self.work;
                        let rows = self.assignments(statements(inner), None)?;
                        if part == SharedRows::Overlap {
                            self.work += self.work - before;
                        }
                        for (lane, seq) in sequences.into_iter().enumerate() {
                            let body = rows.iter().skip(lane).step_by(width).cloned().collect();
                            edges.push((self.names[lane][*id], seq, Stmt::Block(body)));
                        }
                        if !can_resume {
                            varying_limits.push((*id, statements(inner)));
                        }
                        Phase::Varying {
                            row: *id,
                            part,
                            can_resume,
                            common,
                            edges,
                        }
                    }
                }
                Stmt::While(test, inner) => {
                    let plan = counted::inner(test.as_ref(), inner, self.effects)?;
                    // Only an unchanged setup assignment proves the same
                    // start for every copy. A skipped write proves nothing.
                    let shared_start = setup[plan.id].is_some_and(|x| self.effects.invariant(x));
                    if !shared_start
                        || (can_resume && !plan.fixed && Induction::new(&plan, &self).is_some())
                    {
                        if !can_resume {
                            return None;
                        }
                        self.block = Some((plan.id, None));
                        phases.push((stmt, self.align(&plan, shared_start)?));
                    } else {
                        self.block = setup[plan.id]
                            .and_then(|x| Rows::counted(x, &plan, &self))
                            .map(|rows| (plan.id, Some(rows)));
                    }
                    payload = Some(plan.payload);
                    if !plan.fixed {
                        varying_limits.push((plan.id, plan.payload));
                    }
                    let (rows, exits) = self.counted(plan, test.is_none())?;
                    Phase::Counted(rows, exits)
                }
                _ => {
                    let stmts = std::slice::from_ref(stmt);
                    // Keep an enclosing R test around the grouped body. In
                    // particular, no sequence or promise inside a skipped
                    // branch may be evaluated by the grouping checks.
                    let effects = Effects::inspect(stmts);
                    let guard = (effects.nested && !effects.transfer).then_some(self.effects);
                    Phase::Statements(self.assignments(stmts, guard)?)
                }
            };
            // A separate sum per column breaks the carry chain even
            // when the columns share no input. The normal privacy and
            // partition proofs still apply to the entire outer body.
            if payload.is_some_and(|body| {
                let Some((row, _)) = self.block else {
                    return false;
                };
                let effects = Effects::inspect(body).with_counter(row);
                let statements: Vec<_> = body.iter().collect();
                (0..body.len()).any(|i| {
                    Fold::chain(&statements[i..])
                        .is_some_and(|f| f.at.iter().all(|x| effects.invariant(x)))
                })
            }) {
                reduction = true;
                // The accumulator stays live instead of being reloaded.
                self.work = self.work.saturating_sub(self.names.len());
            }
            phases.push((stmt, phase));
            // A single sweep, possibly preceded by scalar setup. A
            // reduction followed by an update has different reuse.
            sweep = match (self.block, payload) {
                (Some((id, Some(rows))), Some(body))
                    if cfg!(target_arch = "x86_64") && can_resume =>
                {
                    Some((id, rows, body))
                }
                _ => None,
            };
            self.effects = outer;
            self.block = None;
            // Only private scalar setup may be repeated when a dynamic
            // suffix proof transfers control to the ordinary outer loop.
            can_resume &= matches!(stmt, Stmt::Set(_, at, _) if at.is_empty());
            if let Stmt::Set(id, at, rhs) = stmt
                && at.is_empty()
            {
                self.row_setup = true;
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
            shares_math |= self.shared_call;
            self.peak = self.peak.max(self.streams);
        }
        if (!self.reuse && !reduction)
            || !fits(
                self.work,
                self.peak + self.slots - slots,
                cfg!(target_arch = "aarch64"),
            )
        {
            return None;
        }
        let mut excluded = vec![];
        for (id, source) in self.sources {
            let &Partition::Axis {
                rank,
                axis,
                scale: Extent::Literal(1),
                before_scale,
                offset: None,
                shift,
            } = self.partitions[id].first()?
            else {
                return None;
            };
            if source.len() != rank {
                return None;
            }
            excluded.push((source[axis]?, before_scale + shift));
        }
        let plan = Plan {
            excluded,
            counters: self.names.iter().map(|names| names[self.outer]).collect(),
            guards,
            phases,
            nested: self.nested,
            sweep,
            varying_limits,
            partitions: self
                .partitions
                .into_iter()
                .filter_map(|keys| keys.into_iter().next())
                .collect(),
            slots: self.slots,
            reduction,
            shares_math,
            remainder: None,
        };
        Some((plan, self.work))
    }
}

// Reserve room for addressing, validity checks and interrupt polling.
// AArch64 has 32 vector registers and baseline x86-64 has 16. Estimate
// pressure from the expanded body's streams and private scalar registers.
const MAX_WORK: usize = 128;
// Eight full iterations of the four-way unrolled packed loop.
const MIN_PACKED_ROWS: i64 = 8 * 4 * 2;
fn fits(work: usize, live: usize, arm64: bool) -> bool {
    work <= MAX_WORK && live <= crate::ir::cost::registers(arm64)
}

impl Emitter<'_, '_> {
    pub(super) fn jam_plan<'a>(&self, id: usize, body: &'a [Stmt]) -> Option<Plan<'a>> {
        if self.checked_path
            || self.prefer_indexed()
            || self.counts.is_some()
            || self.locals.len() != self.initial_slots.len()
        {
            return None;
        }
        let body = match body {
            [one] => statements(one),
            _ => body,
        };
        let effects = Effects::inspect(body);
        if !effects.nested || effects.writes(id) {
            return None;
        }
        let build = |width| {
            let builder = Builder {
                fuse: self.arithmetic.fuse(),
                outer: id,
                nested: Vec::new(),
                selectors: [None; 64],
                row_setup: false,
                effects: effects.with_counter(id),
                defined: 0,
                sources: vec![],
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
                stores: 0,
                group: None,
                shared: Vec::new(),
                reuse: false,
                shared_call: false,
            };
            builder.build(body)
        };
        let Some((mut plan, mut work)) = build(4) else {
            return Some(build(2)?.0);
        };
        // Two leftover outputs can still carry independent sums.
        if (plan.shares_math || plan.reduction)
            && let Some((pair, extra)) = build(2)
            && work + extra <= MAX_WORK
        {
            work += extra;
            plan.remainder = Some(Box::new(pair));
        }
        // On larger register files a short reduction can stream eight
        // independent columns. A second traversal (e.g. an update using
        // the sums) or more live inputs exhausts the same expansion budget.
        if cfg!(target_arch = "aarch64")
            && plan.reduction
            && let Some((mut wide, extra)) = build(8)
            && work + extra <= MAX_WORK
        {
            wide.remainder = Some(Box::new(plan));
            return Some(wide);
        }
        Some(plan)
    }

    // Inspect the prepared value without marking a promise as read.
    // A failed proof leaves the ordinary loop to evaluate its subscript.
    pub(super) fn extent_value(&mut self, n: Extent, resume: super::Block) -> Value {
        let (value, shift) = match n {
            Extent::Size(id, dim, shift) => (self.dim(id, dim), shift),
            Extent::Literal(n) => return self.b.ins().iconst(I64, n),
            Extent::Count(id, shift) => {
                let local = self.locals[id];
                let value = if let Some(index) = local.index {
                    index.one_based
                } else {
                    let v = self.scalar_value(local);
                    let (whole, valid) = self.whole_number(v);
                    self.loop_test(valid, resume);
                    whole
                };
                (value, shift)
            }
        };
        if shift == 0 {
            return value;
        }
        // A padded pitch such as length(x) + 1L must also fit R's integer range.
        let shifted = self.b.ins().iadd_imm_s(value, shift);
        let magnitude = self.b.ins().iabs(shifted);
        let fits = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, magnitude, i32::MAX as i64);
        self.loop_test(fits, resume);
        shifted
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
            Local::new(self.b, 0, Number::fixed(empty, UNBOUND), clean)
        });

        let count = self.b.ins().isub(len, start);
        let (_, end) = self.full_groups(start, count, width);
        let position = variable(self.b, start);
        let (top, done) = self.start_loop();
        let k = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, k, end);
        self.loop_test(more, done);
        for (test, take) in plan.guards {
            let condition = self.condition(test)?;
            let selected = if take {
                condition
            } else {
                self.b.ins().icmp_imm_s(I::Equal, condition, 0)
            };
            self.loop_test(selected, done);
        }
        let mut pitches = Vec::new();
        let mut varying_blocks = None;
        for partition in plan.partitions {
            match partition {
                Partition::Axis { scale, offset, .. } => {
                    if let Some((n, _)) = offset {
                        self.extent_value(n, done);
                    }
                    let stride = self.extent_value(scale, done);
                    self.loop_test(stride, done);
                }
                Partition::Block {
                    rows,
                    pitch,
                    interleaved,
                    ..
                } => {
                    let step = self.extent_value(pitch, done);
                    if let Some(rows) = rows {
                        let distance = self.row_distance(rows, done);
                        if interleaved {
                            self.extent_value(rows.by?, done);
                        } else {
                            let apart = self.b.ins().icmp(I::SignedGreaterThan, step, distance);
                            self.loop_test(apart, done);
                        }
                    } else {
                        let blocks = varying_blocks.get_or_insert_with(Vec::new);
                        if !interleaved {
                            blocks.push(step);
                        }
                    }
                    if interleaved {
                        self.loop_test(step, done);
                        pitches.push(step);
                    }
                }
            }
        }
        // Check every copy before any store. An overlap resumes the
        // original loop at this group, including a non-monotone sequence.
        let excluded: Vec<_> = plan
            .excluded
            .iter()
            .map(|&(source, shift)| {
                let value = self.extent_value(source, done);
                self.b.ins().iadd_imm_s(value, -shift)
            })
            .collect();
        let mut seen = Vec::new();
        for (lane, &id) in plan.counters.iter().enumerate() {
            let index = self.b.ins().iadd_imm_s(k, lane as i64);
            self.bind_item(id, items, index)?;
            if self.locals[outer].kind == super::DOUBLE
                && let Some(item) = self.locals[id].index.take()
            {
                let value = self.b.ins().fcvt_from_sint(super::F64, item.one_based);
                self.assign(id, &[], Number::fixed(value, super::DOUBLE))?;
            }
            // Vector iteration can repeat a subscript. A floating step can
            // round or clip at its endpoint. Resume before the first store.
            if !matches!(items, Items::Indices { .. })
                || !pitches.is_empty()
                || !excluded.is_empty()
            {
                let n = self.extent_value(Extent::Count(id, 0), done);
                for &source in &excluded {
                    let separate = self.b.ins().icmp(I::NotEqual, n, source);
                    self.loop_test(separate, done);
                }
                for &other in &seen {
                    let distinct = self.b.ins().icmp(I::NotEqual, n, other);
                    self.loop_test(distinct, done);
                    // For y[(i-1)*pitch+j], different j must address
                    // distinct positions modulo the physical pitch.
                    for &pitch in &pitches {
                        let difference = self.b.ins().isub(n, other);
                        let residue = self.b.ins().srem(difference, pitch);
                        self.loop_test(residue, done);
                    }
                }
                seen.push(n);
            }
        }
        // Different counted exits require a scalar test. A varying for
        // after other work cannot resume once we know the overlap. Keep
        // an available packed traversal in both cases.
        if plan
            .varying_limits
            .iter()
            .any(|&(row, body)| self.independent(row, body).is_some())
        {
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            self.locals[outer].index = None;
            self.locals.truncate(real);
            return Some(start);
        }
        // On x86-64 a long, inexpensive contiguous sweep runs faster
        // on one stream at a time.
        if let Some((row, rows, body)) = plan.sweep
            && rows.by == Some(Extent::Literal(1))
            && rows
                .induction
                .is_none_or(|step| step.amount == Extent::Literal(1))
            && self
                .independent(row, body)
                .is_some_and(|p| p.cheap_contiguous())
        {
            let span = self.row_distance(rows, done);
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThan, span, MIN_PACKED_ROWS - 1);
            self.loop_test(short, done);
        }
        let zero = self.b.ins().iconst(I64, 0);
        self.panel.indices = plan.counters.iter().fold(0u64, |mask, id| mask | (1 << id));
        // The guard excludes the source from each counter plus its shift.
        // Only an unshifted comparison proves separation from a bare counter.
        self.panel.excluded = plan
            .excluded
            .into_iter()
            .filter_map(|(source, shift)| (shift == 0).then_some(source))
            .collect();
        // Loops inside a shared branch or a deeper nest are copied into
        // the group. Keep each one's own estimate through that copy.
        let original = self.visits.len();
        for (source, copy) in plan.nested {
            if let Some(n) = self.visits_for(source) {
                self.visits.push((copy, n.div_ceil(width as u64)));
            }
        }
        for (source, phase) in plan.phases {
            let traversal = matches!(
                phase,
                Phase::For(..) | Phase::Counted(..) | Phase::Varying { .. }
            );
            // The combined body already includes each lane's operations.
            // It executes once per group, including for counted copies.
            let parent = self.single_span;
            if traversal && !self.visits.is_empty() {
                self.single_span = self.visits_for(source).map(|n| n.div_ceil(width as u64));
            }
            let before = self.b.use_var(self.simd_elements);
            let mut private = Vec::new();
            match phase {
                Phase::Statements(stmts) => {
                    self.block(&stmts, None)?;
                }
                Phase::Align {
                    target,
                    step,
                    limits,
                    prefixes,
                } => {
                    if target.is_none() && varying_blocks.is_none() {
                        continue;
                    }
                    // Prove that every copy enters and can reach the
                    // furthest starting row before writing any output.
                    let mut delta = self.extent_value(step.amount, done);
                    if step.subtract {
                        delta = self.b.ins().ineg(delta);
                    }
                    let direction = match step.enter {
                        I::SignedLessThan | I::SignedLessThanOrEqual => I::SignedGreaterThan,
                        I::NotEqual => I::NotEqual,
                        _ => I::SignedLessThan,
                    };
                    let valid = self.b.ins().icmp_imm_s(direction, delta, 0);
                    self.loop_test(valid, done);
                    let up = self.b.ins().icmp_imm_s(I::SignedGreaterThan, delta, 0);
                    let mut furthest = None;
                    let mut intersection = None;
                    let mut bounds = None;
                    for (id, bound) in &limits {
                        let n = self.extent_value(Extent::Count(*id, 0), done);
                        let (limit, exact) = self.counter_value(bound)?;
                        if let Some(valid) = exact {
                            self.loop_test(valid, done);
                        }
                        let active = self.b.ins().icmp(step.enter, n, limit);
                        self.loop_test(active, done);
                        self.check_counter_zero(*id, done);
                        // Use the original comparison and step to find
                        // each last reachable counter, including != exits.
                        let steps = self.counted_steps(step.enter, n, limit, delta, done);
                        let offset = self.b.ins().imul(steps, delta);
                        let last = self.b.ins().iadd(n, offset);
                        if varying_blocks.is_some() {
                            self.include_rows(&mut bounds, n, last);
                        }
                        intersection = Some(if let Some(end) = intersection {
                            let low = self.b.ins().smin(end, last);
                            let high = self.b.ins().smax(end, last);
                            self.b.ins().select(up, low, high)
                        } else {
                            last
                        });
                        furthest = Some(if let Some(prev) = furthest {
                            let diff = self.b.ins().isub(n, prev);
                            let rem = self.b.ins().srem(diff, delta);
                            let aligned = self.b.ins().icmp_imm_s(I::Equal, rem, 0);
                            self.loop_test(aligned, done);
                            let high = self.b.ins().smax(prev, n);
                            let low = self.b.ins().smin(prev, n);
                            self.b.ins().select(up, high, low)
                        } else {
                            n
                        });
                    }
                    if let Some(pitches) = varying_blocks.take() {
                        self.check_pitches(&pitches, bounds?, done);
                    }
                    let forward =
                        self.b
                            .ins()
                            .icmp(I::SignedLessThanOrEqual, furthest?, intersection?);
                    let reverse =
                        self.b
                            .ins()
                            .icmp(I::SignedGreaterThanOrEqual, furthest?, intersection?);
                    let overlap = self.b.ins().select(up, forward, reverse);
                    self.loop_test(overlap, done);
                    if let Some(target) = target {
                        self.assign_integer(target, furthest?)?;
                        self.block(&prefixes, None)?;
                    }
                    continue;
                }
                Phase::Counted(common, tails) => {
                    self.statement(&common, None)?;
                    private = tails;
                }
                Phase::For(i, seq, body) => self.for_from(i, seq, &body, zero)?,
                Phase::Varying {
                    row,
                    part,
                    can_resume,
                    common,
                    edges,
                } => {
                    self.varying_rows(
                        row,
                        part,
                        &common,
                        edges,
                        varying_blocks.take(),
                        can_resume.then_some(done),
                    )?;
                }
            }
            // Each packed row of the combined body represents every
            // copy. Private counted tails already count their own pairs.
            let after = self.b.use_var(self.simd_elements);
            let pairs = self.b.ins().isub(after, before);
            let extra = self.b.ins().imul_imm_s(pairs, width - 1);
            self.add_count(self.simd_elements, extra);
            self.block(&private, None)?;
            self.single_span = parent;
            self.panel.revisit |= traversal;
        }
        self.visits.truncate(original);
        self.panel = Panel::default();
        self.count_one(match width {
            8 => self.jammed_by_8,
            4 => self.jammed_by_4,
            _ => self.jammed_by_2,
        });
        let next = self.b.ins().iadd_imm_s(k, width);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(done);
        self.locals[outer].index = None;
        self.locals.truncate(real);
        let tail = self.b.use_var(position);
        if let Some(smaller) = plan.remainder {
            // Only normal remainders can use the smaller group. A rejected proof
            // must restore the original traversal at the rejected group.
            let complete = self.b.ins().icmp(I::Equal, tail, end);
            let stop = self.b.ins().select(complete, len, tail);
            return self.jam_prefix(*smaller, items, tail, stop);
        }
        Some(tail)
    }

    // A flat block must separate the full span across all copies,
    // including private prefixes and tails. A leading counted step
    // shifts every interval equally and preserves this distance.
    fn include_rows(&mut self, bounds: &mut Option<(Value, Value)>, start: Value, end: Value) {
        let lo = self.b.ins().smin(start, end);
        let hi = self.b.ins().smax(start, end);
        *bounds = Some(if let Some((low, high)) = *bounds {
            (self.b.ins().smin(low, lo), self.b.ins().smax(high, hi))
        } else {
            (lo, hi)
        });
    }

    fn check_pitches(&mut self, pitches: &[Value], (lo, hi): (Value, Value), resume: super::Block) {
        let distance = self.b.ins().isub(hi, lo);
        for &pitch in pitches {
            let apart = self.b.ins().icmp(I::SignedGreaterThan, pitch, distance);
            self.loop_test(apart, resume);
        }
    }

    fn varying_rows(
        &mut self,
        row: usize,
        part: SharedRows,
        common: &Stmt,
        edges: Vec<(usize, Sequence, Stmt)>,
        blocks: Option<Vec<Value>>,
        resume: Option<super::Block>,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let one = self.b.ins().iconst(I64, 1);
        let mut rows = Vec::new();
        let mut span = None;
        let mut endpoint = None;
        let mut bounds = None;
        for (id, seq, body) in edges {
            let (n, items) = self.sequence(&seq)?;
            if seq.can_be_empty()
                && let Some(resume) = resume
            {
                self.loop_test(n, resume);
            }
            if blocks.is_some() {
                let (start, end) = match items {
                    Items::Indices { first, last, .. } => (first, last.unwrap_or(n)),
                    Items::Steps { from, to, by, .. } => {
                        let (first, a) = self.whole_number(from);
                        let (last, b) = self.whole_number(to);
                        let (_, c) = self.whole_number(by);
                        for valid in [a, b, c] {
                            self.loop_test(valid, resume?);
                        }
                        (first, last)
                    }
                    Items::Elements(_) => return None,
                };
                self.include_rows(&mut bounds, start, end);
            }
            if part == SharedRows::Suffix && matches!(seq, Sequence::Seq { by: Some(_), .. }) {
                // Equal requested limits do not imply that stepped ranges
                // visit the same last element. Floating steps can also round
                // differently when calculated from different origins.
                if let Items::Indices {
                    last: Some(last), ..
                } = items
                {
                    if let Some(previous) = endpoint {
                        let aligned = self.b.ins().icmp(I::Equal, previous, last);
                        self.loop_test(aligned, resume?);
                    }
                    endpoint = Some(last);
                } else {
                    self.loop_test(zero, resume?);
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
            rows.push((id, n, items, body, zero));
        }
        if let Some(blocks) = blocks {
            self.check_pitches(&blocks, bounds?, resume?);
        }
        let (_, n, items, _, _) = rows[0];
        let mut len = span?.0;
        if part == SharedRows::Overlap {
            let resume = resume?;
            // Express every interval in positions relative to the first
            // sequence. The intersection must be nonempty and on the same
            // integer progression before any private prefix can run.
            let mut lo = zero;
            let mut hi = n;
            if let Items::Indices {
                first: origin,
                stride: step,
                ..
            } = items
            {
                for (_, count, source, _, offset) in &mut rows {
                    let Items::Indices { first, stride, .. } = *source else {
                        self.loop_test(zero, resume);
                        continue;
                    };
                    let same = self.b.ins().icmp(I::Equal, step, stride);
                    self.loop_test(same, resume);
                    let d = self.b.ins().isub(first, origin);
                    *offset = self.b.ins().sdiv(d, step);
                    let aligned = self.b.ins().imul(*offset, step);
                    let exact = self.b.ins().icmp(I::Equal, aligned, d);
                    self.loop_test(exact, resume);
                    lo = self.b.ins().smax(lo, *offset);
                    let end = self.b.ins().iadd(*offset, *count);
                    hi = self.b.ins().smin(hi, end);
                }
                let overlap = self.b.ins().icmp(I::SignedLessThan, lo, hi);
                self.loop_test(overlap, resume);
            } else {
                self.loop_test(zero, resume);
            }
            len = self.b.ins().isub(hi, lo);
            for (_, _, _, _, offset) in &mut rows {
                *offset = self.b.ins().isub(lo, *offset);
            }
        } else if part == SharedRows::Suffix {
            for (_, n, _, _, start) in &mut rows {
                *start = self.b.ins().isub(*n, len);
            }
        }
        // Private edges and floating steps run scalarly. On a long
        // packed sweep require at least seven eighths of every column
        // to stay packed before committing any writes.
        if let Some(resume) = resume
            && self
                .independent(rows[0].0, statements(&rows[0].3))
                .is_some()
        {
            let longest = rows.iter().fold(n, |max, r| self.b.ins().umax(max, r.1));
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThan, longest, MIN_PACKED_ROWS);
            let worthwhile = if matches!(items, Items::Indices { .. })
                && self.independent(row, statements(common)).is_some()
            {
                let edge = self.b.ins().isub(longest, len);
                let budget = self.b.ins().ushr_imm_s(longest, 3);
                let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, edge, budget);
                self.b.ins().bor(short, fits)
            } else {
                short
            };
            self.loop_test(worthwhile, resume);
        }
        let edges = |this: &mut Self, before| {
            for &(id, n, items, ref body, k) in &rows {
                let (start, stop) = if before {
                    (zero, k)
                } else {
                    (this.b.ins().iadd(k, len), n)
                };
                this.for_range(start, stop, 1, |e, index| {
                    e.bind_item(id, items, index)?;
                    e.statement(body, None)?;
                    e.locals[id].index = None;
                    Some(())
                })?;
            }
            Some(())
        };
        if part != SharedRows::Prefix {
            edges(self, true)?;
        }
        let start = rows[0].4;
        let stop = self.b.ins().iadd(start, len);
        if matches!(items, Items::Steps { .. }) {
            self.for_range(start, stop, 1, |e, k| {
                e.bind_item(row, items, k)?;
                e.statement(common, None)?;
                Some(())
            })?;
        } else {
            // When a count is zero, the other copies still own their
            // private tails but there is no common body to execute.
            let done = self.b.create_block();
            self.loop_test(len, done);
            self.emit_iterations(row, common, start, stop, items)?;
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
        }
        if part != SharedRows::Suffix {
            edges(self, false)?;
        }
        for (id, n, items, _, _) in rows {
            if matches!(items, Items::Indices { last: None, .. }) {
                self.finish_count(id, n)?;
                continue;
            }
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
