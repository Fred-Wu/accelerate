//! R stores a matrix column by column. Move a strip of compatible
//! rows through the original sequence of columns or passes. All visits
//! to a given row stay in source order, even for in-place recurrences.
use super::{
    Block, DOUBLE, Emitter, Expr, F64, I, I64, InstBuilder, Slot, Stmt, Value,
    bounds::shifted,
    counted,
    hardware::HOST,
    jam::{Extent, extent},
    sequence::Items,
};
use crate::ir::{Effects, Op, Sequence, fixed_sequence, operands, statements};
use std::{borrow::Cow, mem::offset_of};

// One short strip must amortise entering the packed row loop.
pub(super) const MIN_ROWS: i64 = 16;

#[derive(Clone, Copy, PartialEq)]
enum Partition {
    Vector(i64),
    Matrix(i64, Option<i64>),
    Flat(Extent, i64, i64),
}

struct Rows {
    effects: Effects,
    row: usize,
    column: usize,
    accesses: Vec<(usize, Partition, bool)>,
    independent_cells: bool,
    ordered_rows: bool,
    same_direction: Option<bool>,
    transpose: Option<(usize, i64, i64)>,
    multiple_inputs: bool,
    strided: u64,
    repeated: bool,
    calls: bool,
    defined: u64,
}

impl Rows {
    fn access(&mut self, id: usize, at: &[Expr], store: bool) -> bool {
        if !at.iter().all(|x| self.expr(x)) {
            return false;
        }
        if !self.effects.writes(id) {
            if let [row, column] = at {
                let axis = shifted(column);
                if let Some((i, _)) = axis {
                    self.strided |= 1 << i;
                }
                // Only identical offsets prove reuse. Keep strips when a
                // second row-dependent read has an unknown displacement.
                match (shifted(row), axis) {
                    (Some((j, r)), Some((i, c))) if j == self.column && i == self.row => {
                        let input = (id, r, c);
                        self.multiple_inputs |= *self.transpose.get_or_insert(input) != input;
                    }
                    _ if !self.effects.with_counter(self.row).invariant(column) => {
                        self.multiple_inputs = true;
                    }
                    _ => {}
                }
            }
            return true;
        }
        let key = if let Some((i, offset)) = at.first().and_then(shifted) {
            if i != self.row {
                return false;
            }
            self.repeated |=
                at.len() == 1 || self.effects.with_counter(self.column).invariant(&at[1]);
            match at {
                [_] => Partition::Vector(offset),
                [_, col] => Partition::Matrix(
                    offset,
                    shifted(col)
                        .filter(|(i, _)| *i == self.column)
                        .map(|(_, d)| d),
                ),
                _ => return false,
            }
        } else if let [x] = at
            && let Some(flat) = self.flat(x)
        {
            flat
        } else {
            return false;
        };
        // For two references to the same cell, both loop orders
        // must agree about which reference executes first. A zero
        // distance along either axis already preserves that order.
        for &(other, prev, write) in &self.accesses {
            if id != other || !(store || write) || prev == key {
                continue;
            }
            // A previous column may still feed this row in a two-axis
            // sweep. Moving a pass across columns needs separate cells.
            self.independent_cells = false;
            let (Partition::Matrix(i, j), Partition::Matrix(r, c)) = (prev, key) else {
                return false;
            };
            if i == r {
                continue;
            }
            let (Some(j), Some(c)) = (j, c) else {
                return false;
            };
            self.ordered_rows = true;
            if j != c {
                let same = (i < r) == (j < c);
                if self
                    .same_direction
                    .replace(same)
                    .is_some_and(|old| old != same)
                {
                    return false;
                }
            }
        }
        self.accesses.push((id, key, store));
        true
    }

    // The same proof applies to a vector storing columns at a fixed
    // pitch. Each column must cover a separate interval of row indices.
    fn flat(&self, x: &Expr) -> Option<Partition> {
        let fixed = self
            .effects
            .with_counter(self.row)
            .with_counter(self.column);
        for (row, block) in operands(x, Op::Add)? {
            if let Some((r, offset)) = shifted(row)
                && r == self.row
            {
                for (col, pitch) in operands(block, Op::Mul)? {
                    if let Some((c, shift)) = shifted(col)
                        && c == self.column
                        && fixed.invariant(pitch)
                    {
                        return Some(Partition::Flat(extent(pitch)?, offset, shift));
                    }
                }
            }
        }
        None
    }

    fn expr(&mut self, x: &Expr) -> bool {
        match x {
            Expr::Scalar(id) => !self.effects.writes(*id) || self.defined & (1 << id) != 0,
            Expr::Literal(..) | Expr::Size(..) => true,
            Expr::Element(id, at) => self.access(*id, at, false),
            Expr::Unary(_, x) => self.expr(x),
            Expr::Binary(_, x, y) => self.expr(x) && self.expr(y),
            Expr::Call(f, args) => {
                self.calls = true;
                f.reorderable && args.iter().all(|x| self.expr(x))
            }
            _ => false,
        }
    }

    fn store(&mut self, stmt: &Stmt) -> bool {
        match stmt {
            Stmt::Block(stmts) => stmts.iter().all(|s| self.store(s)),
            Stmt::If(x, yes, no) => {
                self.expr(x) && self.store(yes) && no.as_deref().is_none_or(|s| self.store(s))
            }
            Stmt::Set(id, at, x) => !at.is_empty() && self.access(*id, at, true) && self.expr(x),
            _ => false,
        }
    }
}

enum Traversal<'a> {
    For(&'a Sequence),
    Counted(&'a Expr, counted::Inner<'a>),
}

pub(super) struct Sweep<'a> {
    outer: usize,
    inner: usize,
    traversal: Traversal<'a>,
    varying: Option<(i8, i8)>,
    body: Cow<'a, Stmt>,
    swap: bool,
    pass: Option<(usize, &'a Sequence)>,
    pass_first: bool,
    height: i64,
    stream_input: Option<usize>,
    pitches: Vec<Extent>,
    ordered_rows: bool,
    same_direction: Option<bool>,
}

impl Emitter<'_, '_> {
    // A moving endpoint has one row term and exact integer offsets.
    // Only derive the slope. Evaluate the original R expression at both
    // extrema so intermediate overflows still take the ordinary exit.
    fn endpoint_slope(&self, x: &Expr, row: usize, effects: Effects) -> Option<i8> {
        match x {
            Expr::Scalar(id) if *id == row => Some(1),
            Expr::Size(..) => Some(0),
            Expr::Binary(op, a, b) if matches!(*op, Op::Add | Op::Sub) => {
                let left = self.endpoint_slope(a, row, effects)?;
                let right = self.endpoint_slope(b, row, effects)?;
                if left != 0 && right != 0 {
                    return None;
                }
                Some(if *op == Op::Add {
                    left + right
                } else {
                    left - right
                })
            }
            _ if super::bounds::literal(x).is_some()
                || (effects.invariant(x) && self.integer_expr(x)) =>
            {
                Some(0)
            }
            _ => None,
        }
    }

    pub(super) fn locality_plan<'a>(&self, outer: usize, stmts: &'a [Stmt]) -> Option<Sweep<'a>> {
        if self.checked_path
            || self.prefer_indexed()
            || self.counts.is_some()
            || self.locals.len() != self.initial_slots.len()
        {
            return None;
        }
        let stmts = match stmts {
            [s] => statements(s),
            _ => stmts,
        };
        let effects = Effects::inspect(stmts).with_counter(outer);
        let varies = |x: &Expr| {
            if effects.invariant(x) {
                Some(0)
            } else {
                self.endpoint_slope(x, outer, effects)
            }
        };
        // A counted row loop and an indexed row loop use the same
        // schedule. Keep the original pass sequence and counter type.
        let mut pass = None;
        let mut move_inner = false;
        let (inner, traversal, body, varying) = match stmts {
            [Stmt::For(mid, seq, inner)] if matches!(statements(inner), [Stmt::For(..)]) => {
                let [Stmt::For(last, end, body)] = statements(inner) else {
                    return None;
                };
                let [Stmt::Set(_, at, _)] = statements(body) else {
                    return None;
                };
                let [Expr::Scalar(i), Expr::Scalar(j)] = at.as_slice() else {
                    return None;
                };
                let axis = if *i == outer {
                    *j
                } else if *j == outer {
                    *i
                } else {
                    return None;
                };
                if mid == last
                    || *mid == outer
                    || *last == outer
                    || !fixed_sequence(seq, effects)
                    || !fixed_sequence(end, effects)
                {
                    return None;
                }
                let columns = if *mid == axis {
                    pass = Some((*last, end));
                    move_inner = true;
                    seq
                } else if *last == axis && *i == outer {
                    pass = Some((*mid, seq));
                    end
                } else {
                    return None;
                };
                (
                    axis,
                    Traversal::For(columns),
                    Cow::Borrowed(body.as_ref()),
                    None,
                )
            }
            [Stmt::For(j, seq, body)] => {
                let varying = if fixed_sequence(seq, effects) {
                    None
                } else {
                    Some(match seq {
                        Sequence::Count(n) => (0, varies(n)?),
                        Sequence::Range(a, b) => (varies(a)?, varies(b)?),
                        Sequence::Seq { from, to, by, .. }
                            if by.as_ref().is_none_or(|step| effects.invariant(step)) =>
                        {
                            (varies(from)?, varies(to)?)
                        }
                        _ => return None,
                    })
                };
                (
                    *j,
                    Traversal::For(seq),
                    Cow::Borrowed(body.as_ref()),
                    varying,
                )
            }
            [Stmt::Set(j, at, init), Stmt::While(test, body)] if at.is_empty() => {
                let plan = counted::inner(test.as_ref(), body, effects)?;
                if plan.id != *j {
                    return None;
                }
                let axes = (varies(init)?, varies(plan.limit)?);
                let payload = Stmt::Block(plan.payload.to_vec());
                (
                    *j,
                    Traversal::Counted(init, plan),
                    Cow::Owned(payload),
                    (axes != (0, 0)).then_some(axes),
                )
            }
            _ => return None,
        };
        let cells = statements(&body);
        let writes = Effects::inspect(cells);
        if outer == inner || writes.writes(outer) || writes.writes(inner) {
            return None;
        }
        for row in [outer, inner] {
            let mut proof = Rows {
                effects: writes,
                row,
                column: if row == outer { inner } else { outer },
                accesses: Vec::new(),
                independent_cells: true,
                ordered_rows: false,
                same_direction: None,
                transpose: None,
                multiple_inputs: false,
                strided: 0,
                repeated: false,
                calls: false,
                defined: 0,
            };
            // Unconditional cell-local definitions can be reused. A read
            // before definition would carry a value between rows.
            if !cells.iter().all(|s| {
                if let Stmt::Set(id, at, x) = s
                    && at.is_empty()
                {
                    if !proof.expr(x) {
                        return false;
                    }
                    proof.defined |= 1 << id;
                    true
                } else {
                    proof.store(s)
                }
            }) || proof.accesses.is_empty()
            {
                continue;
            }
            let swap = row == outer;
            if let Some((k, _)) = pass {
                // A pass can cross both output axes only when every
                // conflicting access names the same cell. A contiguous
                // innermost dot product is already in its preferred order.
                if !proof.independent_cells
                    || writes.writes(k)
                    || !proof
                        .accesses
                        .iter()
                        .all(|(_, key, _)| matches!(key, Partition::Matrix(_, Some(_))))
                    || (move_inner && proof.strided & (1 << k) == 0)
                {
                    return None;
                }
            }
            // Grouping keeps running sums in registers and can share
            // one math call across several rows.
            if ((swap && proof.repeated) || proof.calls)
                && self
                    .jam_plan(outer, stmts)
                    .is_some_and(|group| (swap && proof.repeated) || group.shares_math)
            {
                return None;
            }
            if varying.is_some() && !swap {
                return None;
            }
            let height = if proof.transpose.is_some() {
                HOST.transpose
            } else if proof.repeated || pass.is_some() {
                HOST.panel
            } else if swap {
                HOST.stream
            } else {
                return None;
            };
            let pitches = proof
                .accesses
                .iter()
                .copied()
                .filter_map(|(_, key, write)| match key {
                    Partition::Flat(pitch, ..) if write => Some(pitch),
                    _ => None,
                })
                .collect();
            return Some(Sweep {
                pass,
                pass_first: !move_inner,
                pitches,
                varying,
                ordered_rows: proof.ordered_rows || (varying.is_some() && proof.defined != 0),
                same_direction: proof.same_direction,
                outer,
                inner,
                traversal,
                body,
                swap,
                height,
                // Keep strips for repeated writes and competing transposed
                // inputs. Only one independent stream can skip splitting.
                stream_input: if swap || pass.is_some() || proof.repeated || proof.multiple_inputs {
                    None
                } else {
                    proof.transpose.map(|(id, ..)| id)
                },
            });
        }
        None
    }

    // Exchange output axes to use the existing dot-product tiles.
    pub(super) fn exchange_outer<'a>(
        &self,
        row: usize,
        rows: &Sequence,
        body: &'a Stmt,
    ) -> Option<(usize, &'a Sequence, Stmt)> {
        let [Stmt::For(k, seq, inner)] = statements(body) else {
            return None;
        };
        if self.checked_path
            || self.prefer_indexed()
            || self.counts.is_some()
            || row == *k
            || self.locals.len() != self.initial_slots.len()
        {
            return None;
        }
        let cells = Effects::inspect(statements(inner));
        let effects = cells.with_counter(row).with_counter(*k);
        if !cells.nested
            || cells.writes(*k)
            || cells.writes(row)
            || !fixed_sequence(rows, effects)
            || !fixed_sequence(seq, effects)
        {
            return None;
        }
        let swapped = Stmt::For(row, rows.clone(), inner.clone());
        let eligible = matches!(seq, Sequence::Count(_))
            && self
                .tile_plan(*k, &swapped)
                .is_some_and(|p| p.independent_rectangle());
        eligible.then_some((*k, seq, swapped))
    }

    // Reuse the existing numeric sequence binding for R's double
    // counters. The entry guards prove that every visited step is exact.
    pub(super) fn counted_items(
        &mut self,
        first: Value,
        stride: Value,
        last: Value,
        unit: bool,
        kind: i32,
    ) -> Items {
        if kind == DOUBLE {
            Items::Steps {
                tag: None,
                from: self.b.ins().fcvt_from_sint(F64, first),
                to: self.b.ins().fcvt_from_sint(F64, last),
                by: self.b.ins().fcvt_from_sint(F64, stride),
                ascending: self.b.ins().icmp_imm_s(I::SignedGreaterThan, stride, 0),
                equal: self.b.ins().icmp(I::Equal, first, last),
            }
        } else {
            Items::Indices {
                first,
                stride,
                unit,
                last: Some(last),
                bound: None,
            }
        }
    }

    fn inner_span(
        &mut self,
        plan: &Sweep,
        fallback: Block,
    ) -> Option<(Value, Items, Option<Value>)> {
        let mut final_counter = None;
        let (n, items) = match &plan.traversal {
            Traversal::For(seq) => {
                let span = self.sequence(seq)?;
                if plan.varying.is_none() {
                    self.loop_test(span.0, fallback);
                }
                span
            }
            Traversal::Counted(init, p) => {
                let init = self.expr(init)?;
                let (first, exact) = self.whole_number(init.0);
                self.loop_test(exact, fallback);
                if init.1 == DOUBLE && (!p.leading || !p.after) {
                    let bits = self.b.ins().bitcast(I64, super::MEM, init.0);
                    let valid = self.b.ins().icmp_imm_s(I::NotEqual, bits, i64::MIN);
                    self.loop_test(valid, fallback);
                }
                let (limit, exact) = self.counter_value(p.limit)?;
                if let Some(ok) = exact {
                    self.loop_test(ok, fallback);
                }
                // A first or last row can have zero visits. Only an
                // adjacent empty interval retains the affine endpoints.
                let unit = super::bounds::literal(p.amount.0).is_some_and(|d| d.abs() == 1);
                let boundary =
                    if !p.after && plan.varying.is_some() && unit && p.enter != I::NotEqual {
                        let enter = self.b.ins().icmp(p.enter, first, limit);
                        let offset = match p.enter {
                            I::SignedLessThanOrEqual => 1,
                            I::SignedGreaterThanOrEqual => -1,
                            _ => 0,
                        };
                        let next = self.b.ins().iadd_imm_s(limit, offset);
                        let adjacent = self.b.ins().icmp(I::Equal, first, next);
                        let valid = self.b.ins().bor(enter, adjacent);
                        self.loop_test(valid, fallback);
                        Some(enter)
                    } else {
                        if !p.after || plan.varying.is_some() {
                            let enter = self.b.ins().icmp(p.enter, first, limit);
                            self.loop_test(enter, fallback);
                        }
                        None
                    };
                let (amount, exact) = self.counter_value(p.amount.0)?;
                if let Some(ok) = exact {
                    self.loop_test(ok, fallback);
                }
                let step = if p.amount.1 {
                    self.b.ins().ineg(amount)
                } else {
                    amount
                };
                let steps = self.counted_steps(p.enter, first, limit, step, fallback);
                let steps = if let Some(enter) = boundary {
                    let empty = self.b.ins().iconst(I64, -1);
                    self.b.ins().select(enter, steps, empty)
                } else {
                    steps
                };
                let count = self.b.ins().iadd_imm_s(steps, 1);
                let end = self.index_at(first, step, count);
                let abs = self.b.ins().iabs(end);
                let fits =
                    self.b
                        .ins()
                        .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
                self.loop_test(fits, fallback);
                final_counter = Some(end);
                let first = if p.leading {
                    self.b.ins().iadd(first, step)
                } else {
                    first
                };
                let last = self.index_at(first, step, steps);
                (count, self.counted_items(first, step, last, unit, init.1))
            }
        };
        Some((n, items, final_counter))
    }

    // Each row can bring in a different cache line. Limit a single pass
    // to short columns, regardless of how far apart those lines are.
    // Pitches divisible by 512 bytes concentrate reads in fewer cache sets.
    fn split_columns(&mut self, id: usize, height: Value, stride: Value) -> Value {
        let long = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThan, height, 1024);
        let rows = self.dim(id, offset_of!(Slot, rows));
        let pitch = self.b.ins().imul(rows, stride);
        let elements = if self.locals[id].kind == DOUBLE {
            64
        } else {
            128
        };
        let low = self.b.ins().band_imm_s(pitch, elements - 1);
        let aligned = self.b.ins().icmp_imm_s(I::Equal, low, 0);
        self.b.ins().bor(long, aligned)
    }

    pub(super) fn emit_locality(
        &mut self,
        plan: Sweep,
        items: Items,
        start: Value,
        len: Value,
        fallback: Block,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        if plan.varying.is_some() {
            return self.varying_sweep(&plan, items, start, len, fallback);
        }
        let pass_span = |this: &mut Self, k, seq: &Sequence| {
            let span = this.sequence(seq)?;
            this.loop_test(span.0, fallback);
            Some((k, span))
        };
        let mut passes = None;
        if plan.pass_first
            && let Some((k, seq)) = plan.pass
        {
            passes = Some(pass_span(self, k, seq)?);
        }
        let (n, inner, final_counter) = self.inner_span(&plan, fallback)?;
        let outer = (plan.outer, items, start, len);
        let inner = (plan.inner, inner, zero, n);
        let ((i, rows, a, b), (j, cols, c, d)) = if plan.swap {
            (outer, inner)
        } else {
            (inner, outer)
        };
        let Some(stride) = self.exact_stride(rows, fallback) else {
            self.loop_test(zero, fallback);
            return Some(());
        };
        if !plan.pitches.is_empty() || plan.ordered_rows || plan.pass.is_some() {
            let Some(step) = self.exact_stride(cols, fallback) else {
                self.loop_test(zero, fallback);
                return Some(());
            };
            if let Some(same) = plan.same_direction {
                let signs = self.b.ins().bxor(stride, step);
                let cc = if same {
                    I::SignedGreaterThanOrEqual
                } else {
                    I::SignedLessThan
                };
                let valid = self.b.ins().icmp_imm_s(cc, signs, 0);
                self.loop_test(valid, fallback);
            }
            let last = self.b.ins().iadd_imm_s(b, -1);
            let span = self.b.ins().isub(last, a);
            let span = self.b.ins().imul(span, stride);
            let distance = self.b.ins().iabs(span);
            self.separate_blocks(&plan.pitches, distance, fallback);
        }
        let height = self.b.ins().isub(b, a);
        let width = self.b.ins().isub(d, c);
        // Strided input loads need a full strip to amortise the
        // interchange. Splitting an existing column traversal needs two.
        let min = match (plan.height, plan.swap || plan.pass.is_some()) {
            (n, true) if n == HOST.transpose => HOST.transpose,
            (n, false) if n == HOST.transpose => 2 * HOST.transpose,
            (_, true) => MIN_ROWS,
            (_, false) => plan.height + 1,
        };
        let tall = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, height, min);
        let wide = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, width, 1);
        // Unsplit columns keep the ordinary loop's simple row bounds
        // and can share inputs across groups of columns.
        let use_tiles = self.b.ins().band(tall, wide);
        self.loop_test(use_tiles, fallback);
        if let Some(input) = plan.stream_input {
            let split = self.split_columns(input, height, stride);
            self.loop_test(split, fallback);
        }
        let size = self.b.ins().iconst(I64, plan.height);
        if !plan.pass_first
            && let Some((k, seq)) = plan.pass
        {
            passes = Some(pass_span(self, k, seq)?);
        }
        self.block_range(a, b, size, |this, (first, end)| {
            let sweep = |this: &mut Self| {
                this.count_one(this.blocked_panels);
                this.nonempty_range(c, d, 1, |this, k| {
                    this.bind_item(j, cols, k)?;
                    this.emit_iterations(i, &plan.body, first, end, rows)?;
                    if let Some(index) = this.locals[j].index.take() {
                        this.assign_integer(j, index.one_based)?;
                    }
                    Some(())
                })
            };
            if let Some((k, (count, items))) = passes {
                this.nonempty_range(zero, count, 1, |this, pos| {
                    this.bind_item(k, items, pos)?;
                    sweep(this)?;
                    if let Some(index) = this.locals[k].index.take() {
                        this.assign_integer(k, index.one_based)?;
                    }
                    Some(())
                })
            } else {
                sweep(this)
            }
        })?;
        if let Some(last) = final_counter {
            self.advance_counter(plan.inner, last)?;
        }
        Some(())
    }

    // Keep double values in the R loop. Only the dependence proof
    // needs integral, non-repeating coordinates on an ordered axis.
    fn exact_stride(&mut self, items: Items, fallback: Block) -> Option<Value> {
        match items {
            Items::Indices { stride, .. } => Some(stride),
            Items::Steps { from, to, by, .. } => {
                let mut exact = |value| {
                    let (n, ok) = self.whole_number(value);
                    self.loop_test(ok, fallback);
                    n
                };
                exact(from);
                exact(to);
                Some(exact(by))
            }
            Items::Elements(_) => None,
        }
    }

    fn separate_blocks(&mut self, pitches: &[Extent], distance: Value, fallback: Block) {
        for &pitch in pitches {
            let value = self.extent_value(pitch, fallback);
            let step = self.b.ins().iabs(value);
            let apart = self.b.ins().icmp(I::SignedGreaterThan, step, distance);
            self.loop_test(apart, fallback);
        }
    }

    // Convert only exact unit sequences for clipping. Keep the
    // original storage type when binding the resulting coordinates.
    fn unit_span(
        &mut self,
        items: Items,
        n: Value,
        fallback: Block,
    ) -> Option<(Value, Value, Value, i32)> {
        let (first, last, step, kind) = match items {
            Items::Indices {
                first,
                last,
                stride,
                ..
            } => (first, last.unwrap_or(n), stride, super::INTEGER),
            Items::Steps { from, to, by, .. } => {
                let mut exact = |value| {
                    let (i, ok) = self.whole_number(value);
                    self.loop_test(ok, fallback);
                    let bits = self.b.ins().bitcast(I64, super::MEM, value);
                    let valid = self.b.ins().icmp_imm_s(I::NotEqual, bits, i64::MIN);
                    self.loop_test(valid, fallback);
                    i
                };
                (exact(from), exact(to), exact(by), DOUBLE)
            }
            Items::Elements(_) => return None,
        };
        let distance = self.b.ins().iabs(step);
        let unit = self.b.ins().icmp_imm_s(I::Equal, distance, 1);
        self.loop_test(unit, fallback);
        Some((first, last, step, kind))
    }

    // Orient the rows so the final column advances or stays fixed.
    // An expanding band also moves its first column back one per row.
    // Intersect each column with the active rows of its tile.
    fn varying_sweep(
        &mut self,
        plan: &Sweep,
        items: Items,
        start: Value,
        len: Value,
        fallback: Block,
    ) -> Option<()> {
        let (low, high) = plan.varying?;
        let expanding = low * high < 0;
        let falling = high < 0 || (high == 0 && low < 0);
        let (low, high) = (low != 0, high != 0);
        let zero = self.b.ins().iconst(I64, 0);
        if matches!(items, Items::Elements(_)) {
            self.loop_test(zero, fallback);
            return Some(());
        }
        let (origin, _, stride, row_kind) = self.unit_span(items, len, fallback)?;
        let span = self.b.ins().isub(len, start);
        let tall = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, span, MIN_ROWS);
        self.loop_test(tall, fallback);
        let last = self.b.ins().iadd_imm_s(len, -1);
        let width = self.b.ins().iadd_imm_s(span, -1);
        self.separate_blocks(&plan.pitches, width, fallback);
        let mut endpoints = |pos| {
            self.bind_item(plan.outer, items, pos)?;
            let (n, cols, exit) = self.inner_span(plan, fallback)?;
            let (first, last, step, kind) = self.unit_span(cols, n, fallback)?;
            self.locals[plan.outer].index = None;
            Some((first, last, step, kind, exit))
        };
        let (a, b, _, _, _) = endpoints(start)?;
        let (c, d, step, col_kind, exit) = endpoints(last)?;
        let r0 = self.index_at(origin, stride, start);
        let r1 = self.index_at(origin, stride, last);
        // A colon range can reverse partway through the nest. A singleton
        // at either end is compatible with both directions.
        let mut ordered = |cc| {
            let left = self.b.ins().icmp(cc, a, b);
            let right = self.b.ins().icmp(cc, c, d);
            self.b.ins().band(left, right)
        };
        let count = matches!(plan.traversal, Traversal::For(Sequence::Count(_)));
        let up = if count || matches!(plan.traversal, Traversal::Counted(..)) {
            // The stride supplies the direction even at an empty endpoint.
            self.b.ins().icmp_imm_s(I::SignedGreaterThan, step, 0)
        } else {
            let up = ordered(I::SignedLessThanOrEqual);
            let down = ordered(I::SignedGreaterThanOrEqual);
            let consistent = self.b.ins().bor(up, down);
            self.loop_test(consistent, fallback);
            up
        };
        let one = self.b.ins().iconst(I64, 1);
        let minus = self.b.ins().iconst(I64, -1);
        let dir = self.b.ins().select(up, one, minus);
        let row_dir = if falling { self.b.ins().ineg(dir) } else { dir };
        if plan.ordered_rows {
            // This orientation can reverse independent rows. A carried
            // row dependence requires their original direction.
            let forward = self.b.ins().icmp(I::Equal, stride, row_dir);
            self.loop_test(forward, fallback);
            if plan.same_direction == Some(falling) {
                self.loop_test(zero, fallback);
            }
        }
        let mut origin = |a, b| {
            let small = self.b.ins().smin(a, b);
            let large = self.b.ins().smax(a, b);
            self.b.ins().select(up, small, large)
        };
        let left = origin(a, c);
        let right = origin(b, d);
        let first = origin(r0, r1);
        let first = if falling {
            self.index_at(first, dir, width)
        } else {
            first
        };
        let left = self.b.ins().imul(left, dir);
        let left = if expanding {
            self.b.ins().iadd(left, width)
        } else {
            left
        };
        let right = self.b.ins().imul(right, dir);
        let final_row = self.index_at(first, row_dir, width);
        let rows = self.counted_items(first, row_dir, final_row, true, row_kind);
        let size = self.b.ins().iconst(I64, plan.height);
        self.block_range(zero, span, size, |this, (a, b)| {
            this.count_one(this.blocked_panels);
            let lo = if expanding {
                let first = this.b.ins().isub(left, b);
                this.b.ins().iadd_imm_s(first, 1)
            } else if low {
                this.b.ins().iadd(left, a)
            } else {
                left
            };
            let extra = if high { b } else { one };
            let stop = this.b.ins().iadd(right, extra);
            // A final strip can consist solely of an empty row. Descending
            // columns use negative coordinates and can stop exactly at zero.
            let done = this.b.create_block();
            let nonempty = this.b.ins().icmp(I::SignedLessThan, lo, stop);
            this.loop_test(nonempty, done);
            this.nonempty_range(lo, stop, 1, |this, col| {
                let mut from = a;
                let mut to = b;
                if high {
                    let min = this.b.ins().isub(col, right);
                    from = this.b.ins().smax(a, min);
                }
                if expanding {
                    let min = this.b.ins().isub(left, col);
                    from = this.b.ins().smax(from, min);
                } else if low {
                    let max = this.b.ins().isub(col, left);
                    let next = this.b.ins().iadd_imm_s(max, 1);
                    to = this.b.ins().smin(b, next);
                }
                // Two moving bounds can enclose a strip even when no
                // row visits this column. emit_iterations needs a first row.
                let skip = this.b.create_block();
                let active = this.b.ins().icmp(I::SignedLessThan, from, to);
                this.loop_test(active, skip);
                let j = this.b.ins().imul(col, dir);
                if col_kind == DOUBLE {
                    let value = this.b.ins().fcvt_from_sint(F64, j);
                    this.assign(plan.inner, &[], super::Number::fixed(value, DOUBLE))?;
                } else {
                    this.locals[plan.inner].index = Some(super::LoopIndex {
                        one_based: j,
                        bound: None,
                    });
                }
                this.emit_iterations(plan.outer, &plan.body, from, to, rows)?;
                this.locals[plan.inner].index = None;
                this.b.ins().jump(skip, &[]);
                this.b.switch_to_block(skip);
                Some(())
            })?;
            this.b.ins().jump(done, &[]);
            this.b.switch_to_block(done);
            Some(())
        })?;
        self.advance_counter(plan.outer, r1)?;
        if count {
            self.finish_count(plan.inner, d)
        } else {
            self.advance_counter(plan.inner, exit.unwrap_or(d))
        }
    }
}
