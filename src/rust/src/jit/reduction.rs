//! Ordered reductions over contiguous inputs. Two adjacent rows can
//! share loads and arithmetic, but their contributions must enter the running
//! total in order. With independent columns each lane owns a whole result.
mod extrema;
mod ordered;
mod tiles;
use super::{
    DOUBLE, Emitter, Expr, I, I64, InstBuilder, Number, Slot, Stmt, UNBOUND, Value, lanes::Cells,
    sequence::Items,
};
use crate::ir::{Binary, Effects, Op, Selectors, Sequence, shifted};
use std::{mem::offset_of, ops::Range};

#[derive(Clone, Copy)]
struct Input {
    id: usize,
    column: Option<usize>,
    shifts: [i64; 2],
}

struct Group<'a> {
    column: usize,
    row: usize,
    rows: &'a Sequence,
    seed: f64,
    output: Input,
    result: Option<crate::ir::Output<'a>>,
    selectors: Selectors<'a>,
}

pub(super) struct Reduction<'a> {
    acc: usize,
    update: Binary,
    term: Binary,
    contract: bool,
    x: Input,
    y: Option<Input>,
    group: Option<Group<'a>>,
}

impl Reduction<'_> {
    // Plain range reductions can unroll up to eight columns together.
    // Use the four-column store for arithmetic on the completed result.
    pub(super) fn use_prefix(&self, counted: bool) -> bool {
        match &self.group {
            Some(g) => g.result.is_some() || (counted && matches!(g.rows, Sequence::Count(_))),
            None => counted,
        }
    }
}

impl Emitter<'_, '_> {
    // A column may vary with the group counter or be fixed by an enclosing
    // loop. Each output is written exactly once and cannot feed a later sum.
    fn reduction_input(
        &self,
        id: usize,
        at: &[Expr],
        row: usize,
        group: Option<usize>,
        outer: Option<usize>,
    ) -> Option<Input> {
        self.locals[id].buffer?;
        let (i, dr) = shifted(at.first()?)?;
        let (column, dc) = match at {
            [_] => (None, 0),
            [_, col] => {
                let (j, dc) = shifted(col)?;
                if Some(j) != group && Some(j) != outer && self.locals[j].index.is_none() {
                    return None;
                }
                (Some(j), dc)
            }
            _ => return None,
        };
        // Only grouped inputs translate. Outputs use the group counter
        // directly, including when checking dependencies on the destination.
        let shifts = [dr, dc];
        if i != row || (group.is_none() && shifts != [0, 0]) {
            return None;
        }
        Some(Input { id, column, shifts })
    }

    // The tile planner can inspect a nested reduction before emitting its
    // enclosing loop. In that case the outer index has no live value yet.
    pub(super) fn reduction<'a>(
        &self,
        id: usize,
        body: &'a Stmt,
        outer: Option<usize>,
    ) -> Option<Reduction<'a>> {
        if self.counts.is_some() || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let stmts = crate::ir::statements(body);
        let (row, acc, rhs, group) = if let Some(r) =
            crate::ir::Reduction::read(stmts, || self.locals.iter().map(|l| l.kind).collect())
        {
            let store = r.store(&[id])?;
            if store.mirror || self.locals[store.dst].kind != DOUBLE {
                return None;
            }
            let seed = r.seed.double_literal()?;
            let (from, to) = r.sequence.bounds()?;
            let effects = Effects::inspect(stmts).with_counter(id);
            let mut selectors = Selectors::default();
            if !r.sequence.unit_step(false, false, |e| {
                self.integer_expr(e) || matches!(e, Expr::Size(..))
            }) || !selectors.collect(effects, from)
                || !selectors.collect(effects, to)
            {
                return None;
            }
            let group = Group {
                column: id,
                row: r.counter,
                rows: r.sequence,
                seed,
                output: self.reduction_input(store.dst, store.at, id, None, outer)?,
                result: store.output,
                selectors,
            };
            (r.counter, r.acc, r.update, Some(group))
        } else {
            let Stmt::Set(acc, at, rhs) = crate::ir::single(body) else {
                return None;
            };
            if !at.is_empty() {
                return None;
            }
            (id, *acc, std::borrow::Cow::Borrowed(rhs), None)
        };
        let kind = self.locals[acc].kind;
        if kind != DOUBLE && !(kind == UNBOUND && (group.is_some() || outer.is_some())) {
            return None;
        }
        let (update, term) = crate::ir::recurrence(&rhs, acc, &[])?;
        let column = group.as_ref().map(|g| g.column);
        let input = |expr: &Expr| {
            let Expr::Element(src, at) = expr else {
                return None;
            };
            if group.as_ref().is_some_and(|g| g.output.id == *src) {
                return None;
            }
            self.reduction_input(*src, at, row, column, outer)
        };
        let (op, x, y) = match term {
            Expr::Binary(op, x, y) if op.arithmetic() => {
                let (x, y) = (input(x)?, input(y)?);
                // Two narrow operands can overflow before the update.
                if op.result(self.locals[x.id].kind, self.locals[y.id].kind) != DOUBLE {
                    return None;
                }
                (*op, x, Some(y))
            }
            Expr::Call(target, args) => {
                let x = input(crate::ir::square(target, args)?)?;
                (Op::Mul, x, Some(x))
            }
            x => (Op::Mul, input(x)?, None),
        };
        let terms = 1 + usize::from(y.is_some());
        if (outer.is_none() && !crate::ir::cost::worth_packing(self.single_span, terms, terms))
            || (column.is_some() && x.column != column && !y.is_some_and(|y| y.column == column))
        {
            return None;
        }
        Some(Reduction {
            acc,
            update,
            term: Binary::new(op),
            contract: crate::ir::multiply(term),
            x,
            y,
            group,
        })
    }

    // The logical span is nonnegative and half-open. A negative shift
    // can cross the lower bound even when the upper bound still fits.
    fn reduction_span(&mut self, span: Range<Value>, shift: i64, size: Value) -> Value {
        if shift < 0 {
            let valid = self
                .b
                .ins()
                .icmp_imm_s(I::SignedGreaterThanOrEqual, span.start, -shift);
            self.guard(valid);
        }
        let end = self.b.ins().iadd_imm_s(span.end, shift);
        let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, end, size);
        self.guard(fits);
        self.b.ins().iadd_imm_s(span.start, shift)
    }

    // Bias the base by the row shift so the fold and its final bindings
    // still use the original R counters.
    fn reduction_base(
        &mut self,
        input: Input,
        span: Range<Value>,
        group: Option<(usize, Range<Value>)>,
    ) -> Option<(Value, Option<Value>)> {
        let Input {
            id,
            column,
            shifts: [dr, dc],
        } = input;
        self.read(id);
        let dim = if column.is_some() {
            offset_of!(Slot, rows)
        } else {
            offset_of!(Slot, len)
        };
        let width = self.element_width(id);
        let rows = self.dim(id, dim);
        self.reduction_span(span, dr, rows);
        let Some(j) = column else {
            let base = self.locals[id].buffer?.0;
            return Some((self.b.ins().iadd_imm_s(base, dr * width), None));
        };
        let (col, stride) = if let Some((k, columns)) = group
            && j == k
        {
            let cols = self.dim(id, offset_of!(Slot, cols));
            let col = self.reduction_span(columns, dc, cols);
            (col, Some(self.b.ins().imul_imm_s(rows, width)))
        } else if dc != 0 {
            let index = self.locals[j].index?.one_based;
            let col = self.b.ins().iadd_imm_s(index, dc - 1);
            let cols = self.dim(id, offset_of!(Slot, cols));
            let fits = self.b.ins().icmp(I::UnsignedLessThan, col, cols);
            self.guard(fits);
            (col, None)
        } else {
            (
                self.subscript(&Expr::Scalar(j), id, offset_of!(Slot, cols))?,
                None,
            )
        };
        let start = self.b.ins().imul(col, rows);
        let start = self.b.ins().iadd_imm_s(start, dr);
        Some((self.element_address(id, start), stride))
    }

    // An invariant input repeats its base so each pair can share the load.
    fn column_bases(&mut self, base: Value, stride: Option<Value>) -> [Value; 4] {
        let mut cols = [base; 4];
        if let Some(step) = stride {
            for i in 1..cols.len() {
                cols[i] = self.b.ins().iadd(cols[i - 1], step);
            }
        }
        cols
    }

    fn combine(&mut self, acc: Value, term: Value, plan: &Reduction) -> Value {
        plan.update
            .emit(self.b, self.arithmetic, acc, term, [false, plan.contract])
    }

    // The ordinary traversal resumes by position, whereas grouped
    // loads, stores and published counters use physical coordinates.
    fn group_offset(&mut self, items: Items, done: super::Block) -> Option<Value> {
        let Items::Indices { first, stride, .. } = items else {
            return None;
        };
        let forward = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
        let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, first, 0);
        let valid = self.b.ins().band(forward, positive);
        self.loop_test(valid, done);
        Some(self.b.ins().iadd_imm_s(first, -1))
    }

    pub(super) fn reduction_prefix(
        &mut self,
        plan: Reduction,
        items: Items,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let count = self.b.ins().isub(len, start);
        let width = if plan.group.is_some() { 4 } else { 2 };
        let (packed, limit) = self.full_groups(start, count, width);
        if let Some(group) = &plan.group {
            // A zero-row fold still stores its seed for each column. Let
            // the original column loop do that without reading the inputs.
            let done = self.b.create_block();
            let processed = super::variable(self.b, start);
            self.loop_test(packed, done);
            let offset = self.group_offset(items, done)?;
            let start = self.b.ins().iadd(start, offset);
            let mut limit = self.b.ins().iadd(limit, offset);
            let (rows, inner) = self.sequence(group.rows)?;
            self.loop_test(rows, done);
            let first = self.group_offset(inner, done)?;
            let end = self.b.ins().iadd(first, rows);
            let (out, _) = self.reduction_base(group.output, start..limit, None)?;
            // A conflicting count must be re-evaluated by the original
            // column loop. No group stores have executed at this point.
            for &(id, at) in &group.selectors.0 {
                let index = self.sequence_index(id, at)?;
                let address = self.element_address(id, index);
                let bytes = self.b.ins().isub(address, out);
                let cell = self.b.ins().ushr_imm_s(bytes, 3);
                let before = self.b.ins().icmp(I::UnsignedLessThan, cell, start);
                let after = self
                    .b
                    .ins()
                    .icmp(I::UnsignedGreaterThanOrEqual, cell, limit);
                let clear = self.b.ins().bor(before, after);
                limit = self.b.ins().select(clear, limit, start);
            }
            self.for_range(start, limit, 4, |this, k| {
                this.reduce_group(&plan, group, first..end, k, limit, out)
            })?;
            let columns = self.b.ins().isub(limit, start);
            let elements = self.b.ins().imul(rows, columns);
            self.add_count(self.simd_elements, elements);
            let next = self.b.ins().isub(limit, offset);
            self.b.def_var(processed, next);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            return Some(self.b.use_var(processed));
        }
        self.reduce_pairs(&plan, start, limit)?;
        self.add_count(self.simd_elements, packed);
        Some(limit)
    }

    // Ordered reductions pack only the term. Relaxed sums also pack the fold.
    fn reduce_pairs(&mut self, plan: &Reduction, start: Value, limit: Value) -> Option<()> {
        let acc = plan.acc;
        self.read(acc);
        let (a, _) = self.reduction_base(plan.x, start..limit, None)?;
        let b = match plan.y {
            Some(y) => Some(self.reduction_base(y, start..limit, None)?.0),
            None => None,
        };
        let seed = self.b.use_var(self.locals[acc].scalar);
        let [sum] = self.fold_columns(plan, start..limit, seed, [(a, b)])?;
        let value = self.b.use_var(sum);
        let result = self.checked(value, DOUBLE);
        self.assign(acc, &[], result)
    }

    // Each column supplies two adjacent rows per load. Independent
    // columns share the traversal even when each fold must stay ordered.
    fn fold_columns<const N: usize>(
        &mut self,
        plan: &Reduction,
        rows: Range<Value>,
        seed: Value,
        columns: [(Value, Option<Value>); N],
    ) -> Option<[super::Variable; N]> {
        if self.arithmetic == super::Arithmetic::Relaxed
            && let Some(subtract) = plan.update.additive()
        {
            let values = self.sum_pairs(rows.start, rows.end, &[seed; N], |this, i| {
                Some(
                    columns
                        .map(|(a, b)| {
                            (
                                this.column_term(plan, a, b, i, true),
                                plan.contract,
                                subtract,
                            )
                        })
                        .into(),
                )
            })?;
            return Some(std::array::from_fn(|j| super::variable(self.b, values[j])));
        }
        let sums = columns.map(|_| super::variable(self.b, seed));
        let contract = matches!(plan.update.op, Op::Add | Op::Sub) && plan.contract;
        self.for_range(rows.start, rows.end, 2, |this, i| {
            for (sum, (a, b)) in sums.into_iter().zip(columns) {
                let term = this.column_term(plan, a, b, i, true);
                let mut value = this.b.use_var(sum);
                for item in this.ordered_items(term, None, contract) {
                    value = this.combine(value, item, plan);
                }
                this.b.def_var(sum, value);
            }
            Some(())
        })?;
        Some(sums)
    }

    // Widen a logical or integer before mixed arithmetic. NA_INTEGER
    // is a sentinel, so check it before it can become an ordinary double.
    fn reduction_load(&mut self, id: usize, base: Value, row: Value, pair: bool) -> Value {
        let width = self.element_width(id);
        let offset = self.b.ins().imul_imm_s(row, width);
        let addr = self.b.ins().iadd(base, offset);
        if width == 8 {
            return self.load_cells(if pair {
                Cells::Pair(addr, 0)
            } else {
                Cells::Scalar(addr, 0)
            });
        }
        let lo = self.load_element(id, addr);
        self.require_value(lo);
        if !pair {
            return lo.0;
        }
        let addr = self.b.ins().iadd_imm_s(addr, width);
        let hi = self.load_element(id, addr);
        self.require_value(hi);
        self.pair(lo.0, hi.0)
    }

    fn column_term(
        &mut self,
        plan: &Reduction,
        a: Value,
        b: Option<Value>,
        row: Value,
        pair: bool,
    ) -> Value {
        let x = self.reduction_load(plan.x.id, a, row, pair);
        if let (Some(base), Some(y)) = (b, plan.y) {
            let y = self.reduction_load(y.id, base, row, pair);
            plan.term.emit(self.b, self.arithmetic, x, y, [false; 2])
        } else {
            x
        }
    }

    // Leave the original accumulator and every named result visible
    // while storing only the value of the final expression.
    fn store_column(
        &mut self,
        group: &Group,
        [first, rows, address]: [Value; 3],
        lane: usize,
        mut value: Value,
    ) -> Option<()> {
        if let Some(out) = group.result {
            let col = self.b.ins().iadd_imm_s(first, lane as i64 + 1);
            self.assign_integer(group.column, col)?;
            self.assign_integer(group.row, rows)?;
            value = self.output_value(out, value)?.0;
        }
        self.store_cells(Cells::Scalar(address, 8 * lane as i32), value);
        Some(())
    }

    pub(super) fn output_value(&mut self, output: crate::ir::Output, sum: Value) -> Option<Number> {
        self.assign(output.acc, &[], Number(sum, DOUBLE))?;
        for def in output.definitions() {
            let Stmt::Set(id, at, rhs) = def else {
                return None;
            };
            let value = self.expr(rhs)?;
            self.assign(*id, at, value)?;
        }
        self.expr(output.value)
    }

    fn reduce_group(
        &mut self,
        plan: &Reduction,
        group: &Group,
        rows: Range<Value>,
        k: Value,
        limit: Value,
        out: Value,
    ) -> Option<()> {
        // Two independent vector accumulators. Compute column addresses
        // once per group, sharing the row load for a fixed input column.
        let mut bases = |input| {
            let (base, stride) =
                self.reduction_base(input, rows.clone(), Some((group.column, k..limit)))?;
            Some(self.column_bases(base, stride))
        };
        let a = bases(plan.x)?;
        let b = match plan.y {
            Some(y) => Some(bases(y)?),
            None => None,
        };
        let initial = self.b.ins().f64const(group.seed);
        let bytes = self.b.ins().imul_imm_s(k, 8);
        let address = self.b.ins().iadd(out, bytes);
        // Load adjacent rows together when calculating a binary term.
        // A fused update or a division on the running value benefits
        // from keeping independent accumulators in separate SIMD lanes.
        let split =
            self.arithmetic == super::Arithmetic::Relaxed && plan.update.additive().is_some();
        let fused =
            plan.contract && self.arithmetic.fuse() && matches!(plan.update.op, Op::Add | Op::Sub);
        if split || (b.is_some() && !fused && plan.update.op != Op::Div) {
            let count = self.b.ins().isub(rows.end, rows.start);
            let (_, even) = self.full_groups(rows.start, count, 2);
            let columns = std::array::from_fn::<_, 4, _>(|j| (a[j], b.map(|x| x[j])));
            let sums = self.fold_columns(plan, rows.start..even, initial, columns)?;
            let done = self.b.create_block();
            let odd = self.b.ins().band_imm_s(count, 1);
            self.loop_test(odd, done);
            for (j, &sum) in sums.iter().enumerate() {
                let term = self.column_term(plan, a[j], b.map(|x| x[j]), even, false);
                let prior = self.b.use_var(sum);
                let value = self.combine(prior, term, plan);
                self.b.def_var(sum, value);
            }
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            for (j, &sum) in sums.iter().enumerate() {
                let value = self.b.use_var(sum);
                self.checked(value, DOUBLE);
                self.store_column(group, [k, rows.end, address], j, value)?;
            }
            self.write(group.output.id);
            let last = self.b.use_var(sums[3]);
            self.assign(plan.acc, &[], Number(last, DOUBLE))?;
            return self.assign_integer(group.row, rows.end);
        }
        let initial = self.splat_pair(initial);
        let sums = [0, 16].map(|offset| {
            let acc = self.accumulator(Cells::Pair(address, offset));
            self.b.def_var(acc.value, initial);
            acc
        });
        self.nonempty_range(rows.start, rows.end, 1, |this, i| {
            for (pair, sum) in sums.into_iter().enumerate() {
                let mut load = |id, cols: [Value; 4]| {
                    let lo = this.reduction_load(id, cols[2 * pair], i, false);
                    if cols[0] == cols[1] {
                        return this.splat_pair(lo);
                    }
                    let hi = this.reduction_load(id, cols[2 * pair + 1], i, false);
                    this.pair(lo, hi)
                };
                let mut term = load(plan.x.id, a);
                if let (Some(cols), Some(y)) = (b, plan.y) {
                    let rhs = load(y.id, cols);
                    term = plan
                        .term
                        .emit(this.b, this.arithmetic, term, rhs, [false; 2]);
                }
                let value = this.b.use_var(sum.value);
                let updated = this.combine(value, term, plan);
                this.b.def_var(sum.value, updated);
            }
            Some(())
        })?;
        for (pair, sum) in sums.into_iter().enumerate() {
            if group.result.is_none() {
                self.store_reduction(sum);
                continue;
            }
            let packed = self.b.use_var(sum.value);
            for (lane, value) in self.unpack_pair(packed).into_iter().enumerate() {
                self.checked(value, DOUBLE);
                self.store_column(group, [k, rows.end, address], 2 * pair + lane, value)?;
            }
        }
        self.write(group.output.id);
        // These bindings are visible to R even when there is no scalar tail.
        let last = self.b.use_var(sums[1].value);
        let last = self.b.ins().extractlane(last, 1);
        self.assign(plan.acc, &[], Number(last, DOUBLE))?;
        self.assign_integer(group.row, rows.end)
    }
}
