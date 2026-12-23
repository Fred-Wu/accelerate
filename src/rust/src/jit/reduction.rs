//! Ordered reductions over contiguous double inputs. Two adjacent rows can
//! share loads and products, but their contributions must enter the running
//! total in order. With independent columns each lane owns a whole result.
mod tiles;

use super::{
    DOUBLE, Emitter, Expr, I, I64, InstBuilder, Number, Slot, Stmt, UNBOUND, Value, lanes::Cells,
    simd,
};
use crate::{
    jit::dependence::{Effects, Selectors, coordinates},
    syntax::Sequence,
};
use coordinates::Column;
use std::mem::offset_of;

#[derive(Clone)]
struct Input<'a> {
    checks: coordinates::Checks<'a>,
    id: usize,
    column: Option<Column<'a>>,
    pitch: Option<(usize, Vec<&'a Expr>)>,
    flat: bool,
}

impl Input<'_> {
    fn selector(&self) -> Option<usize> {
        self.pitch
            .as_ref()
            .map(|(j, _)| *j)
            .or_else(|| self.column.and_then(Column::counter))
    }
}

struct Group<'a> {
    column: usize,
    row: usize,
    rows: &'a Sequence,
    seed: f64,
    output: Input<'a>,
    selectors: Selectors<'a>,
}

pub(super) struct Reduction<'a> {
    row: usize,
    acc: usize,
    product: bool,
    x: Input<'a>,
    y: Option<Input<'a>>,
    group: Option<Group<'a>>,
}

impl Emitter<'_, '_> {
    // Every row group can use a varying group column or a fixed
    // column expression. Check the latter against all writes in the nest.
    fn reduction_input<'a>(
        &self,
        id: usize,
        at: &'a [Expr],
        row: usize,
        [group, outer]: [Option<usize>; 2],
        effects: Effects,
        selectors: &mut Selectors<'a>,
    ) -> Option<Input<'a>> {
        if self.locals[id].kind != DOUBLE || self.locals[id].buffer.is_none() {
            return None;
        }
        let mut checks = coordinates::Checks::default();
        let mut pitch = None;
        let column = if matches!(at, [i] if checks.axis(i, row)) {
            None
        } else {
            let ordinary = coordinates::column(id, at, row, &mut checks, |j| {
                Some(j) == group || Some(j) == outer || self.locals[j].index.is_some()
            });
            let mut column = ordinary;
            if !matches!(ordinary, Some(Column::Index(_))) {
                // A residual or short group still has a live outer
                // counter. Preserve arbitrary fixed offsets when available.
                let live = self.locals.iter().enumerate().filter_map(|(id, local)| {
                    (ordinary.is_none() && local.index.is_some()).then_some(id)
                });
                for j in [group, outer].into_iter().flatten().chain(live) {
                    let mut candidate = coordinates::Checks::default();
                    if let Some((col, terms)) =
                        coordinates::guarded_column(id, at, row, j, &mut candidate)
                        && terms
                            .iter()
                            .all(|expr| selectors.collect(effects.with_counter(j), expr))
                    {
                        checks = candidate;
                        pitch = Some((j, terms));
                        column = Some(col);
                        break;
                    }
                }
            }
            let col = column?;
            let counter = pitch.as_ref().map(|(j, _)| *j).or_else(|| col.counter());
            if !(group.is_some() && counter == group)
                && !selectors.collect(effects, col.expression())
            {
                return None;
            }
            Some(col)
        };
        Some(Input {
            checks,
            id,
            column,
            pitch,
            flat: at.len() == 1,
        })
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
        let effects = Effects::inspect(std::slice::from_ref(body)).with_counter(id);
        let (row, update, group) = match body {
            Stmt::Block(stmts) if stmts.len() == 3 => {
                let [
                    Stmt::Set(s, at, Expr::Literal(seed, DOUBLE)),
                    Stmt::For(i, rows @ Sequence::Count(limit), inner),
                    Stmt::Set(dst, indices, Expr::Scalar(result)),
                ] = stmts.as_slice()
                else {
                    return None;
                };
                // Hoist the row count only if it is unchanged across columns.
                let mut selectors = Selectors::default();
                let fixed = selectors.collect(effects, limit);
                if !at.is_empty() || s != result || !fixed {
                    return None;
                }
                let output = self.reduction_input(
                    *dst,
                    indices,
                    id,
                    [None, outer],
                    effects,
                    &mut selectors,
                )?;
                let group = Group {
                    column: id,
                    row: *i,
                    rows,
                    seed: *seed,
                    output,
                    selectors,
                };
                (*i, inner.as_ref(), Some((*s, group)))
            }
            _ => (id, body, None),
        };
        let update = match update {
            Stmt::Block(stmts) if stmts.len() == 1 => &stmts[0],
            _ => update,
        };
        let Stmt::Set(acc, at, Expr::Binary(op, left, term)) = update else {
            return None;
        };
        if !at.is_empty()
            || !matches!(left.as_ref(), Expr::Scalar(s) if s == acc)
            || !matches!(op.as_str(), "+" | "*")
        {
            return None;
        }
        let mut group = match group {
            Some((s, g)) if s == *acc && matches!(self.locals[s].kind, DOUBLE | UNBOUND) => Some(g),
            None if self.locals[*acc].kind == DOUBLE
                || (outer.is_some() && self.locals[*acc].kind == UNBOUND) =>
            {
                None
            }
            _ => return None,
        };
        let column = group.as_ref().map(|g| g.column);
        let mut ungrouped = Selectors::default();
        let selectors = group
            .as_mut()
            .map(|g| &mut g.selectors)
            .unwrap_or(&mut ungrouped);
        let mut input = |expr: &'a Expr| {
            let Expr::Element(src, at) = expr else {
                return None;
            };
            self.reduction_input(*src, at, row, [column, outer], effects, selectors)
        };
        let (x, y) = match term.as_ref() {
            Expr::Binary(op, x, y) if op == "*" => (input(x)?, Some(input(y)?)),
            Expr::Call(target, args) => {
                let x = input(simd::square(target, args)?)?;
                (x.clone(), Some(x))
            }
            x => (input(x)?, None),
        };
        if !ungrouped.0.is_empty() {
            return None;
        }
        if column.is_some()
            && x.selector() != column
            && !y.as_ref().is_some_and(|y| y.selector() == column)
        {
            return None;
        }
        Some(Reduction {
            row,
            acc: *acc,
            product: op == "*",
            x,
            y,
            group,
        })
    }

    // Check the complete span before any packed load or store. Dimensions
    // are invocation data and may change on every use of the same kernel.
    fn reduction_base(
        &mut self,
        input: &Input<'_>,
        n: Value,
        group: Option<(usize, Value, Value)>,
    ) -> Option<(Value, Option<Value>)> {
        let Input {
            id, column, flat, ..
        } = *input;
        self.read(id);
        let dim = if column.is_some() {
            offset_of!(Slot, rows)
        } else {
            offset_of!(Slot, len)
        };
        let rows = self.dim(id, dim);
        if !flat || column.is_none() {
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, rows);
            self.guard(fits);
        }
        let Some(j) = column else {
            return Some((self.locals[id].buffer?.0, None));
        };
        let (start, stride) = if let Some((k, first, count)) = group
            && input.selector() == Some(k)
        {
            let cols = self.dim(id, offset_of!(Slot, cols));
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, cols);
            self.guard(fits);
            (
                self.b.ins().imul(first, rows),
                Some(self.b.ins().imul_imm_s(rows, 8)),
            )
        } else {
            (j.start(self, id)?, None)
        };
        if flat {
            // A linear slice can extend into the next physical column.
            // Its true bound is the end of the underlying binding.
            let base = if let (Some(_), Some((_, _, end))) = (stride, group) {
                let last = self.b.ins().iadd_imm_s(end, -1);
                self.b.ins().imul(last, rows)
            } else {
                start
            };
            let end = self.b.ins().iadd(base, n);
            let len = self.dim(id, offset_of!(Slot, len));
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, end, len);
            self.guard(fits);
        }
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

    fn combine(&mut self, acc: Value, term: Value, product: bool) -> Value {
        if product {
            self.b.ins().fmul(acc, term)
        } else {
            self.b.ins().fadd(acc, term)
        }
    }

    pub(super) fn reduction_prefix(
        &mut self,
        plan: Reduction,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let count = self.b.ins().isub(len, start);
        let width = if plan.group.is_some() { 4 } else { 2 };
        let (packed, mut limit) = self.full_groups(start, count, width);
        let rows = if let Some(group) = &plan.group {
            self.sequence_len(group.rows)?
        } else {
            len
        };
        let mut ranges = vec![(plan.row, rows)];
        if let Some(group) = &plan.group {
            ranges.push((group.column, len));
        }
        // Branch before calculating any base address. A mismatched
        // pitch may describe a valid slice in a different column.
        let mut skip = None;
        let mut require = |e: &mut Self, valid| {
            let (done, _) =
                skip.get_or_insert_with(|| (e.b.create_block(), super::variable(e.b, start)));
            e.loop_test(valid, *done);
        };
        let output = plan.group.as_ref().map(|g| &g.output);
        for input in [Some(&plan.x), plan.y.as_ref(), output]
            .into_iter()
            .flatten()
        {
            if let Some(valid) = input.checks.valid(self, &ranges)? {
                require(self, valid);
            }
            if let Some((_, pitches)) = &input.pitch {
                for pitch in pitches {
                    let fits = self.matching_pitch(input.id, pitch)?;
                    require(self, fits);
                }
            }
        }
        let elements = if let Some(group) = &plan.group {
            let (out, _) = self.reduction_base(&group.output, limit, None)?;
            // The last packed store follows the last selector evaluation.
            // Any scalar tail reads selectors afresh after the group.
            for &(id, at) in &group.selectors.0 {
                let address = self.address(id, at)?;
                let bytes = self.b.ins().isub(address, out);
                let cell = self.b.ins().ushr_imm_s(bytes, 3);
                let before = self.b.ins().icmp(I::UnsignedLessThan, cell, start);
                let last = self.b.ins().iadd_imm_s(limit, -1);
                let after = self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, cell, last);
                let clear = self.b.ins().bor(before, after);
                limit = self.b.ins().select(clear, limit, start);
            }
            // A group reads all four columns before storing. If an
            // earlier store feeds a later column, resume the original
            // traversal at the first conflicting group.
            let shared = [Some(&plan.x), plan.y.as_ref()]
                .into_iter()
                .flatten()
                .any(|input| input.id == group.output.id);
            let resume = shared.then(|| (self.b.create_block(), super::variable(self.b, start)));
            self.for_range(start, limit, 4, |this, k| {
                this.reduce_group(&plan, group, rows, k, (limit, out), resume.map(|r| r.0))?;
                if let Some((_, pos)) = resume {
                    let next = this.b.ins().iadd_imm_s(k, 4);
                    this.b.def_var(pos, next);
                }
                Some(())
            })?;
            if let Some((end, pos)) = resume {
                self.b.ins().jump(end, &[]);
                self.b.switch_to_block(end);
                limit = self.b.use_var(pos);
            }
            let columns = self.b.ins().isub(limit, start);
            self.b.ins().imul(rows, columns)
        } else {
            self.reduce_pairs(&plan, start, limit)?;
            packed
        };
        self.add_count(self.simd_elements, elements);
        if let Some((done, result)) = skip {
            self.b.def_var(result, limit);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            limit = self.b.use_var(result);
        }
        Some(limit)
    }

    // A single reduction can vectorise the term, never the fold.
    fn reduce_pairs(&mut self, plan: &Reduction, start: Value, limit: Value) -> Option<()> {
        let acc = plan.acc;
        self.read(acc);
        let (a, _) = self.reduction_base(&plan.x, limit, None)?;
        let b = match &plan.y {
            Some(y) => Some(self.reduction_base(y, limit, None)?.0),
            None => None,
        };
        let scalar = self.locals[acc].scalar;
        self.for_range(start, limit, 2, |this, i| {
            let offset = this.b.ins().imul_imm_s(i, 8);
            let mut load = |base| {
                let addr = this.b.ins().iadd(base, offset);
                this.load_cells(Cells::Pair(addr, 0))
            };
            let mut term = load(a);
            if let Some(b) = b {
                let rhs = load(b);
                term = this.b.ins().fmul(term, rhs);
            }
            let mut value = this.b.use_var(scalar);
            for item in this.unpack_pair(term) {
                value = this.combine(value, item, plan.product);
            }
            this.b.def_var(scalar, value);
            Some(())
        })?;
        // Addition and multiplication propagate every NaN to the result.
        let value = self.b.use_var(scalar);
        let result = self.checked(value, DOUBLE);
        self.assign(acc, &[], result)?;
        Some(())
    }

    fn reduce_group(
        &mut self,
        plan: &Reduction,
        group: &Group,
        rows: Value,
        k: Value,
        (limit, out): (Value, Value),
        resume: Option<super::Block>,
    ) -> Option<()> {
        // Two independent vector accumulators. Compute column addresses
        // once per group, sharing the row load for a fixed input column.
        let mut bases = |input| {
            let (base, stride) =
                self.reduction_base(input, rows, Some((group.column, k, limit)))?;
            Some(self.column_bases(base, stride))
        };
        let a = bases(&plan.x)?;
        let b = match &plan.y {
            Some(y) => Some(bases(y)?),
            None => None,
        };
        let initial = self.b.ins().f64const(group.seed);
        let initial = self.splat_pair(initial);
        let bytes = self.b.ins().imul_imm_s(k, 8);
        let address = self.b.ins().iadd(out, bytes);
        if let Some(resume) = resume {
            let size = self.b.ins().imul_imm_s(rows, 8);
            for (input, columns) in [(Some(&plan.x), Some(a)), (plan.y.as_ref(), b)] {
                if !input.is_some_and(|v| v.id == group.output.id) {
                    continue;
                }
                for (q, base) in columns?.into_iter().enumerate().skip(1) {
                    let end = self.b.ins().iadd(base, size);
                    let earlier = self.b.ins().iadd_imm_s(address, 8 * q as i64);
                    let before = self.b.ins().icmp(I::UnsignedLessThanOrEqual, end, address);
                    let after = self
                        .b
                        .ins()
                        .icmp(I::UnsignedGreaterThanOrEqual, base, earlier);
                    let clear = self.b.ins().bor(before, after);
                    self.loop_test(clear, resume);
                }
            }
        }
        let sums = [0, 16].map(|offset| {
            let acc = self.accumulator(Cells::Pair(address, offset));
            self.b.def_var(acc.value, initial);
            acc
        });
        let zero = self.b.ins().iconst(I64, 0);
        self.nonempty_range(zero, rows, 1, |this, i| {
            let offset = this.b.ins().imul_imm_s(i, 8);
            for (pair, sum) in sums.into_iter().enumerate() {
                let mut load = |cols: [Value; 4]| {
                    let lo = this.b.ins().iadd(cols[2 * pair], offset);
                    let lo = this.load_cells(Cells::Scalar(lo, 0));
                    if cols[0] == cols[1] {
                        return this.splat_pair(lo);
                    }
                    let hi = this.b.ins().iadd(cols[2 * pair + 1], offset);
                    let hi = this.load_cells(Cells::Scalar(hi, 0));
                    this.pair(lo, hi)
                };
                let mut term = load(a);
                if let Some(b) = b {
                    let rhs = load(b);
                    term = this.b.ins().fmul(term, rhs);
                }
                let value = this.b.use_var(sum.value);
                let updated = this.combine(value, term, plan.product);
                this.b.def_var(sum.value, updated);
            }
            Some(())
        })?;
        for sum in sums {
            self.store_reduction(sum);
        }
        self.write(group.output.id);
        // These bindings are visible to R even when there is no scalar tail.
        let last = self.b.use_var(sums[1].value);
        let last = self.b.ins().extractlane(last, 1);
        self.assign(plan.acc, &[], Number(last, DOUBLE))?;
        self.assign_integer(group.row, rows)
    }
}
