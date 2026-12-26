//! Ordered reductions over contiguous double inputs. Two adjacent rows can
//! share loads and products, but their contributions must enter the running
//! total in order. With independent columns each lane owns a whole result.
mod extrema;
mod ordered;
mod tiles;
pub(super) use ordered::{Fold, same_cell};

use super::{
    DOUBLE, Emitter, Expr, I, I64, InstBuilder, Number, Slot, Stmt, UNBOUND, Value, lanes::Cells,
    simd,
};
use crate::{
    jit::dependence::{Effects, Selectors},
    syntax::Sequence,
};
use std::mem::offset_of;

#[derive(Clone, Copy)]
struct Input {
    id: usize,
    column: Option<usize>,
}

struct Group<'a> {
    column: usize,
    row: usize,
    rows: &'a Sequence,
    seed: f64,
    output: Input,
    selectors: Selectors<'a>,
}

pub(super) struct Reduction<'a> {
    acc: usize,
    product: bool,
    subtract: bool,
    contract: bool,
    x: Input,
    y: Option<Input>,
    group: Option<Group<'a>>,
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
        if self.locals[id].kind != DOUBLE || self.locals[id].buffer.is_none() {
            return None;
        }
        let column = match at {
            [Expr::Scalar(i)] if *i == row => None,
            [Expr::Scalar(i), Expr::Scalar(j)] if *i == row => {
                if Some(*j) != group && Some(*j) != outer && self.locals[*j].index.is_none() {
                    return None;
                }
                Some(*j)
            }
            _ => return None,
        };
        Some(Input { id, column })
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
                let fixed = selectors.collect(Effects::inspect(stmts).with_counter(id), limit);
                if !at.is_empty() || s != result || !fixed {
                    return None;
                }
                let output = self.reduction_input(*dst, indices, id, None, outer)?;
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
        let Stmt::Set(acc, at, rhs) = update else {
            return None;
        };
        if !at.is_empty() {
            return None;
        }
        let (op, term) = super::arithmetic::accumulator_term(rhs, *acc)?;
        let group = match group {
            Some((s, g)) if s == *acc && matches!(self.locals[s].kind, DOUBLE | UNBOUND) => Some(g),
            None if self.locals[*acc].kind == DOUBLE
                || (outer.is_some() && self.locals[*acc].kind == UNBOUND) =>
            {
                None
            }
            _ => return None,
        };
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
        let (x, y) = match term {
            Expr::Binary(op, x, y) if op == "*" => (input(x)?, Some(input(y)?)),
            Expr::Call(target, args) => {
                let x = input(simd::square(target, args)?)?;
                (x, Some(x))
            }
            x => (input(x)?, None),
        };
        let terms = 1 + usize::from(y.is_some());
        if (outer.is_none() && !super::range::worth_packing(self.single_span, terms, terms))
            || (column.is_some() && x.column != column && !y.is_some_and(|y| y.column == column))
        {
            return None;
        }
        Some(Reduction {
            acc: *acc,
            product: op == "*",
            subtract: op == "-",
            contract: super::arithmetic::multiply(term),
            x,
            y,
            group,
        })
    }

    // Check the complete span before any packed load or store. Dimensions
    // are invocation data and may change on every use of the same kernel.
    fn reduction_base(
        &mut self,
        input: Input,
        n: Value,
        group: Option<(usize, Value, Value)>,
    ) -> Option<(Value, Option<Value>)> {
        let Input { id, column } = input;
        self.read(id);
        let dim = if column.is_some() {
            offset_of!(Slot, rows)
        } else {
            offset_of!(Slot, len)
        };
        let rows = self.dim(id, dim);
        let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, rows);
        self.guard(fits);
        let Some(j) = column else {
            return Some((self.locals[id].buffer?.0, None));
        };
        let (col, stride) = if let Some((k, first, count)) = group
            && j == k
        {
            let cols = self.dim(id, offset_of!(Slot, cols));
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, cols);
            self.guard(fits);
            (first, Some(self.b.ins().imul_imm_s(rows, 8)))
        } else {
            (
                self.subscript(&Expr::Scalar(j), id, offset_of!(Slot, cols))?,
                None,
            )
        };
        let start = self.b.ins().imul(col, rows);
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
        if plan.product {
            self.b.ins().fmul(acc, term)
        } else {
            self.sum(acc, term, plan.subtract, [false, plan.contract])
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
        let elements = if let Some(group) = &plan.group {
            let rows = self.sequence_len(group.rows)?;
            // A zero-row fold still stores its seed for each column. Let
            // the original column loop do that without reading the inputs.
            let done = self.b.create_block();
            let processed = super::variable(self.b, start);
            self.loop_test(rows, done);
            let (out, _) = self.reduction_base(group.output, limit, None)?;
            // A conflicting count must be re-evaluated by the original
            // column loop. No group stores have executed at this point.
            for &(id, at) in &group.selectors.0 {
                let address = self.address(id, at)?;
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
                this.reduce_group(&plan, group, rows, k, limit, out)
            })?;
            self.b.def_var(processed, limit);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            limit = self.b.use_var(processed);
            let columns = self.b.ins().isub(limit, start);
            self.b.ins().imul(rows, columns)
        } else {
            self.reduce_pairs(&plan, start, limit)?;
            packed
        };
        self.add_count(self.simd_elements, elements);
        Some(limit)
    }

    // Ordered reductions pack only the term. Relaxed sums also pack the fold.
    fn reduce_pairs(&mut self, plan: &Reduction, start: Value, limit: Value) -> Option<()> {
        let acc = plan.acc;
        self.read(acc);
        let (a, _) = self.reduction_base(plan.x, limit, None)?;
        let b = match plan.y {
            Some(y) => Some(self.reduction_base(y, limit, None)?.0),
            None => None,
        };
        let scalar = self.locals[acc].scalar;
        if self.arithmetic == super::Arithmetic::Relaxed && !plan.product {
            let seed = self.b.use_var(scalar);
            let result = self.sum_pairs(start, limit, &[seed], |this, i| {
                Some(vec![(
                    this.column_term(a, b, i, true),
                    plan.contract,
                    plan.subtract,
                )])
            })?[0];
            let result = self.checked(result, DOUBLE);
            return self.assign(acc, &[], result);
        }
        self.for_range(start, limit, 2, |this, i| {
            let term = this.column_term(a, b, i, true);
            let mut value = this.b.use_var(scalar);
            for item in this.ordered_items(term, None, !plan.product && plan.contract) {
                value = this.combine(value, item, plan);
            }
            this.b.def_var(scalar, value);
            Some(())
        })?;
        // These operations propagate every NaN to the result.
        let value = self.b.use_var(scalar);
        let result = self.checked(value, DOUBLE);
        self.assign(acc, &[], result)?;
        Some(())
    }

    fn column_term(&mut self, a: Value, b: Option<Value>, row: Value, pair: bool) -> Value {
        let offset = self.b.ins().imul_imm_s(row, 8);
        let mut load = |base| {
            let addr = self.b.ins().iadd(base, offset);
            self.load_cells(if pair {
                Cells::Pair(addr, 0)
            } else {
                Cells::Scalar(addr, 0)
            })
        };
        let term = load(a);
        if let Some(b) = b {
            let rhs = load(b);
            self.b.ins().fmul(term, rhs)
        } else {
            term
        }
    }

    fn reduce_group(
        &mut self,
        plan: &Reduction,
        group: &Group,
        rows: Value,
        k: Value,
        limit: Value,
        out: Value,
    ) -> Option<()> {
        // Two independent vector accumulators. Compute column addresses
        // once per group, sharing the row load for a fixed input column.
        let mut bases = |input| {
            let (base, stride) =
                self.reduction_base(input, rows, Some((group.column, k, limit)))?;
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
        if self.arithmetic == super::Arithmetic::Relaxed && !plan.product {
            let zero = self.b.ins().iconst(I64, 0);
            let even = self.b.ins().band_imm_s(rows, -2);
            let values = self.sum_pairs(zero, even, &[initial; 4], |this, i| {
                Some(
                    (0..4)
                        .map(|j| {
                            (
                                this.column_term(a[j], b.map(|x| x[j]), i, true),
                                plan.contract,
                                plan.subtract,
                            )
                        })
                        .collect(),
                )
            })?;
            let sums = values
                .into_iter()
                .map(|x| super::variable(self.b, x))
                .collect::<Vec<_>>();
            let done = self.b.create_block();
            let odd = self.b.ins().band_imm_s(rows, 1);
            self.loop_test(odd, done);
            for (j, &sum) in sums.iter().enumerate() {
                let term = self.column_term(a[j], b.map(|x| x[j]), even, false);
                let prior = self.b.use_var(sum);
                let value = self.combine(prior, term, plan);
                self.b.def_var(sum, value);
            }
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            for (j, &sum) in sums.iter().enumerate() {
                let value = self.b.use_var(sum);
                self.checked(value, DOUBLE);
                self.store_cells(Cells::Scalar(address, 8 * j as i32), value);
            }
            self.write(group.output.id);
            let last = self.b.use_var(sums[3]);
            self.assign(plan.acc, &[], Number(last, DOUBLE))?;
            return self.assign_integer(group.row, rows);
        }
        let initial = self.splat_pair(initial);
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
                let updated = this.combine(value, term, plan);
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
