//! Split a triangular update into a narrow dependency band and a
//! rectangle whose cells consume the completed pivots in source order.
use super::{
    COLUMNS, DOUBLE, Effects, Emitter, Expr, HOST, I, I64, Inputs, InstBuilder, Items, Passes,
    Selectors, Sequence, Source, Stmt, UNBOUND, Update, Value,
};
use crate::ir::{Op, cell, fixed_sequence, statements};
use crate::jit::{
    F, INTEGER, Variable,
    bounds::{literal, shifted, split_shift},
    lanes::Cells,
    variable,
};

pub(in crate::jit) struct Triangle<'a> {
    update: Update<'a>,
    second: &'a Sequence,
    column_first: bool,
    k: usize,
    edge: &'a Expr,
    upper: bool,
    setup: &'a [Stmt],
    test: Option<&'a Expr>,
    sparse: bool,
    shared_diagonal: bool,
}

pub(super) fn same_bound(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Scalar(i), Expr::Scalar(j)) => i == j,
        (Expr::Size(f, i), Expr::Size(g, j)) => f == g && i == j,
        _ => literal(a).is_some() && literal(a) == literal(b),
    }
}

impl Emitter<'_, '_> {
    // Explicit seq() steps can return double counters. Restrict them
    // to integer endpoints and a literal unit step.
    fn triangle_axis(&self, seq: &Sequence) -> bool {
        match seq {
            Sequence::Range(..) | Sequence::Count(_) | Sequence::Seq { by: None, .. } => true,
            Sequence::Seq {
                from,
                to,
                by: Some(step),
                ..
            } => {
                let unit = match step {
                    Expr::Literal(1., INTEGER) => true,
                    Expr::Unary(op, x) => {
                        *op == Op::Sub && matches!(&**x, Expr::Literal(1., INTEGER))
                    }
                    _ => false,
                };
                unit && [from, to]
                    .iter()
                    .all(|x| self.integer_expr(x) || matches!(x, Expr::Size(..)))
            }
            _ => false,
        }
    }

    pub(in crate::jit) fn triangle<'a>(
        &self,
        outer: usize,
        seq: &Sequence,
        body: &'a Stmt,
    ) -> Option<Triangle<'a>> {
        if self.prefer_indexed()
            || self.checked_path
            || self.counts.is_some()
            || !self.triangle_axis(seq)
        {
            return None;
        }
        let [Stmt::For(mid, second, inner)] = statements(body) else {
            return None;
        };
        let effects = Effects::inspect(statements(body)).with_counter(outer);
        if !self.triangle_axis(second) || !fixed_sequence(second, effects) {
            return None;
        }
        let (last, setup) = statements(inner).split_last()?;
        let (test, rows) = match last {
            Stmt::If(test, yes, None) => (Some(test), yes.as_ref()),
            _ => (None, last),
        };
        let [Stmt::For(i, range, body)] = statements(rows) else {
            return None;
        };
        let i = *i;
        let [store @ Stmt::Set(dst, at, _)] = statements(body) else {
            return None;
        };
        let dst = *dst;
        let column_first = matches!(at.as_slice(), [_, Expr::Scalar(c)] if *c == outer);
        let (k, j, passes) = if column_first {
            (*mid, outer, second)
        } else {
            (outer, *mid, seq)
        };
        if !cell(at, i, j)
            || i == j
            || i == k
            || k == j
            || [i, j, k].contains(&dst)
            || self.locals[dst].kind != DOUBLE
        {
            return None;
        }
        // The variable endpoint must be adjacent to the current pivot.
        const ONE: Expr = Expr::Literal(1., INTEGER);
        let integer_endpoint = |x: &Expr| {
            if let Expr::Binary(_, a, b) = x
                && shifted(x).is_some_and(|(counter, _)| counter == k)
            {
                return matches!(&**a, Expr::Literal(_, INTEGER))
                    || matches!(&**b, Expr::Literal(_, INTEGER));
            }
            self.integer_expr(x) || matches!(x, Expr::Size(..))
        };
        let (from, to) = match range {
            Sequence::Range(a, b)
            | Sequence::Seq {
                from: a,
                to: b,
                by: None,
                ..
            } => (a, b),
            Sequence::Count(limit) => (&ONE, limit),
            Sequence::Seq {
                from,
                to,
                by: Some(Expr::Literal(1., INTEGER)),
                ..
            } if integer_endpoint(from) && integer_endpoint(to) => (from, to),
            _ => return None,
        };
        let (upper, edge) = if shifted(from) == Some((k, 1)) {
            (false, to)
        } else if shifted(to) == Some((k, -1)) {
            (true, from)
        } else {
            return None;
        };
        if !effects.invariant(edge) {
            return None;
        }
        // Either use b[k,j] directly or save it, optionally normalising
        // it first. The stored value must be the one used in every row.
        let pivot = |v: &Expr| matches!(v, Expr::Element(id, at) if *id == dst && cell(at, k, j));
        let mut shared_diagonal = false;
        let mut normalize = |x: &Expr| {
            crate::ir::arithmetic_cost(x, &mut |src, at| {
                if src == dst {
                    let diagonal = cell(at, k, k);
                    shared_diagonal |= diagonal;
                    return diagonal || cell(at, k, j);
                }
                !effects.writes(src)
                    && self.locals[src].buffer.is_some()
                    && (cell(at, k, k) || matches!(at, [Expr::Scalar(r)] if *r == k))
            })
        };
        let saved = match setup {
            [] => None,
            [Stmt::Set(id, at, x)] if *id == dst && cell(at, k, j) => {
                normalize(x)?;
                None
            }
            [Stmt::Set(t, out, x), rest @ ..]
                if out.is_empty()
                    && ![dst, i, j, k].contains(t)
                    && matches!(self.locals[*t].kind, UNBOUND | DOUBLE)
                    && self.locals[*t].index.is_none() =>
            {
                match rest {
                    [] if pivot(x) => (),
                    [Stmt::Set(id, at, Expr::Scalar(value))]
                        if *id == dst && cell(at, k, j) && t == value =>
                    {
                        normalize(x)?;
                    }
                    _ => return None,
                }
                Some(*t)
            }
            _ => return None,
        };
        let sparse = match test {
            None => false,
            Some(Expr::Binary(op, a, b))
                if *op == Op::Ne
                    && literal(b) == Some(0)
                    && (matches!(&**a, Expr::Scalar(t) if Some(*t) == saved) || pivot(a)) =>
            {
                true
            }
            Some(Expr::Binary(op, a, b))
                if *op == if upper { Op::Gt } else { Op::Lt }
                    && matches!(&**a, Expr::Scalar(r) if *r == k)
                    && same_bound(b, edge) =>
            {
                false
            }
            _ => return None,
        };
        // A skipped update must not force a new bound. Accept bounds
        // that were already read to construct the pass range.
        if sparse && literal(edge).is_none() && !matches!(edge, Expr::Size(_, id) if *id == dst) {
            let limit = match passes {
                Sequence::Count(n) | Sequence::Range(_, n) | Sequence::Seq { to: n, .. } => n,
                _ => return None,
            };
            if !same_bound(edge, split_shift(limit).0) {
                return None;
            }
        }
        let at = [Expr::Scalar(k), Expr::Scalar(j)];
        let input = saved.map(|t| (t, dst, at.as_slice()));
        let Inputs {
            sources,
            bindings,
            pairs,
        } = self.panel_inputs(store, [i, j, dst], Some(k), None, input, true)?;
        if sources[dst] != Some(Source::Cell)
            || !sources
                .iter()
                .zip(&bindings)
                .any(|(s, &id)| id == dst && *s == Some(Source::PassByColumn))
            || !sources
                .iter()
                .any(|s| matches!(s, Some(Source::RowByPass | Source::PassByRow)))
            || sources[j] == Some(Source::ColumnByPass)
        {
            return None;
        }
        let update = Update {
            i,
            j,
            dst,
            rows: range,
            selectors: Selectors::default(),
            repeat: None,
            prefix: &[],
            store,
            sources,
            bindings,
            pairs,
            block_rows: true,
        };
        Some(Triangle {
            update,
            k,
            second,
            column_first,
            edge,
            upper,
            setup,
            test,
            sparse,
            shared_diagonal,
        })
    }

    pub(in crate::jit) fn emit_triangle(
        &mut self,
        mut triangle: Triangle,
        start: Value,
        outer: (Value, Items),
        fallback: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let Triangle {
            update: ref mut plan,
            k,
            second,
            column_first,
            upper,
            edge,
            setup,
            test,
            sparse,
            shared_diagonal,
        } = triangle;
        let ordinary = self.b.create_block();
        let zero = self.b.ins().iconst(I64, 0);
        let full = self.b.ins().icmp(I::Equal, start, zero);
        self.loop_test(full, ordinary);
        let inner = self.sequence(second)?;
        self.loop_test(inner.0, ordinary);
        let (passes, columns) = if column_first {
            (inner, outer)
        } else {
            (outer, inner)
        };
        let (len, Items::Indices { first, stride, .. }) = passes else {
            return None;
        };
        // A product can share coefficients even when its entire
        // triangle fits in a single pivot block.
        let product = plan.packed_product(self.initial_slots);
        let band = product
            .filter(|_| !sparse)
            .and_then(|p| p.band_setup(k, plan.j, setup));
        let minimum = if product.is_some() {
            super::PASS_BATCH
        } else if upper && !sparse {
            320
        } else {
            128
        };
        let enough = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, len, minimum);
        self.loop_test(enough, ordinary);
        let direction = self
            .b
            .ins()
            .icmp_imm_s(I::Equal, stride, if upper { -1 } else { 1 });
        self.loop_test(direction, ordinary);
        let (
            cols,
            Items::Indices {
                first: left,
                stride,
                ..
            },
        ) = columns
        else {
            return None;
        };
        let forward = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
        self.loop_test(forward, ordinary);
        let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, left, 0);
        self.loop_test(positive, ordinary);
        let left = self.b.ins().iadd_imm_s(left, -1);
        let right = self.b.ins().iadd(left, cols);
        let edge = self.sequence_value(edge)?;
        let edge = self.exact_integer(edge)?;
        let valid = self.b.ins().icmp_imm_s(I::SignedGreaterThan, edge, 0);
        self.loop_test(valid, ordinary);
        let (lo, hi) = if upper {
            (self.b.ins().isub(first, len), first)
        } else {
            let lo = self.b.ins().iadd_imm_s(first, -1);
            (lo, self.b.ins().iadd(lo, len))
        };
        let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThanOrEqual, lo, 0);
        self.loop_test(positive, ordinary);
        // seq_len(k - 1L) visits no rows at pivot one. The colon
        // range 1L:(k - 1L) instead visits 1 and 0 at that pivot.
        let empty_count = upper && plan.rows.can_be_empty();
        let allow_empty = empty_count || (test.is_some() && !sparse);
        let fits = if upper {
            let limit = if allow_empty {
                self.b.ins().iadd_imm_s(edge, -1)
            } else {
                edge
            };
            self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, lo, limit)
        } else {
            self.b.ins().icmp(
                if allow_empty {
                    I::UnsignedLessThanOrEqual
                } else {
                    I::UnsignedLessThan
                },
                hi,
                edge,
            )
        };
        self.loop_test(fits, ordinary);
        let outer = if upper {
            self.b.ins().iadd_imm_s(edge, -1)
        } else {
            edge
        };
        // Columns holding coefficients or a shared diagonal must be
        // disjoint from every output column. Transposed coefficients
        // cover the row interval, which also contains the diagonal.
        let transposed = plan.sources[plan.i] == Some(Source::PassByRow);
        if shared_diagonal || transposed || plan.sources[plan.i] == Some(Source::RowByPass) {
            let (first, last) = if !transposed {
                (lo, hi)
            } else if upper {
                (outer, hi)
            } else {
                (lo, edge)
            };
            let before = self.b.ins().icmp(I::UnsignedLessThanOrEqual, last, left);
            let after = self.b.ins().icmp(I::UnsignedLessThanOrEqual, right, first);
            let separate = self.b.ins().bor(before, after);
            self.loop_test(separate, ordinary);
        }
        self.matrix_span(plan.dst, hi, right);
        let depth = if band.is_some() {
            HOST.band
        } else {
            HOST.passes
        };
        let step = self.b.ins().iconst(I64, depth);
        let last_position = variable(self.b, zero);
        self.block_range(zero, len, step, |this, (from, to)| {
            let (start, end) = if upper {
                (this.b.ins().isub(hi, to), this.b.ins().isub(hi, from))
            } else {
                (this.b.ins().iadd(lo, from), this.b.ins().iadd(lo, to))
            };
            let pass = Passes {
                id: k,
                start,
                end,
                reverse: upper,
            };
            // Include the odd row in the band, so every remaining row
            // can be paired without recomputing a saved scalar.
            let (bottom, top) = if upper { (start, outer) } else { (outer, end) };
            let size = this.b.ins().isub(bottom, top);
            let even = this.b.ins().band_imm_s(size, -2);
            let (top_row, bottom_row) = if upper {
                (outer, this.b.ins().iadd(outer, even))
            } else {
                (this.b.ins().isub(outer, even), outer)
            };
            let bulk = product.map(|product| {
                let defer = this.packable(
                    product,
                    top_row..bottom_row,
                    left..right,
                    pass,
                    sparse,
                    crate::ir::cost::MIN_UPDATE_DEPTH,
                );
                // The final block may consist entirely of dependent rows.
                // Keep sharing each coefficient across the right-hand sides
                // even when there is no rectangle left to pack.
                let defer = if band.is_some() {
                    let many = this
                        .b
                        .ins()
                        .icmp_imm_s(I::UnsignedGreaterThanOrEqual, cols, 16);
                    let pivots = this.b.ins().isub(end, start);
                    let enough = this
                        .b
                        .ins()
                        .icmp_imm_s(I::UnsignedGreaterThanOrEqual, pivots, 8);
                    let dense = this.b.ins().band(many, enough);
                    this.b.ins().bor(defer, dense)
                } else {
                    defer
                };
                (product, defer)
            });
            // Empty columns at either edge can dominate the early steps
            // of a sparse solve. Divide just the active range among jobs.
            let span = (sparse && bulk.is_some())
                .then(|| (variable(this.b, right), variable(this.b, left)));
            // Keep the final group in the checked loop to publish R
            // bindings. Workers can prepare whole dense groups when
            // they also own the corresponding rectangular update.
            let begin = if !sparse && let Some((_, defer)) = bulk {
                let count = this.b.ins().iadd_imm_s(cols, -1);
                let (_, split) = this.full_groups(left, count, COLUMNS);
                let begin = if band.is_some() {
                    let (_, aligned) =
                        this.full_groups(left, count, super::packed::BAND_COLUMNS as i64);
                    this.b.ins().select(defer, aligned, split)
                } else {
                    split
                };
                let ready = this.b.create_block();
                let band_only = this.b.ins().icmp_imm_s(I::Equal, even, 0);
                let grouped = this.b.ins().bor(defer, band_only);
                this.loop_test(grouped, ready);
                let rows = if upper {
                    this.b.ins().iadd_imm_s(end, -1)
                } else {
                    edge
                };
                // A guarded final pivot at the lower edge performs only
                // its setup. Its coefficient column need not exist.
                let limit = if !upper && allow_empty {
                    let last = this.b.ins().iadd_imm_s(edge, -1);
                    this.b.ins().umin(end, last)
                } else {
                    end
                };
                this.update_spans(plan, rows, right, Some(Passes { end: limit, ..pass }))?;
                if band.is_some() {
                    let local = this.b.create_block();
                    this.b.ins().brif(defer, ready, &[], local, &[]);
                    this.b.switch_to_block(local);
                }
                this.for_range(left, split, COLUMNS, |this, j| {
                    this.each_pass(pass, |this, pivot| {
                        let (first, last) = if upper {
                            (bottom_row, pivot)
                        } else {
                            (this.b.ins().iadd_imm_s(pivot, 1), top_row)
                        };
                        this.update_panel(plan, first..last, j, COLUMNS, Some(pivot), setup)?;
                        let count = this.b.ins().isub(last, first);
                        let paired = this.b.ins().band_imm_s(count, -2);
                        let rows = this.b.ins().iadd(paired, even);
                        let total = this.b.ins().imul_imm_s(rows, COLUMNS);
                        this.add_count(this.simd_elements, total);
                        Some(())
                    })
                })?;
                this.b.ins().jump(ready, &[]);
                this.b.switch_to_block(ready);
                this.b.ins().select(grouped, begin, left)
            } else {
                left
            };
            let pending = variable(this.b, begin);
            // A zero pivot leaves the entire column unchanged. With no
            // pivot writes a full strip of zeros skips every row update.
            let skip_zeros = sparse
                && (setup.is_empty() || matches!(setup, [Stmt::Set(_, at, _)] if at.is_empty()));
            this.nonempty_range(begin, right, 1, |this, j| {
                let active = variable(this.b, zero);
                let checked = this.b.create_block();
                if skip_zeros {
                    // Run the last column normally to publish saved scalars.
                    let passes = this.b.ins().isub(end, start);
                    let full = this.b.ins().icmp(I::Equal, passes, step);
                    let last = this.b.ins().iadd_imm_s(right, -1);
                    let earlier = this.b.ins().icmp(I::UnsignedLessThan, j, last);
                    let inspect = this.b.ins().band(full, earlier);
                    let visit = this.b.create_block();
                    this.loop_test(inspect, visit);
                    let all = this.zero_pivots(plan.dst, start, j);
                    this.b.ins().brif(all, checked, &[], visit, &[]);
                    this.b.switch_to_block(visit);
                }
                this.each_pass(pass, |this, pivot| {
                    let col = this.b.ins().iadd_imm_s(j, 1);
                    this.assign_integer(plan.j, col)?;
                    this.block(setup, None)?;
                    let skip = this.b.create_block();
                    if let Some(test) = test {
                        let yes = this.condition(test)?;
                        this.loop_test(yes, skip);
                    }
                    // A zero count still executes the pivot setup and
                    // binds the counter, without touching a coefficient.
                    let bind = empty_count.then(|| this.b.create_block());
                    if let Some(bind) = bind {
                        this.loop_test(pivot, bind);
                    }
                    // Guard only rows and coefficients actually consumed.
                    // A skipped pivot need not have a coefficient column.
                    let rows = if upper { pivot } else { edge };
                    let end = this.b.ins().iadd_imm_s(pivot, 1);
                    this.update_spans(plan, rows, col, Some(Passes { end, ..pass }))?;
                    this.count_one(active);
                    let (first, last) = if upper {
                        (bottom_row, pivot)
                    } else {
                        (this.b.ins().iadd_imm_s(pivot, 1), top_row)
                    };
                    this.update_panel(plan, first..last, j, 1, Some(pivot), &[])?;
                    let n = this.b.ins().isub(last, first);
                    let count = this.b.ins().band_imm_s(n, -2);
                    this.add_count(this.simd_elements, count);
                    this.write(plan.dst);
                    if let Some(bind) = bind {
                        this.b.ins().jump(bind, &[]);
                        this.b.switch_to_block(bind);
                    }
                    if upper && sparse {
                        // The last executed row loop can belong to an earlier
                        // column. Compare positions in the original R order.
                        let prior = this.b.use_var(last_position);
                        let rank = this.b.ins().isub(hi, pivot);
                        let pos = if column_first {
                            let col = this.b.ins().imul(j, len);
                            this.b.ins().iadd(col, rank)
                        } else {
                            rank
                        };
                        let later = this.b.ins().icmp(I::UnsignedGreaterThanOrEqual, pos, prior);
                        this.loop_test(later, skip);
                        this.b.def_var(last_position, pos);
                    }
                    if empty_count {
                        this.finish_count(plan.i, pivot)?;
                    } else {
                        this.assign_integer(plan.i, if upper { pivot } else { edge })?;
                    }
                    this.b.ins().jump(skip, &[]);
                    this.b.switch_to_block(skip);
                    Some(())
                })?;
                this.b.ins().jump(checked, &[]);
                this.b.switch_to_block(checked);
                let done = this.b.create_block();
                let count = this.b.use_var(active);
                this.loop_test(even, done);
                let total = this.b.ins().imul(even, count);
                this.add_count(this.simd_elements, total);
                if let Some((first, last)) = span {
                    let start = this.b.use_var(first);
                    let end = this.b.use_var(last);
                    let begin = this.b.ins().umin(start, j);
                    let next = this.b.ins().iadd_imm_s(j, 1);
                    let start = this.b.ins().select(count, begin, start);
                    let end = this.b.ins().select(count, next, end);
                    this.b.def_var(first, start);
                    this.b.def_var(last, end);
                }
                if let Some((_, defer)) = bulk {
                    let now = this.b.create_block();
                    this.b.ins().brif(defer, done, &[], now, &[]);
                    this.b.switch_to_block(now);
                }
                this.finish_triangle_columns(
                    plan,
                    pass,
                    (top_row, bottom_row),
                    (j, right),
                    pending,
                    sparse.then_some(count),
                )?;
                this.b.ins().jump(done, &[]);
                this.b.switch_to_block(done);
                Some(())
            })?;
            if let Some((product, defer)) = bulk {
                let done = this.b.create_block();
                this.loop_test(defer, done);
                let cols = if let Some((first, last)) = span {
                    let start = this.b.use_var(first);
                    let end = this.b.use_var(last);
                    let any = this.b.ins().icmp(I::UnsignedLessThan, start, end);
                    this.loop_test(any, done);
                    start..end
                } else {
                    left..right
                };
                this.packed_update(product, top_row..bottom_row, cols, pass, sparse, band)?;
                this.b.ins().jump(done, &[]);
                this.b.switch_to_block(done);
            }
            Some(())
        })?;
        let last = if upper {
            self.b.ins().iadd_imm_s(lo, 1)
        } else {
            hi
        };
        self.assign_integer(k, last)?;
        self.update_fallback(ordinary, fallback)
    }

    // The caller has established a full strip of consecutive pivot rows.
    // Both signs of zero compare equal. A NaN takes the checked pivot path.
    fn zero_pivots(&mut self, dst: usize, start: Value, j: Value) -> Value {
        let ptr = self.matrix_address(dst, start, j);
        let zero = self.b.ins().f64const(0.);
        let zeros = self.splat_pair(zero);
        let first = self.load_cells(Cells::Pair(ptr, 0));
        let mut empty = self.b.ins().fcmp(F::Equal, first, zeros);
        for row in (2..HOST.passes).step_by(2) {
            let pair = self.load_cells(Cells::Pair(ptr, row as i32 * 8));
            let eq = self.b.ins().fcmp(F::Equal, pair, zeros);
            empty = self.b.ins().band(empty, eq);
        }
        self.b.ins().vall_true(empty)
    }

    // Defer consecutive complete columns until four can share the same
    // row input. A skipped pivot ends the group.
    fn finish_triangle_columns(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        (top, bottom): (Value, Value),
        (j, right): (Value, Value),
        pending: Variable,
        active: Option<Value>,
    ) -> Option<()> {
        let done = self.b.create_block();
        let passes = self.b.ins().isub(pass.end, pass.start);
        let count = active.unwrap_or(passes);
        let j0 = self.b.use_var(pending);
        let next = self.b.ins().iadd_imm_s(j, 1);
        let dense = self.b.ins().icmp(I::Equal, count, passes);
        let width = self.b.ins().isub(next, j0);
        let four = self.b.ins().icmp_imm_s(I::Equal, width, COLUMNS);
        let full = self.b.ins().band(dense, four);
        let partial = self.b.create_block();
        self.loop_test(full, partial);
        self.count_one(self.blocked_panels);
        self.register_panel(plan, pass, j0, top, bottom, COLUMNS)?;
        self.b.def_var(pending, next);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(partial);
        let more = self.b.ins().icmp(I::UnsignedLessThan, next, right);
        let defer = self.b.ins().band(dense, more);
        let partial_branch = self.b.create_block();
        self.b.ins().brif(defer, done, &[], partial_branch, &[]);
        self.b.switch_to_block(partial_branch);
        self.b.def_var(pending, next);
        let stop = self.b.ins().select(dense, next, j);
        self.for_range(j0, stop, 1, |this, column| {
            this.count_one(this.blocked_panels);
            this.register_panel(plan, pass, column, top, bottom, 1)?;
            Some(())
        })?;
        if active.is_some() {
            self.loop_test(count, done);
            let mixed = self.b.ins().icmp(I::NotEqual, count, passes);
            self.loop_test(mixed, done);
            self.each_pass(pass, |this, pivot| {
                let skip = this.b.create_block();
                let addr = this.matrix_address(plan.dst, pivot, j);
                let u = this.load_element(plan.dst, addr);
                let z = this.b.ins().f64const(0.);
                let nonzero = this.b.ins().fcmp(F::NotEqual, u.0, z);
                this.loop_test(nonzero, skip);
                this.update_panel(plan, top..bottom, j, 1, Some(pivot), &[])?;
                this.b.ins().jump(skip, &[]);
                this.b.switch_to_block(skip);
                Some(())
            })?;
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(())
    }
}
