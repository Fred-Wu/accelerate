//! Block the common rows of independent column dot products. Complete
//! 4 x 4 tiles run first, then the original loops cover the boundaries.
use super::{
    Cells, Column, DOUBLE, Effects, Emitter, Expr, Group, I, I64, Input, InstBuilder, Selectors,
    Sequence, Slot, Stmt, Value, offset_of,
};
use crate::jit::dependence::{Region, coordinates};

const BLOCK_ROWS: i64 = 1024;

pub(in crate::jit) struct Plan<'a> {
    outer: usize,
    left: Input<'a>,
    right: Input<'a>,
    group: Group<'a>,
    acc: usize,
    columns: &'a Sequence,
    triangular: bool,
    body: &'a Stmt,
    rest: &'a [Stmt],
    extra: Option<Input<'a>>,
    reads: Vec<Option<Column<'a>>>,
    current_flat: bool,
    flat_count: Option<&'a Sequence>,
    pitches: Vec<(usize, &'a Expr)>,
    following: Selectors<'a>,
    bounds: Selectors<'a>,
    widths: Selectors<'a>,
    selectors: Selectors<'a>,
}

pub(in crate::jit) struct Tiles<'a> {
    plan: Plan<'a>,
    rows: Value,
    width: Value,
    first: Value,
    stop: Value,
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn tile_plan<'a>(&self, j: usize, body: &'a Stmt) -> Option<Plan<'a>> {
        let stmts = match body {
            Stmt::Block(stmts) => stmts.as_slice(),
            stmt => std::slice::from_ref(stmt),
        };
        let [
            Stmt::For(k, columns @ Sequence::Count(count), inner),
            rest @ ..,
        ] = stmts
        else {
            return None;
        };
        let dots = self.reduction(*k, inner, Some(j))?;
        let group = dots.group?;
        let dst = group.output.id;
        if dots.product || group.output.selector() != Some(j) {
            return None;
        }
        let (x, y) = (dots.x, dots.y?);
        let (left, right) = match (x.selector(), y.selector()) {
            (Some(a), Some(b)) if a == *k && b == j => (x, y),
            (Some(a), Some(b)) if b == *k && a == j => (y, x),
            _ => return None,
        };

        // The tiled output and both input rectangles include the first
        // cell. Shared buffers need the per-group source-order checks.
        if [left.id, right.id].contains(&dst) {
            return None;
        }

        // A following independent reduction may write a vector or a separate
        // output column. Its bounds and inputs must survive loop interchange.
        let body_effects = Effects::inspect(stmts);
        let effects = body_effects.with_counter(j);
        let mut pitches = Vec::new();
        let mut bounds = Selectors::default();
        for input in [&left, &right, &group.output] {
            for &pitch in input.pitch.iter().flat_map(|(_, terms)| terms) {
                if !bounds.collect(effects, pitch) {
                    return None;
                }
                pitches.push((input.id, pitch));
            }
        }
        let mut selectors = Selectors::default();
        let mut extra = None;
        let mut reads = Vec::new();
        let mut current_flat = false;
        let mut flat_count = None;
        let mut following = Selectors::default();
        if !rest.is_empty() {
            let [
                Stmt::Set(v, at, Expr::Literal(_, DOUBLE)),
                Stmt::For(r, sequence @ Sequence::Count(n), update),
                Stmt::Set(out, indices, Expr::Scalar(result)),
            ] = rest
            else {
                return None;
            };
            if !at.is_empty() || v != result || *v == dots.acc || [left.id, right.id].contains(out)
            {
                return None;
            }
            let last = self.reduction(*r, update, Some(j))?;
            if last.group.is_some() || last.acc != *v || !following.collect(effects, n) {
                return None;
            }
            // The next reduction still sees the current outer counter,
            // but tiling may have already written future output columns.
            // Check nested reads in both column selectors against that
            // rectangle, even when the data itself is a separate input.
            for input in [Some(last.x), last.y].into_iter().flatten() {
                if let Some((_, terms)) = &input.pitch {
                    for &pitch in terms {
                        if input.id == dst {
                            if !selectors.collect(effects, pitch) {
                                return None;
                            }
                            pitches.push((input.id, pitch));
                        } else if !following.collect(effects, pitch) {
                            return None;
                        }
                    }
                }
                if input.id == dst && input.flat {
                    if !selectors.collect(effects, n) {
                        return None;
                    }
                    flat_count = Some(sequence);
                    current_flat |= input.selector() == Some(j);
                }
                if input.id == dst && input.selector() != Some(j) {
                    // The current column is complete before the following
                    // reduction. A fixed column must avoid future stores.
                    if let Some(col) = input.column {
                        if !selectors.collect(effects, col.expression()) {
                            return None;
                        }
                        reads.push(Some(col));
                    } else {
                        // A linear input without a column starts at zero.
                        reads.push(None);
                    }
                }
                if let Some(col) = input.column.map(Column::expression)
                    && !body_effects.invariant(col)
                    && !following.collect(effects, col)
                {
                    return None;
                }
            }
            // A linear store at j can only touch column j or earlier.
            let mut checks = coordinates::Checks::default();
            let column = if matches!(indices.as_slice(), [r] if checks.axis(r, j)) {
                None
            } else {
                let col = coordinates::column(*out, indices, j, &mut checks, |col| {
                    self.locals[col].index.is_some()
                })?;
                if !selectors.collect(effects, col.expression()) {
                    return None;
                }
                Some(col)
            };
            extra = Some(Input {
                checks,
                id: *out,
                column,
                pitch: None,
                flat: indices.len() == 1,
            });
        }
        // A following lookup can observe current and residual cells, but
        // the indices locating that lookup must remain stable. Otherwise
        // a prior result can redirect it into a precomputed future tile.
        for &(id, at) in &following.0 {
            if id == dst && !at.iter().all(|expr| selectors.collect(effects, expr)) {
                return None;
            }
        }
        let triangular = matches!(count, Expr::Scalar(id) if *id == j);
        let Sequence::Count(rows) = group.rows else {
            return None;
        };
        let mut widths = Selectors::default();
        if !bounds.collect(effects, rows)
            || (!triangular && !widths.collect(effects, count))
            || selectors
                .0
                .iter()
                .chain(&bounds.0)
                .chain(&widths.0)
                .any(|(id, _)| *id != dst && !extra.as_ref().is_some_and(|a| a.id == *id))
        {
            return None;
        }
        Some(Plan {
            outer: j,
            left,
            right,
            group,
            acc: dots.acc,
            columns,
            triangular,
            body: inner,
            rest,
            extra,
            reads,
            current_flat,
            flat_count,
            pitches,
            following,
            bounds,
            widths,
            selectors,
        })
    }

    fn tile_guards(
        &mut self,
        plan: &Plan,
        start: Value,
        len: Value,
        width: Value,
        rows: Value,
        end: Value,
    ) -> Option<Value> {
        let out = plan.group.output.id;
        let zero = self.b.ins().iconst(I64, 0);
        let initial = self.b.ins().icmp(I::Equal, start, zero);
        let wide = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, width, 4);
        let mut eligible = self.b.ins().band(initial, wide);
        let ranges = [
            (plan.group.row, rows),
            (plan.group.column, width),
            (plan.outer, len),
        ];
        for input in [
            Some(&plan.left),
            Some(&plan.right),
            Some(&plan.group.output),
            plan.extra.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(valid) = input.checks.valid(self, &ranges)? {
                eligible = self.b.ins().band(eligible, valid);
            }
        }
        for &(id, expr) in &plan.pitches {
            let same = self.matching_pitch(id, expr)?;
            eligible = self.b.ins().band(eligible, same);
        }
        let rows_per_column = self.dim(out, offset_of!(Slot, rows));
        let matrix = self.b.ins().icmp_imm_s(I::NotEqual, rows_per_column, 0);
        eligible = self.b.ins().band(eligible, matrix);
        let one = self.b.ins().iconst(I64, 1);
        let pitch = self.b.ins().umax(rows_per_column, one);
        if plan.group.output.flat {
            let disjoint = self.b.ins().icmp(I::UnsignedLessThanOrEqual, width, pitch);
            eligible = self.b.ins().band(eligible, disjoint);
        }
        // A bound used by the tile kernel must survive through its last use.
        // The following reduction still runs in column order. It can
        // observe only stores moved ahead of it, in full future tiles.
        let future = self
            .b
            .ins()
            .iconst(I64, if plan.triangular { 3 } else { 1 });
        let first_moved = self.b.ins().imul(pitch, future);
        let past_moved = self.b.ins().imul(pitch, end);
        let moved = Region::Tiles {
            rows: width,
            columns: end,
            triangular: plan.triangular,
            packed_from: Some(future),
            final_use: false,
        };
        // In each moved column only a prefix of rows has been written.
        // If a slice starts below that prefix, its first possible conflict
        // is the top of the next column. Later columns cannot be reached
        // sooner by a result store advancing by one element per iteration.
        let clear_slice = |e: &mut Self, base, count, writes| {
            let stop = e.b.ins().iadd(base, count);
            let first = e.b.ins().umax(base, first_moved);
            let hit = moved.contains(e, out, first);
            let column = e.b.ins().udiv(first, pitch);
            let next = e.b.ins().iadd_imm_s(column, 1);
            let boundary = e.b.ins().imul(next, pitch);
            let pos = e.b.ins().select(hit, first, boundary);
            let before = e.b.ins().icmp(I::UnsignedLessThanOrEqual, stop, pos);
            let after =
                e.b.ins()
                    .icmp(I::UnsignedGreaterThanOrEqual, pos, past_moved);
            let clear = e.b.ins().bor(before, after);
            if writes {
                let dest = e.b.ins().select(hit, column, next);
                let iteration = e.b.ins().isub(pos, base);
                let completed =
                    e.b.ins()
                        .icmp(I::UnsignedGreaterThanOrEqual, iteration, dest);
                e.b.ins().bor(clear, completed)
            } else {
                clear
            }
        };
        let mut regions = vec![(
            out,
            Region::Tiles {
                rows: width,
                columns: len,
                triangular: plan.triangular,
                packed_from: None,
                final_use: false,
            },
        )];
        if let Some(extra) = &plan.extra
            && (extra.id == out
                || plan
                    .selectors
                    .0
                    .iter()
                    .chain(&plan.bounds.0)
                    .chain(&plan.widths.0)
                    .any(|(id, _)| *id == extra.id))
        {
            let start = if let Some(col) = extra.column {
                let base = col.start(self, extra.id)?;
                if extra.id == out {
                    let separate = clear_slice(self, base, len, true);
                    eligible = self.b.ins().band(eligible, separate);
                }
                base
            } else {
                zero
            };
            // All following reads and address evaluations precede
            // the last additional store, including its own selector.
            let prior = self.b.ins().iadd_imm_s(len, -1);
            regions.push((extra.id, Region::Linear { start, len: prior }));
        }
        if let Some(clear) = plan.selectors.outside(self, &regions)? {
            eligible = self.b.ins().band(eligible, clear);
        }
        // Bounds of the final dot product are consumed before its
        // output and the last following result are stored. A tiled
        // bottom-right cell implies a complete rectangular traversal.
        if let Region::Tiles { final_use, .. } = &mut regions[0].1 {
            *final_use = true;
        }
        if let Some(clear) = plan.bounds.outside(self, &regions)? {
            eligible = self.b.ins().band(eligible, clear);
        }
        // The number of dots is read once before each column. All
        // its stores, including the first, follow that last observation.
        if !plan.widths.0.is_empty() {
            if let Region::Tiles {
                columns, final_use, ..
            } = &mut regions[0].1
            {
                *columns = self.b.ins().iadd_imm_s(len, -1);
                *final_use = false;
            }
            if let Some(clear) = plan.widths.outside(self, &regions)? {
                eligible = self.b.ins().band(eligible, clear);
            }
        }
        let count = if let Some(sequence) = plan.flat_count {
            let count = self.sequence_len(sequence)?;
            if plan.current_flat {
                let inside = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, pitch);
                eligible = self.b.ins().band(eligible, inside);
            }
            count
        } else {
            pitch
        };
        for &col in &plan.reads {
            let base = match col {
                Some(col) => col.start(self, out)?,
                None => zero,
            };
            let clear = clear_slice(self, base, count, false);
            eligible = self.b.ins().band(eligible, clear);
        }
        if let Some(clear) = plan.following.outside(self, &[(out, moved)])? {
            eligible = self.b.ins().band(eligible, clear);
        }
        Some(eligible)
    }

    pub(in crate::jit) fn emit_tiles<'a>(
        &mut self,
        plan: Plan<'a>,
        start: Value,
        len: Value,
    ) -> Option<Tiles<'a>> {
        let rows = self.sequence_len(plan.group.rows)?;
        let width = if plan.triangular {
            len
        } else {
            self.sequence_len(plan.columns)?
        };
        let out = plan.group.output.id;
        // In an upper triangle, columns 4..7 share rows 1..4, columns
        // 8..11 share rows 1..8, and so on. Never touch the lower triangle.
        let zero = self.b.ins().iconst(I64, 0);
        let first = if plan.triangular {
            self.b.ins().iconst(I64, 3)
        } else {
            zero
        };
        let span = self.b.ins().isub(len, first);
        let span = self.b.ins().smax(span, zero);
        let (_, end) = self.full_groups(first, span, 4);
        // A following reduction can observe a value just written by
        // a dot product. Until any tile executes, an invalid speculative
        // selector leaves all columns to the original traversal.
        let done = self.b.create_block();
        let scheduled = crate::jit::variable(self.b, first);
        let eligible = self.prove(done, |e| e.tile_guards(&plan, start, len, width, rows, end))?;
        let stop = self.b.ins().select(eligible, end, first);
        self.b.def_var(scheduled, stop);
        let run = self.b.ins().icmp(I::UnsignedLessThan, first, stop);
        self.loop_test(run, done);

        self.matrix_input_span(plan.left.id, rows, width, plan.left.flat);
        self.matrix_input_span(plan.right.id, rows, len, plan.right.flat);
        self.matrix_input_span(out, width, len, plan.group.output.flat);

        let block = self.b.ins().iconst(I64, BLOCK_ROWS);
        self.block_range(zero, rows, block, |this, (begin, end)| {
            this.nonempty_range(first, stop, 4, |this, j| {
                let count = if plan.triangular {
                    this.b.ins().iadd_imm_s(j, 1)
                } else {
                    width
                };
                let limit = this.b.ins().band_imm_s(count, -4);
                this.nonempty_range(zero, limit, 4, |this, k| {
                    this.count_one(this.reduction_tiles);
                    this.dot_tile(&plan, j, k, begin, end)
                })
            })
        })?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        self.write(out);
        Some(Tiles {
            plan,
            rows,
            width,
            first,
            stop: self.b.use_var(scheduled),
        })
    }

    fn four_columns(&mut self, id: usize, column: Value, row: Value) -> [Value; 4] {
        let stride = self.dim(id, offset_of!(Slot, rows));
        let start = self.b.ins().imul(stride, column);
        let start = self.b.ins().iadd(start, row);
        let step = self.b.ins().imul_imm_s(stride, 8);
        let base = self.element_address(id, start);
        self.column_bases(base, Some(step))
    }

    fn dot_tile(
        &mut self,
        plan: &Plan,
        j: Value,
        k: Value,
        begin: Value,
        end: Value,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let x = self.four_columns(plan.left.id, k, zero);
        let y = self.four_columns(plan.right.id, j, zero);
        let out = self.four_columns(plan.group.output.id, j, k);
        let sums: [_; 8] = std::array::from_fn(|idx| {
            self.accumulator(Cells::Pair(out[idx / 2], (idx % 2 * 16) as i32))
        });
        // The private output carries the exact running values across blocks.
        // Only the first block starts with the literal from the R loop.
        let resume = self.b.create_block();
        let ready = self.b.create_block();
        let first = self.b.ins().icmp_imm_s(I::Equal, begin, 0);
        self.loop_test(first, resume);
        let seed = self.b.ins().f64const(plan.group.seed);
        let seed = self.splat_pair(seed);
        for sum in sums {
            self.b.def_var(sum.value, seed);
        }
        self.b.ins().jump(ready, &[]);
        self.b.switch_to_block(resume);
        for sum in sums {
            self.resume_accumulator(sum);
        }
        self.b.ins().jump(ready, &[]);
        self.b.switch_to_block(ready);

        self.nonempty_range(begin, end, 1, |this, i| {
            let bytes = this.b.ins().imul_imm_s(i, 8);
            let mut load = |p| {
                let addr = this.b.ins().iadd(p, bytes);
                this.load_cells(Cells::Scalar(addr, 0))
            };
            let a = x.map(&mut load);
            let b = y.map(load);
            let pairs = [0, 2].map(|c| this.pair(a[c], a[c + 1]));
            for (c, value) in b.into_iter().enumerate() {
                let rhs = this.splat_pair(value);
                for (p, lhs) in pairs.into_iter().enumerate() {
                    this.add_product(sums[2 * c + p], lhs, rhs);
                }
            }
            Some(())
        })?;
        for sum in sums {
            self.store_reduction(sum);
        }
        Some(())
    }

    // Resume each column at the first result outside a full tile. A fully
    // covered column still leaves its last scalar and both counters in R.
    pub(in crate::jit) fn finish_column(
        &mut self,
        tiles: Tiles,
        j: Value,
        one_based: Value,
    ) -> Option<()> {
        let Tiles {
            plan,
            rows,
            width,
            first,
            stop,
        } = tiles;
        let count = if plan.triangular { one_based } else { width };
        let past = self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, j, first);
        let before = self.b.ins().icmp(I::UnsignedLessThan, j, stop);
        let covered = self.b.ins().band(past, before);
        let packed = self.b.ins().band_imm_s(count, -4);
        let zero = self.b.ins().iconst(I64, 0);
        let skip = self.b.ins().select(covered, packed, zero);
        let elements = self.b.ins().imul(skip, rows);
        self.add_count(self.simd_elements, elements);
        let full = self.b.create_block();
        let done = self.b.create_block();
        let more = self.b.ins().icmp(I::UnsignedLessThan, skip, count);
        self.loop_test(more, full);
        let captured = (!plan.widths.0.is_empty()).then_some((covered, count));
        self.for_from(plan.group.column, plan.columns, plan.body, skip, captured)?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(full);
        let out = plan.group.output.id;
        let stride = self.dim(out, offset_of!(Slot, rows));
        let offset = self.b.ins().imul(j, stride);
        let last = self.b.ins().iadd(offset, count);
        let idx = self.b.ins().iadd_imm_s(last, -1);
        let ptr = self.element_address(out, idx);
        let value = self.load_element(out, ptr);
        self.assign(plan.acc, &[], value)?;
        self.assign_integer(plan.group.column, count)?;
        self.assign_integer(plan.group.row, rows)?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        self.block(plan.rest, None)?;
        Some(())
    }
}
