//! The same cached function can see different extents on later calls.
//! Keep small groups in registers for the general arithmetic emitter.
use super::{COLUMNS, Emitter, I, I64, Input, InstBuilder, Passes, Slot, Source, Update, Value};
use crate::jit::{lanes::Cells, range::registers};
use std::mem::offset_of;

#[derive(Clone, Copy)]
enum Lanes {
    Columns,
    Rows,
    // One remaining column. The upper lane addresses the last logical row,
    // which duplicates the lower lane when there is just one row.
    Tail(Value),
}

impl Update<'_> {
    // Reserve vector registers for the column broadcasts, the live
    // output pairs and any inputs kept across passes. Strided pairs
    // need an extra lane load. Bound duplication of expensive expressions.
    fn tile_rows(&self) -> i64 {
        let mut shared = 1;
        let mut per_pair = 0;
        for input in self.sources.iter().flatten() {
            match input {
                Source::Cell => per_pair += COLUMNS as usize,
                Source::Column | Source::ColumnByPass | Source::PassByColumn => {
                    shared += COLUMNS as usize
                }
                Source::Row | Source::PassByRow => per_pair += 1,
                _ => shared += 1,
            }
        }
        let available = registers(cfg!(target_arch = "aarch64")).saturating_sub(shared);
        let pairs = available / per_pair.max(1);
        let work = self.pairs.operations.max(1) * COLUMNS as usize;
        2 * pairs.min(48 / work).clamp(1, 5) as i64
    }
}

impl Emitter<'_, '_> {
    pub(super) fn register_columns(
        &mut self,
        plan: &mut Update,
        rows: Value,
        full: Value,
        len: Value,
        pass: Passes,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let tail = self.b.create_block();
        let finish = self.b.create_block();
        let groups = self.b.ins().icmp_imm_s(I::NotEqual, full, 0);
        self.loop_test(groups, tail);

        let two = self.b.create_block();
        let join = self.b.create_block();
        let single = self.b.ins().icmp_imm_s(I::Equal, rows, 1);
        self.loop_test(single, two);
        let passes = self.b.ins().isub(pass.end, pass.start);
        let elements = self.b.ins().imul(full, passes);
        self.add_count(self.simd_elements, elements);
        self.register_range(plan, pass, zero, full, Lanes::Columns)?;
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(two);
        self.register_range(plan, pass, zero, full, Lanes::Rows)?;
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        let more = self.b.ins().icmp(I::UnsignedLessThan, full, len);
        self.b.ins().brif(more, tail, &[], finish, &[]);

        self.b.switch_to_block(tail);
        let last = self.b.ins().iadd_imm_s(rows, -1);
        let bytes = self.b.ins().imul_imm_s(last, 8);
        self.register_range(plan, pass, full, len, Lanes::Tail(bytes))?;
        self.b.ins().jump(finish, &[]);
        self.b.switch_to_block(finish);
        Some(())
    }

    fn lane_stride(&mut self, id: usize, lanes: Lanes) -> Value {
        match lanes {
            Lanes::Columns => {
                let rows = self.dim(id, offset_of!(Slot, rows));
                self.b.ins().imul_imm_s(rows, 8)
            }
            Lanes::Rows => self.b.ins().iconst(I64, 8),
            Lanes::Tail(bytes) => bytes,
        }
    }

    fn shared_rows(&mut self, addr: Value, lanes: Lanes) -> Value {
        match lanes {
            Lanes::Columns => {
                let value = self.load_cells(Cells::Scalar(addr, 0));
                self.splat_pair(value)
            }
            Lanes::Rows => self.load_cells(Cells::Pair(addr, 0)),
            Lanes::Tail(step) => self.load_cells(Cells::Strided(addr, step)),
        }
    }

    fn register_range(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        start: Value,
        stop: Value,
        lanes: Lanes,
    ) -> Option<()> {
        let width = if matches!(lanes, Lanes::Tail(_)) {
            1
        } else {
            COLUMNS
        };
        let zero = self.b.ins().iconst(I64, 0);
        self.nonempty_range(start, stop, width, |this, first| {
            this.register_group(plan, pass, first, lanes, width, &[zero])
        })
    }

    fn group_cells(&mut self, id: usize, row: Value, j: Value, lanes: Lanes) -> Cells {
        let base = self.matrix_address(id, row, j);
        match lanes {
            Lanes::Rows => Cells::Pair(base, 0),
            _ => Cells::Strided(base, self.lane_stride(id, lanes)),
        }
    }

    // Process complete register tiles, then smaller pairs. Return the
    // first unprocessed row for odd heights and short batches.
    pub(super) fn register_panel(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        column: Value,
        first: Value,
        end: Value,
    ) -> Option<Value> {
        let size = self.b.ins().isub(end, first);
        let (_, even) = self.full_groups(first, size, 2);
        let passes = self.b.ins().isub(pass.end, pass.start);
        let enough =
            self.b
                .ins()
                .icmp_imm_s(I::UnsignedGreaterThanOrEqual, passes, super::PASS_BATCH);
        let split = self.b.ins().select(enough, even, first);
        let mut begin = first;
        let tile = plan.tile_rows();
        if tile > 2 {
            let span = self.b.ins().isub(split, first);
            let tail = self.b.ins().urem_imm_s(span, tile);
            begin = self.b.ins().isub(split, tail);
            self.for_range(first, begin, tile, |this, row| {
                this.count_one(this.reduction_tiles);
                let rows: Vec<_> = (0..tile)
                    .step_by(2)
                    .map(|i| this.b.ins().iadd_imm_s(row, i))
                    .collect();
                this.register_group(plan, pass, column, Lanes::Rows, COLUMNS, &rows)
            })?;
        }
        self.for_range(begin, split, 2, |this, row| {
            this.count_one(this.reduction_tiles);
            this.register_group(plan, pass, column, Lanes::Rows, COLUMNS, &[row])
        })?;
        Some(split)
    }

    fn register_group(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        first: Value,
        lanes: Lanes,
        width: i64,
        rows: &[Value],
    ) -> Option<()> {
        let step = if matches!(lanes, Lanes::Columns) {
            2
        } else {
            1
        };
        let zero = self.b.ins().iconst(I64, 0);
        let columns: Vec<_> = (0..width)
            .step_by(step)
            .map(|c| self.b.ins().iadd_imm_s(first, c))
            .collect();
        let mut tile = Vec::new();
        for &row in rows {
            let mut groups = Vec::new();
            for &j in &columns {
                let dst = self.group_cells(plan.dst, row, j, lanes);
                let acc = self.accumulator(dst);
                self.resume_accumulator(acc);
                // Capture pass-invariant inputs separately for each accumulator.
                let mut fixed = Vec::new();
                for (slot, src) in plan.sources.iter().copied().enumerate() {
                    let id = plan.bindings[slot];
                    let value = match src {
                        Some(Source::Cell) if id != plan.dst => {
                            let cells = self.group_cells(id, row, j, lanes);
                            self.load_cells(cells)
                        }
                        Some(Source::Column) if matches!(lanes, Lanes::Columns) => {
                            let addr = self.element_address(id, j);
                            self.load_cells(Cells::Pair(addr, 0))
                        }
                        Some(s @ (Source::Column | Source::Scalar)) => {
                            self.column_value(s, id, j, None)?
                        }
                        Some(Source::Row) => {
                            let addr = self.element_address(id, row);
                            self.shared_rows(addr, lanes)
                        }
                        _ => continue,
                    };
                    fixed.push((slot, value));
                }
                groups.push((acc, fixed));
            }
            tile.push((row, groups));
        }

        // update_plan admits only NaN-propagating double arithmetic.
        // If each pass consumes the preceding cell, the final guard
        // covers every pass. A blind store can erase an earlier NaN.
        let recurrence = plan.sources[plan.dst] == Some(Source::Cell);
        let update = |this: &mut Self, k| {
            // Load each pass-dependent column once for the entire tile.
            let mut broadcasts = Vec::new();
            for &j in &columns {
                let mut shared = Vec::new();
                for (slot, src) in plan.sources.iter().copied().enumerate() {
                    let id = plan.bindings[slot];
                    let value = match src {
                        Some(Source::ColumnByPass) if matches!(lanes, Lanes::Columns) => {
                            let addr = this.matrix_address(id, j, k);
                            this.load_cells(Cells::Pair(addr, 0))
                        }
                        Some(Source::PassByColumn) if matches!(lanes, Lanes::Columns) => {
                            let addr = this.matrix_address(id, k, j);
                            let step = this.lane_stride(id, lanes);
                            this.load_cells(Cells::Strided(addr, step))
                        }
                        Some(s @ (Source::ColumnByPass | Source::PassByColumn)) => {
                            this.column_value(s, id, j, Some(k))?
                        }
                        _ => continue,
                    };
                    shared.push((slot, value));
                }
                broadcasts.push(shared);
            }
            for &(row, ref groups) in &tile {
                for (slot, src) in plan.sources.iter().copied().enumerate() {
                    let id = plan.bindings[slot];
                    let input = match src {
                        Some(Source::Pass) => this.column_value(Source::Pass, id, zero, Some(k))?,
                        Some(Source::RowByPass) => {
                            let addr = this.matrix_address(id, row, k);
                            this.shared_rows(addr, lanes)
                        }
                        Some(Source::PassByRow) => {
                            let addr = this.matrix_address(id, k, row);
                            // The second row of x[k, i] is one input column away.
                            let pitch = this.dim(id, offset_of!(Slot, rows));
                            let stride = match lanes {
                                Lanes::Columns => zero,
                                Lanes::Rows => this.b.ins().imul_imm_s(pitch, 8),
                                Lanes::Tail(bytes) => this.b.ins().imul(pitch, bytes),
                            };
                            this.load_cells(Cells::Strided(addr, stride))
                        }
                        _ => continue,
                    };
                    plan.pairs.inputs[slot] = Input::Packed(input);
                }
                for ((acc, fixed), shared) in groups.iter().zip(&broadcasts) {
                    for &(id, value) in fixed.iter().chain(shared) {
                        plan.pairs.inputs[id] = Input::Packed(value);
                    }
                    plan.pairs.inputs[plan.dst] = Input::Packed(this.b.use_var(acc.value));
                    let values = this.packed_body(&plan.pairs, zero, None, recurrence)?;
                    let result = this.scalar_value(values[plan.dst]);
                    this.b.def_var(acc.value, result);
                }
            }
            Some(())
        };
        self.with_pairs(|this| this.each_pass(pass, update))?;
        for (acc, _) in tile.into_iter().flat_map(|(_, groups)| groups) {
            if recurrence {
                self.store_reduction(acc);
            } else {
                self.store_prechecked(acc);
            }
        }
        Some(())
    }
}
