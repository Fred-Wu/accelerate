//! Rectangular matrix updates. A row input is shared across columns,
//! a column input across rows, and a matrix input belongs to one cell.
mod fixed;
mod registers;

use super::simd::{self, Input};
use super::{DOUBLE, Emitter, Expr, I, I64, InstBuilder, LoopIndex, Slot, Stmt, UNBOUND, Value};
use crate::jit::{
    dependence::{
        ColumnUse, Effects, Region, Selectors,
        coordinates::{Checks, panel_row, pitched_cell},
    },
    lanes::Cells,
};
use crate::syntax::Sequence;
use std::mem::offset_of;

// A 4-column panel of 512 doubles per column occupies 16 KiB. For a
// single sweep only a row input is reused, so keep longer contiguous runs.
const PANEL_ROWS: i64 = 512;
const BLOCK_ROWS: i64 = 32_768;
const COLUMNS: i64 = 4;
const REGISTER_ROWS: i64 = 2;
// Bound the size of the straight-line code. Wider y[j,k] also benefits
// from revisiting neighboring columns before striding through every k.
const REGISTER_COLUMNS: i64 = 16;
// A short panel covers at most 4 KiB of output. Limit the number of
// simultaneous input columns when successive passes read y[j, k].
const SHORT_ROWS: i64 = 128;
const PASS_BATCH: i64 = 8;

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Row,
    Column,
    RowByPass,
    ColumnByPass,
    PassByColumn,
    Cell,
    Scalar,
}

#[derive(Clone, Copy)]
struct Access {
    id: usize,
    source: Source,
    reg: usize,
    flat: bool,
}

#[derive(Clone, Copy)]
struct Passes {
    id: usize,
    start: Value,
    end: Value,
}

#[derive(Default)]
struct Setup<'a> {
    checks: Checks<'a>,
    selectors: Selectors<'a>,
    linear_rows: Vec<&'a Expr>,
    pitches: Vec<(usize, &'a Expr)>,
    pitch_selectors: Selectors<'a>,
}

pub(super) struct Update<'a> {
    i: usize,
    j: usize,
    dst: usize,
    rows: &'a Sequence,
    selectors: Selectors<'a>,
    setup: Setup<'a>,
    pass_selectors: Selectors<'a>,
    repeat: Option<(usize, &'a Sequence)>,
    prefix: &'a [Stmt],
    store: &'a Stmt,
    sources: Vec<Access>,
    pairs: simd::Plan<'a>,
    block_rows: bool,
}

fn statements(stmt: &Stmt) -> &[Stmt] {
    match stmt {
        Stmt::Block(stmts) => stmts,
        _ => std::slice::from_ref(stmt),
    }
}

struct UpdateShape {
    rows: u64,
    columns: u64,
    passes: Option<u64>,
}

impl UpdateShape {
    fn assignments(&self) -> u64 {
        self.rows
            .saturating_mul(self.columns)
            .saturating_mul(self.passes.unwrap_or(1))
    }

    // First-call crossover estimates from tools/benchmark-update-threshold.R.
    // A two-loop sweep has less code to compile. For repeated updates,
    // register reuse pays off early, especially with few cells per pass.
    // Taller panels without a full column group take longer to break even.
    fn compact_limit(&self) -> u64 {
        const UNIT: u64 = 1 << 20;
        // The x86-64 benchmark recovers the cost of compilation earlier.
        let by_arch = |arm64, x86_64| {
            if cfg!(target_arch = "x86_64") {
                x86_64
            } else {
                arm64
            }
        };
        let narrow = self.columns < COLUMNS as u64;
        if self.passes.is_none() {
            UNIT
        } else if self.rows <= REGISTER_ROWS as u64 && narrow {
            match self.columns {
                1 => (2 + self.rows) * (UNIT / 4),
                2 => by_arch(5 * UNIT / 4, 9 * UNIT / 8),
                _ => by_arch(7 * UNIT / 4, 9 * UNIT / 8),
            }
        } else if self.rows <= 2 * REGISTER_ROWS as u64 {
            by_arch(2 * UNIT, 3 * UNIT / 2)
        } else if narrow {
            by_arch(4 * UNIT, 5 * UNIT / 2)
        } else {
            by_arch(3 * UNIT, 7 * UNIT / 4)
        }
    }
}

// Estimate from prepared values only. Evaluating a computed bound here
// would duplicate work and could change R's evaluation order.
fn prepared_count(seq: &Sequence, slots: &[Slot]) -> Option<u64> {
    match seq {
        Sequence::Count(Expr::Literal(n, _)) => Some(*n as u64),
        Sequence::Count(Expr::Scalar(id)) => Some(slots[*id].scalar as u64),
        Sequence::Count(Expr::Size(op, id)) => match op.as_str() {
            "length" => Some(slots[*id].len as u64),
            "nrow" => Some(slots[*id].rows as u64),
            "ncol" => Some(slots[*id].cols as u64),
            _ => None,
        },
        _ => None,
    }
}

fn update_shape(
    outer: &Sequence,
    columns: Option<&Sequence>,
    rows: &Sequence,
    slots: &[Slot],
) -> Option<UpdateShape> {
    let count = |seq| prepared_count(seq, slots);
    let outer = count(outer)?;
    let (columns, passes) = match columns {
        Some(width) => (count(width)?, Some(outer)),
        None => (outer, None),
    };
    Some(UpdateShape {
        rows: count(rows)?,
        columns,
        passes,
    })
}

impl Emitter<'_, '_> {
    // Only estimate a complete top-level update. Nested updates may run
    // many times. The ordinary sequence and subscript checks still apply.
    pub(super) fn small_update(&self, stmt: &Stmt, slots: &[Slot]) -> bool {
        let Stmt::For(id, outer @ Sequence::Count(_), body) = stmt else {
            return false;
        };
        let Some(plan) = self.update_plan(*id, body) else {
            return false;
        };
        let columns = plan.repeat.map(|(_, seq)| seq);
        update_shape(outer, columns, plan.rows, slots)
            .is_some_and(|shape| shape.assignments() <= shape.compact_limit())
    }

    // A column-local binding may capture a value before an in-place
    // store to a fixed row. In that case keep the whole column group
    // together so a later row block cannot reread a modified value.
    fn column_setup<'a>(
        &self,
        prefix: &'a [Stmt],
        effects: Effects,
        j: usize,
        dst: usize,
        setup: &mut Setup<'a>,
    ) -> Option<(Option<usize>, bool)> {
        if prefix.is_empty() {
            return Some((None, true));
        }
        let [Stmt::Set(t, at, rhs), rest @ ..] = prefix else {
            return None;
        };
        if !at.is_empty() || !matches!(self.locals[*t].kind, UNBOUND | DOUBLE) {
            return None;
        }
        let mut input = |id: usize, at: &'a [Expr]| {
            if self.locals[id].kind != DOUBLE {
                return false;
            }
            match at {
                [] => !effects.writes(id),
                [c] if id != dst && setup.checks.axis(c, j) => true,
                _ => {
                    let Some((row, pitches)) = panel_row(id, at, j, &mut setup.checks) else {
                        return false;
                    };
                    for pitch in pitches {
                        if !setup.selectors.collect(effects, pitch) {
                            return false;
                        }
                        setup.pitches.push((id, pitch));
                    }
                    if !setup.selectors.collect(effects, row) {
                        return false;
                    }
                    if id == dst && at.len() == 1 {
                        setup.linear_rows.push(row);
                    }
                    true
                }
            }
        };
        let mut block_rows = true;
        simd::arithmetic_cost(rhs, &mut |id, at| {
            block_rows &= id != dst;
            input(id, at)
        })?;
        if !rest.is_empty() {
            let [Stmt::Set(out, at, value)] = rest else {
                return None;
            };
            if *out != dst || at.is_empty() || !input(*out, at) {
                return None;
            }
            simd::arithmetic_cost(value, &mut |id, at| id == *t || input(id, at))?;
            block_rows = false;
        }
        // A selector nested in a read of a separate input can also
        // observe the destination. Splitting would repeat that lookup
        // after the last column has already changed its selected cell.
        Some((Some(*t), block_rows && setup.selectors.0.is_empty()))
    }

    pub(super) fn update_plan<'a>(&self, j: usize, body: &'a Stmt) -> Option<Update<'a>> {
        if self.compact_updates || self.checked_path || self.counts.is_some() {
            return None;
        }
        let effects = Effects::inspect(statements(body)).with_counter(j);
        // Interchange a third, outer loop only for a perfect rectangle.
        // Every cell still visits its sequence of updates in source order.
        let (j, body, repeat) = match statements(body) {
            [Stmt::For(col, columns @ Sequence::Count(_), inner)]
                if matches!(statements(inner), [Stmt::For(..)]) =>
            {
                (*col, inner.as_ref(), Some((j, columns)))
            }
            _ => (j, body, None),
        };
        let (inner, prefix) = statements(body).split_last()?;
        let Stmt::For(i, rows @ Sequence::Count(limit), store) = inner else {
            return None;
        };
        let [stmt @ Stmt::Set(dst, at, _)] = statements(store) else {
            return None;
        };
        let (i, dst) = (*i, *dst);
        let mut setup = Setup::default();
        let (temp, block_rows) = self.column_setup(prefix, effects, j, dst, &mut setup)?;
        let mut matches_cell = |id, at: &'a [Expr], row, col, checks: &mut Checks<'a>| {
            if checks.cell(id, at, row, col) {
                return true;
            }
            let Some(pitches) = pitched_cell(id, at, row, col, checks) else {
                return false;
            };
            for pitch in pitches {
                if !setup.pitch_selectors.collect(effects, pitch) {
                    return false;
                }
                setup.pitches.push((id, pitch));
            }
            true
        };
        if !matches_cell(dst, at, i, j, &mut setup.checks) || self.locals[dst].kind != DOUBLE {
            return None;
        }
        let mut selectors = Selectors::default();
        let pass = repeat.map(|(k, _)| k);
        let mut pass_selectors = Selectors::default();
        if !selectors.collect(effects, limit)
            || matches!(repeat, Some((_, Sequence::Count(p))) if !pass_selectors.collect(effects, p))
        {
            return None;
        }
        let mut sources = Vec::<Access>::new();
        let mut pairs = simd::Plan::analyze(
            self.locals.len(),
            std::slice::from_ref(stmt),
            None,
            |id, at, write| {
                if write {
                    return Some(id);
                }
                if id == i
                    || id == j
                    || Some(id) == pass
                    || (Some(id) != temp && self.locals[id].kind != DOUBLE)
                {
                    return None;
                }
                let source = match at {
                    [] if self.locals[id].index.is_none() => Source::Scalar,
                    [r] if id != dst && setup.checks.axis(r, i) => Source::Row,
                    [c] if id != dst && setup.checks.axis(c, j) => Source::Column,
                    _ if matches_cell(id, at, i, j, &mut setup.checks) => Source::Cell,
                    _ if id != dst => match pass {
                        Some(k) if matches_cell(id, at, i, k, &mut setup.checks) => {
                            Source::RowByPass
                        }
                        Some(k) if matches_cell(id, at, j, k, &mut setup.checks) => {
                            Source::ColumnByPass
                        }
                        Some(k) if matches_cell(id, at, k, j, &mut setup.checks) => {
                            Source::PassByColumn
                        }
                        _ => return None,
                    },
                    _ => return None,
                };
                // The same input may supply rows, columns and cells.
                // Only repeated uses of the same layout share a load.
                if let Some(old) = sources
                    .iter_mut()
                    .find(|a| a.id == id && a.source == source)
                {
                    old.flat &= at.len() == 1;
                    return Some(old.reg);
                }
                let reg = if id == dst {
                    dst
                } else {
                    self.locals.len() + sources.len()
                };
                sources.push(Access {
                    id,
                    source,
                    reg,
                    flat: at.len() == 1,
                });
                Some(reg)
            },
        )?;
        if !sources
            .iter()
            .any(|a| matches!(a.source, Source::Row | Source::RowByPass))
            || (repeat.is_some()
                && !sources
                    .iter()
                    .any(|a| a.id == dst && a.source == Source::Cell))
        {
            return None;
        }
        pairs
            .inputs
            .resize(self.locals.len() + sources.len(), Input::Fresh);
        Some(Update {
            i,
            j,
            dst,
            rows,
            selectors,
            setup,
            pass_selectors,
            repeat,
            prefix,
            store: stmt,
            sources,
            pairs,
            block_rows,
        })
    }

    fn update_guards(
        &mut self,
        plan: &Update,
        start: Value,
        len: Value,
        pass: Option<Passes>,
    ) -> Option<(Value, Option<Value>)> {
        let zero = self.b.ins().iconst(I64, 0);
        let rows = self.sequence_len(plan.rows)?;
        let prefix = if !(plan.selectors.0.is_empty()
            && plan.setup.selectors.0.is_empty()
            && plan.setup.pitch_selectors.0.is_empty())
            && let [_, Stmt::Set(_, at, _)] = plan.prefix
        {
            let (row, _) = panel_row(plan.dst, at, plan.j, &mut Checks::default())?;
            if at.len() == 1 {
                // The linear row is checked with a native fallback below.
                let value = self.expr(row)?;
                let (n, _) = self.whole_number(value.0);
                Some(self.b.ins().iadd_imm_s(n, -1))
            } else {
                Some(self.subscript(row, plan.dst, offset_of!(Slot, rows))?)
            }
        } else {
            None
        };
        // A row bound is observed after column setup. A pass bound
        // is observed before any column. Only another pass can still
        // need either bound after the last column starts its updates.
        let single = if let Some(pass) = pass {
            let n = self.b.ins().isub(pass.end, pass.start);
            self.b.ins().icmp_imm_s(I::Equal, n, 1)
        } else {
            self.b.ins().icmp(I::Equal, zero, zero)
        };
        let writes = |last_use| {
            [(
                plan.dst,
                Region::Columns {
                    rows,
                    start,
                    end: len,
                    prefix,
                    last_use,
                    single,
                },
            )]
        };
        let regions = writes(ColumnUse::RowBound);
        let mut safe = plan.selectors.outside(self, &regions)?;
        let mut ranges = vec![(plan.i, rows), (plan.j, len)];
        if let Some(pass) = pass {
            ranges.push((pass.id, pass.end));
        }
        if let Some(valid) = plan.setup.checks.valid(self, &ranges)? {
            safe = Some(match safe {
                Some(prior) => self.b.ins().band(prior, valid),
                None => valid,
            });
        }
        for (selectors, last_use) in [
            (&plan.setup.selectors, ColumnUse::Setup),
            (&plan.setup.pitch_selectors, ColumnUse::Cell),
        ] {
            if let Some(clear) = selectors.outside(self, &writes(last_use))? {
                safe = Some(match safe {
                    Some(prior) => self.b.ins().band(prior, clear),
                    None => clear,
                });
            }
        }
        if let Some(clear) = plan.pass_selectors.outside(self, &regions)? {
            let pass_safe = self.b.ins().bor(single, clear);
            safe = Some(match safe {
                Some(rows_safe) => self.b.ins().band(rows_safe, pass_safe),
                None => pass_safe,
            });
        }
        for &(id, pitch) in &plan.setup.pitches {
            let clear = self.matching_pitch(id, pitch)?;
            safe = Some(match safe {
                Some(prior) => self.b.ins().band(prior, clear),
                None => clear,
            });
        }
        // A valid linear address can cross a column boundary. Prove
        // that each setup read or write stays in its own column.
        for &row in &plan.setup.linear_rows {
            let value = self.expr(row)?;
            let (n, exact) = self.whole_number(value.0);
            let index = self.b.ins().iadd_imm_s(n, -1);
            let pitch = self.dim(plan.dst, offset_of!(Slot, rows));
            let fits = self.b.ins().icmp(I::UnsignedLessThan, index, pitch);
            let clear = self.b.ins().band(exact, fits);
            safe = Some(match safe {
                Some(prior) => self.b.ins().band(prior, clear),
                None => clear,
            });
        }
        // Overlapping output columns must retain the original order.
        if matches!(plan.store, Stmt::Set(_, at, _) if at.len() == 1) {
            let pitch = self.dim(plan.dst, offset_of!(Slot, rows));
            let separate = self.b.ins().icmp(I::UnsignedLessThanOrEqual, rows, pitch);
            safe = Some(match safe {
                Some(prior) => self.b.ins().band(prior, separate),
                None => separate,
            });
        }
        Some((rows, safe))
    }

    pub(super) fn emit_updates(
        &mut self,
        mut plan: Update,
        start: Value,
        len: Value,
        fallback: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let (start, len, pass) = if let Some((k, columns)) = plan.repeat {
            (
                zero,
                self.sequence_len(columns)?,
                Some(Passes {
                    id: k,
                    start,
                    end: len,
                }),
            )
        } else {
            (start, len, None)
        };
        let overlap = self.b.create_block();
        // A setup store can initialise a bound or stride. A failed
        // speculative read must replay setup in source order.
        let writable = !plan.selectors.0.is_empty()
            || !plan.setup.selectors.0.is_empty()
            || !plan.setup.pitch_selectors.0.is_empty()
            || !plan.pass_selectors.0.is_empty();
        let (rows, safe) = if writable {
            self.prove(overlap, |e| e.update_guards(&plan, start, len, pass))?
        } else {
            self.update_guards(&plan, start, len, pass)?
        };
        let join = if let Some(clear) = safe {
            let fast = self.b.create_block();
            let join = self.b.create_block();
            self.b.ins().brif(clear, fast, &[], overlap, &[]);
            self.b.switch_to_block(overlap);
            fallback(self)?;
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(fast);
            Some(join)
        } else {
            debug_assert!(!writable);
            None
        };
        self.matrix_span(plan.dst, rows, len);
        for &Access {
            id, source, flat, ..
        } in &plan.sources
        {
            match source {
                Source::Cell if id != plan.dst => self.matrix_input_span(id, rows, len, flat),
                Source::RowByPass => self.matrix_input_span(id, rows, pass?.end, flat),
                Source::ColumnByPass => self.matrix_input_span(id, len, pass?.end, flat),
                Source::PassByColumn => self.matrix_input_span(id, pass?.end, len, flat),
                Source::Row | Source::Column => {
                    self.read(id);
                    let n = if source == Source::Row { rows } else { len };
                    let size = self.dim(id, offset_of!(Slot, len));
                    let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, size);
                    self.guard(fits);
                }
                _ => {}
            }
        }

        let count = self.b.ins().isub(len, start);
        let (full, split) = self.full_groups(start, count, COLUMNS);
        let columns = (start, split, len);
        if let Some(pass) = pass {
            let done = self.b.create_block();
            self.fixed_update(&plan, rows, len, pass, done)?;
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, rows, REGISTER_ROWS);
            let narrow = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, len, REGISTER_COLUMNS);
            let fits = self.b.ins().band(short, narrow);
            let blocked = self.b.create_block();
            self.loop_test(fits, blocked);
            self.add_count(self.register_columns, len);
            self.register_columns(&mut plan, rows, full, len, pass)?;
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(blocked);
            let (height, step) = self.panel_shape(&plan, rows, full, pass.end);
            self.block_range(pass.start, pass.end, step, |this, (start, end)| {
                let batch = Passes { start, end, ..pass };
                this.update_blocks(&mut plan, rows, columns, height, Some(batch))
            })?;
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
        } else {
            let height = if plan.block_rows {
                self.b.ins().iconst(I64, BLOCK_ROWS)
            } else {
                rows
            };
            self.update_blocks(&mut plan, rows, columns, height, None)?;
        }

        let even = self.b.ins().band_imm_s(rows, -2);
        let elements = self.b.ins().imul(even, count);
        let elements = if let Some(pass) = pass {
            self.assign_integer(pass.id, pass.end)?;
            let passes = self.b.ins().isub(pass.end, pass.start);
            self.b.ins().imul(elements, passes)
        } else {
            elements
        };
        self.add_count(self.simd_elements, elements);
        self.write(plan.dst);
        self.assign_integer(plan.i, rows)?;
        self.assign_integer(plan.j, len)?;
        if let Some(join) = join {
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(join);
        }
        Some(())
    }

    // The access patterns belong to the kernel. The extents can change on
    // every call, so choose the panel height and pass count in generated code.
    fn panel_shape(
        &mut self,
        plan: &Update,
        rows: Value,
        full: Value,
        passes: Value,
    ) -> (Value, Value) {
        let mut height = self.b.ins().iconst(I64, PANEL_ROWS);
        let mut step = passes;
        if plan
            .sources
            .iter()
            .any(|a| a.source == Source::ColumnByPass)
        {
            // Revisit adjacent j values before striding through too many
            // columns of y. The transposed y[k, j] is contiguous in k.
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, rows, SHORT_ROWS);
            let batch = self.b.ins().iconst(I64, PASS_BATCH);
            step = self.b.ins().select(short, batch, step);
        }
        if plan.sources.iter().any(|a| a.source == Source::RowByPass) {
            // Without a full group of output columns, read each tall x[, k]
            // contiguously and reuse it across the remaining columns.
            let narrow = self.b.ins().icmp_imm_s(I::Equal, full, 0);
            let tall = self.b.ins().icmp(I::UnsignedGreaterThan, rows, height);
            let stream = self.b.ins().band(narrow, tall);
            let one = self.b.ins().iconst(I64, 1);
            height = self.b.ins().select(stream, rows, height);
            step = self.b.ins().select(stream, one, step);
        }
        (height, step)
    }

    fn update_blocks(
        &mut self,
        plan: &mut Update,
        rows: Value,
        (start, split, len): (Value, Value, Value),
        height: Value,
        pass: Option<Passes>,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        self.block_range(zero, rows, height, |this, block| {
            this.update_columns(plan, block, start, split, COLUMNS, pass)?;
            this.update_columns(plan, block, split, len, 1, pass)
        })
    }

    fn update_columns(
        &mut self,
        plan: &mut Update,
        (first, end): (Value, Value),
        start: Value,
        stop: Value,
        width: i64,
        pass: Option<Passes>,
    ) -> Option<()> {
        self.for_range(start, stop, width, |this, column| {
            this.count_one(this.blocked_panels);

            if let Some(pass) = pass {
                this.each_pass(pass, |this, k| {
                    this.update_panel(plan, first, end, column, width, Some(k))
                })?;
            } else {
                this.update_panel(plan, first, end, column, width, None)?;
            }
            Some(())
        })
    }

    fn each_pass(
        &mut self,
        pass: Passes,
        emit: impl FnOnce(&mut Self, Value) -> Option<()>,
    ) -> Option<()> {
        self.nonempty_loop(pass.start, pass.end, 1, |this, k| {
            let next = this.b.ins().iadd_imm_s(k, 1);
            this.locals[pass.id].index = Some(LoopIndex {
                one_based: next,
                bound: None,
            });
            emit(this, k)?;
            this.locals[pass.id].index = None;
            Some(next)
        })
    }

    fn column_value(
        &mut self,
        source: Source,
        id: usize,
        j: Value,
        pass: Option<Value>,
    ) -> Option<Value> {
        let value = if source == Source::Scalar {
            self.read(id);
            self.scalar_value(self.locals[id])
        } else {
            let addr = match source {
                Source::ColumnByPass => self.matrix_address(id, j, pass?),
                Source::PassByColumn => self.matrix_address(id, pass?, j),
                Source::Column => self.element_address(id, j),
                _ => return None,
            };
            self.load_cells(Cells::Scalar(addr, 0))
        };
        Some(self.splat_pair(value))
    }

    // Column broadcasts stay live across the panel. Each adjacent row
    // pair supplies one shared vector to all of its column expressions.
    fn update_panel(
        &mut self,
        plan: &mut Update,
        first: Value,
        end: Value,
        column: Value,
        width: i64,
        pass: Option<Value>,
    ) -> Option<()> {
        let even = self.b.ins().band_imm_s(end, -2);
        let odd = self.b.ins().icmp(I::NotEqual, even, end);
        let mut columns = Vec::new();
        for c in 0..width {
            let j = self.b.ins().iadd_imm_s(column, c);
            let one_based = self.b.ins().iadd_imm_s(j, 1);
            self.locals[plan.j].index = Some(LoopIndex {
                one_based,
                bound: None,
            });
            self.block(plan.prefix, None)?;
            let mut inputs = Vec::new();
            for &Access {
                id, source, reg, ..
            } in &plan.sources
            {
                let input = match source {
                    Source::Cell => Input::Buffer(simd::Stream {
                        base: self.column_base(id, j),
                        pitch: None,
                    }),
                    Source::Row | Source::RowByPass => continue,
                    source => Input::Packed(self.column_value(source, id, j, pass)?),
                };
                inputs.push((reg, input));
            }
            columns.push((self.column_base(plan.dst, j), inputs));

            // Run the independent odd row while this column's scalar
            // bindings are live. Complete blocks have an even height.
            let ready = self.b.create_block();
            self.loop_test(odd, ready);
            self.locals[plan.i].index = Some(LoopIndex {
                one_based: end,
                bound: None,
            });
            self.statement(plan.store, None)?;
            self.locals[plan.i].index = None;
            self.locals[plan.j].index = None;
            self.b.ins().jump(ready, &[]);
            self.b.switch_to_block(ready);
        }

        self.pair_range(first, even, 1, |this, i| {
            let bytes = this.b.ins().imul_imm_s(i, 8);
            for &Access {
                id, source, reg, ..
            } in &plan.sources
            {
                if matches!(source, Source::Row | Source::RowByPass) {
                    let addr = if source == Source::Row {
                        this.element_address(id, i)
                    } else {
                        this.matrix_address(id, i, pass?)
                    };
                    plan.pairs.inputs[reg] = Input::Packed(this.load_cells(Cells::Pair(addr, 0)));
                }
            }
            for (base, inputs) in &columns {
                for &(id, input) in inputs {
                    plan.pairs.inputs[id] = input;
                }
                let values = this.packed_values(&plan.pairs, i)?;
                let result = values[plan.dst];
                let addr = this.b.ins().iadd(*base, bytes);
                this.store_cells(Cells::Pair(addr, 0), result);
            }
            Some(())
        })
    }

    fn matrix_address(&mut self, id: usize, row: Value, col: Value) -> Value {
        let base = self.column_base(id, col);
        let bytes = self.b.ins().imul_imm_s(row, 8);
        self.b.ins().iadd(base, bytes)
    }

    fn column_base(&mut self, id: usize, col: Value) -> Value {
        let rows = self.dim(id, offset_of!(Slot, rows));
        let index = self.b.ins().imul(rows, col);
        self.element_address(id, index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_outer_bound_is_columns_for_a_sweep_and_passes_for_a_repeat() {
        let literal = |n| Sequence::Count(Expr::Literal(n, crate::INTEGER));
        let outer = literal(16.0);
        let rows = literal(256.0);
        let sweep = update_shape(&outer, None, &rows, &[]).unwrap();
        assert_eq!((sweep.columns, sweep.passes), (16, None));
        assert_eq!(sweep.assignments(), 4096);

        let repeat = update_shape(&outer, Some(&literal(2.0)), &rows, &[]).unwrap();
        assert_eq!((repeat.columns, repeat.passes), (2, Some(16)));
        assert_eq!(repeat.assignments(), 8192);
        assert!(repeat.compact_limit() > sweep.compact_limit());
    }

    #[test]
    fn oversized_update_cannot_wrap_into_the_compact_range() {
        // Each bound fits an R integer. Their product is exactly 2^64.
        let large = Sequence::Count(Expr::Literal((1_u32 << 30) as f64, crate::INTEGER));
        let rows = Sequence::Count(Expr::Literal(16.0, crate::INTEGER));
        let shape = update_shape(&large, Some(&large), &rows, &[]).unwrap();
        assert_eq!(shape.assignments(), u64::MAX);
        assert!(shape.assignments() > shape.compact_limit());
    }
}
