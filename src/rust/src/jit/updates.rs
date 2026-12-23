//! Rectangular matrix updates. A row input is shared across columns,
//! a column input across rows, and a matrix input belongs to one cell.
use super::simd::{self, Input};
use super::{
    DOUBLE, Emitter, Expr, F64, I, I64, InstBuilder, LoopIndex, MEM, Slot, Stmt, UNBOUND, Value,
};
use crate::syntax::Sequence;
use cranelift_codegen::ir::types::F64X2;
use std::mem::offset_of;

// A 4-column panel of 512 doubles per column occupies 16 KiB. For a
// single sweep only a row input is reused, so keep longer contiguous runs.
const PANEL_ROWS: i64 = 512;
const BLOCK_ROWS: i64 = 32_768;
const COLUMNS: i64 = 4;
const REGISTER_ROWS: i64 = 2;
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
struct Passes {
    id: usize,
    start: Value,
    end: Value,
}

pub(super) struct Update<'a> {
    i: usize,
    j: usize,
    dst: usize,
    rows: &'a Sequence,
    repeat: Option<(usize, &'a Sequence)>,
    prefix: &'a [Stmt],
    store: &'a Stmt,
    sources: Vec<Option<Source>>,
    pairs: simd::Plan<'a>,
    block_rows: bool,
}

fn statements(stmt: &Stmt) -> &[Stmt] {
    match stmt {
        Stmt::Block(stmts) => stmts,
        _ => std::slice::from_ref(stmt),
    }
}

fn cell(at: &[Expr], i: usize, j: usize) -> bool {
    matches!(at, [Expr::Scalar(r), Expr::Scalar(c)] if *r == i && *c == j)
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
fn update_shape(
    outer: &Sequence,
    columns: Option<&Sequence>,
    rows: &Sequence,
    slots: &[Slot],
) -> Option<UpdateShape> {
    let count = |seq: &Sequence| match seq {
        Sequence::Count(Expr::Literal(n, _)) => Some(*n as u64),
        Sequence::Count(Expr::Scalar(id)) => Some(slots[*id].scalar as u64),
        Sequence::Count(Expr::Size(op, id)) => match op.as_str() {
            "length" => Some(slots[*id].len as u64),
            "nrow" => Some(slots[*id].rows as u64),
            "ncol" => Some(slots[*id].cols as u64),
            _ => None,
        },
        _ => None,
    };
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
    fn column_setup(
        &self,
        prefix: &[Stmt],
        i: usize,
        j: usize,
        dst: usize,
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
        let fixed = |k: usize| k != i && k != j && k != *t;
        let input = |id: usize, at: &[Expr]| {
            self.locals[id].kind == DOUBLE
                && match at {
                    [] => fixed(id),
                    [Expr::Scalar(c)] => *c == j && id != dst,
                    [Expr::Scalar(k), Expr::Scalar(c)] => *c == j && fixed(*k),
                    _ => false,
                }
        };
        let mut block_rows = true;
        if !simd::arithmetic(rhs, &mut |id, at| {
            block_rows &= id != dst;
            input(id, at)
        }) {
            return None;
        }
        if !rest.is_empty() {
            let [Stmt::Set(out, at, value)] = rest else {
                return None;
            };
            if *out != dst
                || at.len() != 2
                || !input(*out, at)
                || !simd::arithmetic(value, &mut |id, at| id == *t || input(id, at))
            {
                return None;
            }
            block_rows = false;
        }
        Some((Some(*t), block_rows))
    }

    pub(super) fn update_plan<'a>(&self, j: usize, body: &'a Stmt) -> Option<Update<'a>> {
        if self.compact_updates || self.checked_path || self.counts.is_some() {
            return None;
        }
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
        if !cell(at, i, j) || self.locals[dst].kind != DOUBLE {
            return None;
        }

        let (temp, block_rows) = self.column_setup(prefix, i, j, dst)?;
        let pass = repeat.map(|(k, _)| k);
        let invariant = |limit: &Expr| match limit {
            Expr::Literal(..) | Expr::Size(..) => true,
            Expr::Scalar(n) => *n != i && *n != j && Some(*n) != temp && Some(*n) != pass,
            _ => false,
        };
        if !invariant(limit) || matches!(repeat, Some((_, Sequence::Count(p))) if !invariant(p)) {
            return None;
        }
        let mut sources = vec![None; self.locals.len()];
        let pairs = simd::Plan::analyze(
            sources.len(),
            std::slice::from_ref(stmt),
            None,
            |id, at, write| {
                if write {
                    return true;
                }
                if id == i
                    || id == j
                    || Some(id) == pass
                    || (Some(id) != temp && self.locals[id].kind != DOUBLE)
                {
                    return false;
                }
                let source = match at {
                    [] if self.locals[id].index.is_none() => Source::Scalar,
                    [Expr::Scalar(r)] if *r == i && id != dst => Source::Row,
                    [Expr::Scalar(c)] if *c == j && id != dst => Source::Column,
                    _ if cell(at, i, j) => Source::Cell,
                    [Expr::Scalar(r), Expr::Scalar(c)] if id != dst => match pass {
                        Some(k) if *r == i && *c == k => Source::RowByPass,
                        Some(k) if *r == j && *c == k => Source::ColumnByPass,
                        Some(k) if *r == k && *c == j => Source::PassByColumn,
                        _ => return false,
                    },
                    _ => return false,
                };
                // Packed expressions have one value per slot.
                sources[id].replace(source).is_none_or(|old| old == source)
            },
        )?;
        if !sources
            .iter()
            .any(|x| matches!(x, Some(Source::Row | Source::RowByPass)))
            || (repeat.is_some() && sources[dst] != Some(Source::Cell))
        {
            return None;
        }
        Some(Update {
            i,
            j,
            dst,
            rows,
            repeat,
            prefix,
            store: stmt,
            sources,
            pairs,
            block_rows,
        })
    }

    pub(super) fn emit_updates(
        &mut self,
        mut plan: Update,
        start: Value,
        len: Value,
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
        let rows = self.sequence_len(plan.rows)?;
        self.matrix_span(plan.dst, rows, len);
        for (id, source) in plan.sources.iter().enumerate() {
            match source {
                Some(Source::Cell) if id != plan.dst => self.matrix_span(id, rows, len),
                Some(Source::RowByPass) => self.matrix_span(id, rows, pass?.end),
                Some(Source::ColumnByPass) => self.matrix_span(id, len, pass?.end),
                Some(Source::PassByColumn) => self.matrix_span(id, pass?.end, len),
                Some(Source::Row | Source::Column) => {
                    self.read(id);
                    let n = if *source == Some(Source::Row) {
                        rows
                    } else {
                        len
                    };
                    let size = self.dim(id, offset_of!(Slot, len));
                    let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, size);
                    self.guard(fits);
                }
                _ => {}
            }
        }

        let count = self.b.ins().isub(len, start);
        let full = self.b.ins().band_imm_s(count, -COLUMNS);
        let split = self.b.ins().iadd(start, full);
        let columns = (start, split, len);
        if let Some(pass) = pass {
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, rows, REGISTER_ROWS);
            let narrow = self.b.ins().icmp_imm_s(I::Equal, full, 0);
            let fits = self.b.ins().band(short, narrow);
            let blocked = self.b.create_block();
            let done = self.b.create_block();
            self.loop_test(fits, blocked);
            self.register_columns(&mut plan, rows, len, pass)?;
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
        self.count_simd(elements);
        self.write(plan.dst);
        self.assign_integer(plan.i, rows)?;
        self.assign_integer(plan.j, len)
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
        if plan.sources.contains(&Some(Source::ColumnByPass)) {
            // Revisit adjacent j values before striding through too many
            // columns of y. The transposed y[k, j] is contiguous in k.
            let short = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, rows, SHORT_ROWS);
            let batch = self.b.ins().iconst(I64, PASS_BATCH);
            step = self.b.ins().select(short, batch, step);
        }
        if plan.sources.contains(&Some(Source::RowByPass)) {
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

    // Both spans are nonempty after the sequence guards. Advance to the
    // exclusive end of each block, including a partial final block.
    fn block_range(
        &mut self,
        start: Value,
        stop: Value,
        step: Value,
        emit: impl FnOnce(&mut Self, (Value, Value)) -> Option<()>,
    ) -> Option<()> {
        let position = self.counter(start);
        let top = self.loop_header();
        let first = self.b.use_var(position);
        let next = self.b.ins().iadd(first, step);
        let end = self.b.ins().umin(next, stop);
        emit(self, (first, end))?;
        self.b.def_var(position, end);
        let done = self.b.ins().icmp(I::Equal, end, stop);
        self.loop_test(done, top);
        Some(())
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
        let pos = self.counter(start);
        let (top, done) = self.start_loop();
        let column = self.b.use_var(pos);
        let more = self.b.ins().icmp(I::UnsignedLessThan, column, stop);
        self.loop_test(more, done);
        let panels = self.b.use_var(self.blocked_panels);
        let next = self.b.ins().iadd_imm_s(panels, 1);
        self.b.def_var(self.blocked_panels, next);

        if let Some(pass) = pass {
            self.each_pass(pass, |this, k| {
                this.update_panel(plan, first, end, column, width, Some(k))
            })?;
        } else {
            self.update_panel(plan, first, end, column, width, None)?;
        }
        let next = self.b.ins().iadd_imm_s(column, width);
        self.b.def_var(pos, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(done);
        Some(())
    }

    fn each_pass(
        &mut self,
        pass: Passes,
        emit: impl FnOnce(&mut Self, Value) -> Option<()>,
    ) -> Option<()> {
        let counter = self.counter(pass.start);
        let header = self.loop_header();
        let k = self.b.use_var(counter);
        let next = self.b.ins().iadd_imm_s(k, 1);
        self.locals[pass.id].index = Some(LoopIndex {
            one_based: next,
            bound: None,
        });
        emit(self, k)?;
        self.locals[pass.id].index = None;
        self.b.def_var(counter, next);
        let finished = self.b.ins().icmp(I::Equal, next, pass.end);
        self.loop_test(finished, header);
        Some(())
    }

    // One or two rows fit in a register. For a single row both lanes
    // read the same valid element, including at the end of a buffer.
    fn load_pair(&mut self, base: Value, last: Value) -> Value {
        let high = self.b.ins().iadd(base, last);
        let lo = self.b.ins().load(F64, MEM, base, 0);
        let hi = self.b.ins().load(F64, MEM, high, 0);
        let pair = self.b.ins().splat(F64X2, lo);
        self.b.ins().insertlane(pair, hi, 1)
    }

    // With no full column group and at most one pair of rows, keep the
    // destination in a register through all passes. Check every update.
    fn register_columns(
        &mut self,
        plan: &mut Update,
        rows: Value,
        len: Value,
        pass: Passes,
    ) -> Option<()> {
        let previous = self.b.use_var(self.register_columns);
        let total = self.b.ins().iadd(previous, len);
        self.b.def_var(self.register_columns, total);
        let zero = self.b.ins().iconst(I64, 0);
        let last = self.b.ins().iadd_imm_s(rows, -1);
        let bytes = self.b.ins().imul_imm_s(last, 8);
        let pos = self.counter(zero);
        let top = self.loop_header();
        let j = self.b.use_var(pos);
        let dst = self.column_base(plan.dst, j);
        let initial = self.load_pair(dst, bytes);
        let value = self.b.declare_var(F64X2);
        self.b.def_var(value, initial);

        // Capture inputs that stay fixed for this column before entering
        // the pass loop. Only the destination feeds the next iteration.
        for (id, source) in plan.sources.iter().copied().enumerate() {
            let input = match source {
                Some(Source::Cell) if id != plan.dst => {
                    let base = self.column_base(id, j);
                    self.load_pair(base, bytes)
                }
                Some(Source::Row) => {
                    let base = self.element_address(id, zero);
                    self.load_pair(base, bytes)
                }
                Some(s @ (Source::Column | Source::Scalar)) => self.column_value(s, id, j, None)?,
                _ => continue,
            };
            plan.pairs.inputs[id] = Input::Packed(input);
        }
        self.begin_pairs();
        self.each_pass(pass, |this, k| {
            plan.pairs.inputs[plan.dst] = Input::Packed(this.b.use_var(value));
            for (id, source) in plan.sources.iter().copied().enumerate() {
                let input = match source {
                    Some(Source::RowByPass) => {
                        let base = this.column_base(id, k);
                        this.load_pair(base, bytes)
                    }
                    Some(s @ (Source::ColumnByPass | Source::PassByColumn)) => {
                        this.column_value(s, id, j, Some(k))?
                    }
                    _ => continue,
                };
                plan.pairs.inputs[id] = Input::Packed(input);
            }
            let values = this.packed_values(&plan.pairs, zero)?;
            let result = this.scalar_value(values[plan.dst]);
            this.b.def_var(value, result);
            Some(())
        })?;
        self.finish_pairs()?;
        let result = self.b.use_var(value);
        let lo = self.b.ins().extractlane(result, 0);
        let hi = self.b.ins().extractlane(result, 1);
        let high = self.b.ins().iadd(dst, bytes);
        self.b.ins().store(MEM, lo, dst, 0);
        self.b.ins().store(MEM, hi, high, 0);
        let next = self.b.ins().iadd_imm_s(j, 1);
        self.b.def_var(pos, next);
        let done = self.b.ins().icmp(I::Equal, next, len);
        self.loop_test(done, top);
        Some(())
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
            self.b.ins().load(F64, MEM, addr, 0)
        };
        Some(self.b.ins().splat(F64X2, value))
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
            for (id, source) in plan.sources.iter().enumerate() {
                let input = match *source {
                    Some(Source::Cell) => Input::Buffer(self.column_base(id, j)),
                    None | Some(Source::Row | Source::RowByPass) => continue,
                    Some(source) => Input::Packed(self.column_value(source, id, j, pass)?),
                };
                inputs.push((id, input));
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

        self.begin_pairs();
        let row = self.counter(first);
        let (inner, finished) = self.start_loop();
        let i = self.b.use_var(row);
        let more = self.b.ins().icmp(I::UnsignedLessThan, i, even);
        self.loop_test(more, finished);
        let bytes = self.b.ins().imul_imm_s(i, 8);
        for (id, source) in plan.sources.iter().enumerate() {
            if matches!(source, Some(Source::Row | Source::RowByPass)) {
                let addr = if *source == Some(Source::Row) {
                    self.element_address(id, i)
                } else {
                    self.matrix_address(id, i, pass?)
                };
                plan.pairs.inputs[id] = Input::Packed(self.b.ins().load(F64X2, MEM, addr, 0));
            }
        }
        for (base, inputs) in columns {
            for (id, input) in inputs {
                plan.pairs.inputs[id] = input;
            }
            let values = self.packed_values(&plan.pairs, bytes)?;
            let result = self.scalar_value(values[plan.dst]);
            let addr = self.b.ins().iadd(base, bytes);
            self.b.ins().store(MEM, result, addr, 0);
        }
        let next = self.b.ins().iadd_imm_s(i, 2);
        self.b.def_var(row, next);
        self.b.ins().jump(inner, &[]);
        self.b.switch_to_block(finished);
        self.finish_pairs()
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
