//! Rectangular matrix updates. A row input is shared across columns,
//! a column input across rows, and a matrix input belongs to one cell.
mod fixed;
mod registers;

use super::sequence::Items;
use super::simd::{self, Input};
use super::{DOUBLE, Emitter, Expr, I, I64, InstBuilder, LoopIndex, Slot, Stmt, UNBOUND, Value};
use crate::jit::{
    dependence::{Effects, Selectors},
    lanes::Cells,
};
use crate::syntax::Sequence;
use std::mem::offset_of;

use super::hardware::HOST;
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
    Pass,
    RowByPass,
    PassByRow,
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

#[derive(Clone, Copy)]
struct Repeat<'a> {
    id: usize,
    columns: &'a Sequence,
    passes: &'a Sequence,
    moved: bool,
    inner: usize,
}

pub(super) struct Update<'a> {
    i: usize,
    j: usize,
    dst: usize,
    rows: &'a Sequence,
    selectors: Selectors<'a>,
    repeat: Option<Repeat<'a>>,
    prefix: &'a [Stmt],
    store: &'a Stmt,
    sources: Vec<Option<Source>>,
    pairs: simd::Plan<'a>,
    block_rows: bool,
}

pub(super) fn statements(stmt: &Stmt) -> &[Stmt] {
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

// Only one-based integer sequences can use the rectangular kernels.
// The direction of a colon range is checked on each invocation.
fn count_limit(seq: &Sequence) -> Option<&Expr> {
    match seq {
        Sequence::Count(n) => Some(n),
        Sequence::Range(from, to)
        | Sequence::Seq {
            from, to, by: None, ..
        } if super::bounds::literal(from) == Some(1) => Some(to),
        Sequence::Seq {
            from,
            to,
            by: Some(step),
            ..
        } if super::bounds::literal(from) == Some(1) && super::bounds::literal(step) == Some(1) => {
            Some(to)
        }
        _ => None,
    }
}

// Estimate from prepared values only. Evaluating a computed bound here
// would duplicate work and could change R's evaluation order.
fn prepared_count(seq: &Sequence, slots: &[Slot]) -> Option<u64> {
    super::range::prepared(count_limit(seq)?, slots)?
        .try_into()
        .ok()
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
        let Stmt::For(id, outer, body) = stmt else {
            return false;
        };
        let Some(plan) = self.update_plan(*id, outer, body) else {
            return false;
        };
        // Keep the count-based calibration. Unit ranges can run in
        // either direction, and repay reordering sooner on strided work.
        let strided_range = !matches!(outer, Sequence::Count(_))
            && (plan.repeat.is_some_and(|r| r.inner != plan.i)
                || plan.sources.contains(&Some(Source::PassByRow)));
        let (outer, columns) = plan
            .repeat
            .map_or((outer, None), |r| (r.passes, Some(r.columns)));
        update_shape(outer, columns, plan.rows, slots).is_some_and(|shape| {
            let limit = if strided_range {
                1 << 19
            } else {
                shape.compact_limit()
            };
            shape.assignments() <= limit
        })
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
        simd::arithmetic_cost(rhs, &mut |id, at| {
            block_rows &= id != dst;
            input(id, at)
        })?;
        if !rest.is_empty() {
            let [Stmt::Set(out, at, value)] = rest else {
                return None;
            };
            if *out != dst || at.len() != 2 || !input(*out, at) {
                return None;
            }
            simd::arithmetic_cost(value, &mut |id, at| id == *t || input(id, at))?;
            block_rows = false;
        }
        Some((Some(*t), block_rows))
    }

    pub(super) fn update_plan<'a>(
        &self,
        outer: usize,
        seq: &'a Sequence,
        body: &'a Stmt,
    ) -> Option<Update<'a>> {
        if self.prefer_indexed() || self.checked_path || self.counts.is_some() {
            return None;
        }
        let effects = Effects::inspect(statements(body)).with_counter(outer);
        // Only a perfect three-loop rectangle can move its pass loop.
        let (body, middle) = match statements(body) {
            [Stmt::For(id, n, inner)] if matches!(statements(inner), [Stmt::For(..)]) => {
                (inner.as_ref(), Some((*id, n)))
            }
            _ => (body, None),
        };
        let (inner, prefix) = statements(body).split_last()?;
        let Stmt::For(id, n, store) = inner else {
            return None;
        };
        let [stmt @ Stmt::Set(dst, at, _)] = statements(store) else {
            return None;
        };
        let [Expr::Scalar(i), Expr::Scalar(j)] = at.as_slice() else {
            return None;
        };
        let (i, j, dst) = (*i, *j, *dst);
        if i == j || self.locals[dst].kind != DOUBLE {
            return None;
        }
        let mut selectors = Selectors::default();
        if !selectors.collect(effects, count_limit(n)?) {
            return None;
        }
        // The two destination subscripts identify the physical axes.
        // Each cell visits the remaining axis in its original order.
        let (rows, repeat) = if let Some((mid, m)) = middle {
            count_limit(seq)?;
            if !selectors.collect(effects, count_limit(m)?) {
                return None;
            }
            let axes = [(outer, seq), (mid, m), (*id, n)];
            // seq.default with an explicit step preserves double
            // arguments. Its final R binding must remain a double.
            for (_, axis) in axes {
                if let Sequence::Seq {
                    from,
                    to,
                    by: Some(by),
                    seq_int: false,
                    ..
                } = axis
                    && ![from, to, by]
                        .iter()
                        .all(|x| self.integer_expr(x) || matches!(x, Expr::Size(..)))
                {
                    return None;
                }
            }
            let axis = |name| axes.iter().find(|(k, _)| *k == name).map(|&(_, s)| s);
            let (k, passes) = axes.into_iter().find(|&(k, _)| k != i && k != j)?;
            let moved = k != outer;
            // A relocated outer count must still describe the same
            // rectangle. Only replay invariant, side-effect-free bounds.
            if moved && (!selectors.0.is_empty() || !super::jam::fixed_sequence(seq, effects)) {
                return None;
            }
            (
                axis(i)?,
                Some(Repeat {
                    id: k,
                    columns: axis(j)?,
                    passes,
                    moved,
                    inner: *id,
                }),
            )
        } else if i == *id
            && j == outer
            && matches!((seq, n), (Sequence::Count(_), Sequence::Count(_)))
        {
            (n, None)
        } else {
            return None;
        };
        let (temp, block_rows) = self.column_setup(prefix, i, j, dst)?;
        let pass = repeat.map(|r| r.id);
        let mut sources = vec![None; self.locals.len()];
        let pairs = simd::Plan::analyze(
            sources.len(),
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
                    [Expr::Scalar(r)] if *r == i && id != dst => Source::Row,
                    [Expr::Scalar(c)] if *c == j && id != dst => Source::Column,
                    [Expr::Scalar(k)] if Some(*k) == pass && id != dst => Source::Pass,
                    _ if cell(at, i, j) => Source::Cell,
                    [Expr::Scalar(r), Expr::Scalar(c)] if id != dst => match pass {
                        Some(k) if *r == i && *c == k => Source::RowByPass,
                        Some(k) if *r == k && *c == i => Source::PassByRow,
                        Some(k) if *r == j && *c == k => Source::ColumnByPass,
                        Some(k) if *r == k && *c == j => Source::PassByColumn,
                        _ => return None,
                    },
                    _ => return None,
                };
                // A panel shares one load per input binding.
                sources[id]
                    .replace(source)
                    .is_none_or(|old| old == source)
                    .then_some(id)
            },
        )?;
        // A single sweep needs a reusable row input. Repeated sweeps
        // also reuse the output panel when every row gets the same value.
        if (repeat.is_none() && !sources.contains(&Some(Source::Row)))
            || (repeat.is_some() && sources[dst].is_some_and(|s| s != Source::Cell))
        {
            return None;
        }
        // When both inputs already stream along the innermost pass,
        // keep the grouped dot products instead of gathering x[k, i].
        if repeat.is_some_and(|r| r.inner == r.id)
            && sources.contains(&Some(Source::PassByRow))
            && sources.contains(&Some(Source::PassByColumn))
            && !sources.contains(&Some(Source::RowByPass))
            && !sources.contains(&Some(Source::ColumnByPass))
        {
            return None;
        }
        Some(Update {
            i,
            j,
            dst,
            rows,
            selectors,
            repeat,
            prefix,
            store: stmt,
            sources,
            pairs,
            block_rows,
        })
    }

    fn update_count(&mut self, seq: &Sequence, fallback: Option<super::Block>) -> Option<Value> {
        let (n, Items::Indices { stride, .. }) = self.sequence(seq)? else {
            return None;
        };
        if !matches!(seq, Sequence::Count(_)) {
            let ascending = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
            self.loop_test(ascending, fallback?);
        }
        Some(n)
    }

    pub(super) fn emit_updates(
        &mut self,
        mut plan: Update,
        start: Value,
        len: Value,
        stride: Value,
        fallback: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        // For a short, wide output, a contiguous column input or
        // register-resident inner sum is cheaper than many tiny panels.
        let short_limit = plan.repeat.and_then(|r| {
            if r.inner == plan.j {
                Some(3)
            } else if r.inner == r.id {
                // A contiguous pass loop already packs the reduction.
                // Short strips lose that benefit on the odd row.
                Some(if plan.sources.contains(&Some(Source::PassByColumn)) {
                    super::locality::MIN_ROWS - 1
                } else {
                    4
                })
            } else {
                None
            }
        });
        let ranges = plan.repeat.is_some_and(|r| {
            [r.passes, r.columns, plan.rows]
                .iter()
                .any(|s| !matches!(s, Sequence::Count(_)))
        });
        let overlap = (ranges
            || !plan.selectors.0.is_empty()
            || plan.repeat.is_some_and(|r| r.moved)
            || short_limit.is_some())
        .then(|| self.b.create_block());
        if ranges {
            let ascending = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
            self.loop_test(ascending, overlap?);
        }
        let (start, len, pass) = if let Some(r) = plan.repeat {
            let end = if r.moved {
                // A resumed search can start in the middle of a row or
                // column range. The original traversal owns that suffix.
                let full = self.b.ins().icmp(I::Equal, start, zero);
                self.loop_test(full, overlap?);
                self.update_count(r.passes, overlap)?
            } else {
                len
            };
            (
                zero,
                self.update_count(r.columns, overlap)?,
                Some(Passes {
                    id: r.id,
                    start,
                    end,
                }),
            )
        } else {
            (start, len, None)
        };
        let rows = if plan.selectors.0.is_empty() {
            self.update_count(plan.rows, overlap)?
        } else {
            let overlap = overlap?;
            // The prefix can replace an invalid count before R reads it.
            // Failed speculative reads must resume the original column loop.
            let bail = std::mem::replace(&mut self.bail, overlap);
            let extra_row = match plan.prefix {
                [_, Stmt::Set(_, at, _)] => {
                    Some(self.subscript(&at[0], plan.dst, offset_of!(Slot, rows))?)
                }
                _ => None,
            };
            let rows = self.update_count(plan.rows, Some(overlap))?;
            let clear = plan
                .selectors
                .outside(self, plan.dst, rows, start..len, extra_row)??;
            self.bail = bail;
            self.loop_test(clear, overlap);
            rows
        };
        if let Some(limit) = short_limit {
            let tall = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, rows, limit);
            let narrow = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedLessThanOrEqual, len, REGISTER_COLUMNS);
            let mut profitable = self.b.ins().bor(tall, narrow);
            if plan.repeat.is_some_and(|r| r.inner == plan.j)
                && plan.sources.contains(&Some(Source::PassByColumn))
            {
                let reuse = self
                    .b
                    .ins()
                    .icmp_imm_s(I::UnsignedGreaterThan, pass?.end, 4);
                profitable = self.b.ins().bor(profitable, reuse);
            }
            self.loop_test(profitable, overlap?);
        }
        self.matrix_span(plan.dst, rows, len);
        for (id, source) in plan.sources.iter().enumerate() {
            match source {
                Some(Source::Cell) if id != plan.dst => self.matrix_span(id, rows, len),
                Some(Source::RowByPass) => self.matrix_span(id, rows, pass?.end),
                Some(Source::PassByRow) => self.matrix_span(id, pass?.end, rows),
                Some(Source::ColumnByPass) => self.matrix_span(id, len, pass?.end),
                Some(Source::PassByColumn) => self.matrix_span(id, pass?.end, len),
                Some(Source::Row | Source::Column | Source::Pass) => {
                    self.read(id);
                    let n = match source {
                        Some(Source::Row) => rows,
                        Some(Source::Pass) => pass?.end,
                        _ => len,
                    };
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
            let fits = if plan.sources.contains(&Some(Source::PassByColumn)) {
                short
            } else {
                self.b.ins().band(short, narrow)
            };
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
                self.b.ins().iconst(I64, HOST.stream)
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
        if let Some(overlap) = overlap {
            let join = self.b.create_block();
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(overlap);
            fallback(self)?;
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
        let strip = if plan.sources.contains(&Some(Source::PassByRow)) {
            SHORT_ROWS
        } else {
            HOST.panel
        };
        let mut height = self.b.ins().iconst(I64, strip);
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
        // A register tile walks k first. Small pitches stream well, but
        // long strides can evict the next row pair before it is reused.
        // Check the physical pitch even for a short logical rectangle.
        let mut pitch = None;
        for (id, source) in plan.sources.iter().enumerate() {
            if matches!(source, Some(Source::RowByPass | Source::ColumnByPass)) {
                let n = self.dim(id, offset_of!(Slot, rows));
                pitch = Some(pitch.map_or(n, |prev| self.b.ins().umax(prev, n)));
            }
        }
        if let Some(pitch) = pitch
            && plan.sources[plan.dst] == Some(Source::Cell)
        {
            let grouped = self.b.ins().icmp_imm_s(I::NotEqual, full, 0);
            let strided = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, pitch, 32);
            let use_batches = self.b.ins().band(grouped, strided);
            let cap = self.b.ins().iconst(I64, HOST.passes);
            let limited = self.b.ins().umin(step, cap);
            step = self.b.ins().select(use_batches, limited, step);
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
                let begin = if width == COLUMNS && plan.sources[plan.dst] == Some(Source::Cell) {
                    this.register_panel(plan, pass, column, first, end)?
                } else {
                    first
                };
                let done = this.b.create_block();
                let more = this.b.ins().icmp(I::UnsignedLessThan, begin, end);
                this.loop_test(more, done);
                this.each_pass(pass, |this, k| {
                    this.update_panel(plan, begin, end, column, width, Some(k))
                })?;
                this.b.ins().jump(done, &[]);
                this.b.switch_to_block(done);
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
                Source::Pass => self.element_address(id, pass?),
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
            for (id, source) in plan.sources.iter().enumerate() {
                let input = match *source {
                    Some(Source::Cell) => Input::Buffer(simd::Stream {
                        base: self.column_base(id, j),
                        pitch: None,
                    }),
                    None | Some(Source::Row | Source::RowByPass | Source::PassByRow) => continue,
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

        self.pair_range(first, even, 1, |this, i| {
            let bytes = this.b.ins().imul_imm_s(i, 8);
            for (id, source) in plan.sources.iter().enumerate() {
                let cells = match source {
                    Some(Source::Row) => Cells::Pair(this.element_address(id, i), 0),
                    Some(Source::RowByPass) => Cells::Pair(this.matrix_address(id, i, pass?), 0),
                    Some(Source::PassByRow) => {
                        let addr = this.matrix_address(id, pass?, i);
                        let pitch = this.dim(id, offset_of!(Slot, rows));
                        Cells::Strided(addr, this.b.ins().imul_imm_s(pitch, 8))
                    }
                    _ => continue,
                };
                plan.pairs.inputs[id] = Input::Packed(this.load_cells(cells));
            }
            for (base, inputs) in &columns {
                for &(id, input) in inputs {
                    plan.pairs.inputs[id] = input;
                }
                let values = this.packed_body(&plan.pairs, i, None, false)?;
                let result = this.scalar_value(values[plan.dst]);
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
