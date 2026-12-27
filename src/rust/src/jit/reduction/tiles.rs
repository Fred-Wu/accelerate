//! Block the common rows of independent column dot products. Complete
//! 4 x 4 tiles run first, then the original loops cover the boundaries.
use super::{
    Cells, Effects, Emitter, Expr, Group, I, I64, Input, InstBuilder, Selectors, Sequence, Slot,
    Stmt, Value, offset_of,
};

use super::super::hardware::HOST;
use crate::ir::Op;

pub(in crate::jit) struct Plan<'a> {
    left: Input,
    right: Input,
    group: Group<'a>,
    acc: usize,
    update: Op,
    term: Op,
    swapped: bool,
    columns: &'a Sequence,
    triangular: bool,
    body: &'a Stmt,
    rest: &'a [Stmt],
    extra: Option<(usize, Option<&'a Expr>)>,
    selectors: Selectors<'a>,
}

impl Plan<'_> {
    pub(in crate::jit) fn independent_rectangle(&self) -> bool {
        !self.triangular
            && self.selectors.0.is_empty()
            && ![self.left.id, self.right.id].contains(&self.group.output.id)
    }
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
        let stmts = crate::ir::statements(body);
        let [
            Stmt::For(k, columns @ Sequence::Count(count), inner),
            rest @ ..,
        ] = stmts
        else {
            return None;
        };
        // The tile covers the dot products only. An independent reduction
        // following the tile has its own extent and packing decision.
        let visits = self.visits_for(&stmts[0]).or(self.single_span);
        if !crate::ir::cost::worth_packing(visits, 2, 2) {
            return None;
        }
        let dots = self.reduction(*k, inner, Some(j))?;
        let group = dots.group?;
        let dst = group.output.id;
        // This tile resumes partial sums from the destination. A final
        // expression needs the old cell until the whole sum is ready.
        if group.result.is_some() || group.output.column != Some(j) {
            return None;
        }
        let (x, y) = (dots.x, dots.y?);
        let (left, right, swapped) = match (x.column, y.column) {
            (Some(a), Some(b)) if a == *k && b == j => (x, y, false),
            (Some(a), Some(b)) if b == *k && a == j => (y, x, true),
            _ => return None,
        };

        // A following independent reduction may write a vector or a separate
        // output column. Its bounds and inputs must survive loop interchange.
        let effects = Effects::inspect(stmts).with_counter(j);
        let mut extra = None;
        if !rest.is_empty() {
            let [
                Stmt::Set(v, at, seed),
                Stmt::For(r, Sequence::Count(n), update),
                Stmt::Set(out, indices, Expr::Scalar(result)),
            ] = rest
            else {
                return None;
            };
            seed.double_literal()?;
            if !at.is_empty() || v != result || *v == dots.acc || [left.id, right.id].contains(out)
            {
                return None;
            }
            let last = self.reduction(*r, update, Some(j))?;
            if last.group.is_some()
                || last.acc != *v
                || !effects.invariant(n)
                || last.x.id == dst
                || last.y.is_some_and(|y| y.id == dst)
            {
                return None;
            }
            let column = match indices.as_slice() {
                [Expr::Scalar(a)] if *a == j && *out != dst => None,
                [Expr::Scalar(a), col] if *a == j && effects.invariant(col) => Some(col),
                _ => return None,
            };
            extra = Some((*out, column));
        }
        let triangular = matches!(count, Expr::Scalar(id) if *id == j);
        let Sequence::Count(rows) = group.rows else {
            return None;
        };
        let mut selectors = Selectors::default();
        if !selectors.collect(effects, rows) || (!triangular && !selectors.collect(effects, count))
        {
            return None;
        }
        Some(Plan {
            left,
            right,
            group,
            acc: dots.acc,
            update: dots.update,
            term: dots.term,
            swapped,
            columns,
            triangular,
            body: inner,
            rest,
            extra,
            selectors,
        })
    }

    pub(in crate::jit) fn emit_tiles<'a>(
        &mut self,
        plan: Plan<'a>,
        start: Value,
        len: Value,
    ) -> Option<Tiles<'a>> {
        let width = if plan.triangular {
            len
        } else {
            self.sequence_len(plan.columns)?
        };
        // No tile exists when either inner loop is empty. Resume at
        // column zero and keep the evaluation order of the two bounds.
        let zero = self.b.ins().iconst(I64, 0);
        let first = if plan.triangular {
            self.b.ins().iconst(I64, 3)
        } else {
            zero
        };
        let done = self.b.create_block();
        let height = super::super::variable(self.b, zero);
        let covered = super::super::variable(self.b, first);
        self.loop_test(width, done);
        let rows = self.sequence_len(plan.group.rows)?;
        self.loop_test(rows, done);
        let out = plan.group.output.id;
        let mut layout = |input: Input, height, width| {
            let (base, step) =
                self.reduction_base(input, zero..height, Some((input.column?, zero..width)))?;
            Some((base, step?))
        };
        let matrices = [
            layout(plan.left, rows, width)?,
            layout(plan.right, rows, len)?,
            layout(plan.group.output, width, len)?,
        ];

        // In an upper triangle, columns 4..7 share rows 1..4, columns
        // 8..11 share rows 1..8, and so on. Never touch the lower triangle.
        let span = self.b.ins().isub(len, first);
        let span = self.b.ins().smax(span, zero);
        let (_, end) = self.full_groups(first, span, 4);
        let initial = self.b.ins().icmp(I::Equal, start, zero);
        let wide = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, width, 4);
        let mut eligible = self.b.ins().band(initial, wide);
        if let Some(clear) = plan.selectors.outside(self, out, width, zero..len, None)? {
            eligible = self.b.ins().band(eligible, clear);
        }
        // A second reduction writes one element per column, starting
        // at the beginning of its vector or a fixed matrix column.
        if let Some((id, column)) = plan.extra
            && (id == out || plan.selectors.0.iter().any(|(slot, _)| *slot == id))
        {
            let base = if let Some(col) = column {
                let at = self.subscript(col, id, offset_of!(Slot, cols))?;
                if id == out {
                    let separate = self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, at, len);
                    eligible = self.b.ins().band(eligible, separate);
                }
                let pitch = self.dim(id, offset_of!(Slot, rows));
                self.b.ins().imul(at, pitch)
            } else {
                zero
            };
            for &(slot, at) in &plan.selectors.0 {
                if slot == id {
                    let pos = self.sequence_index(id, at)?;
                    let offset = self.b.ins().isub(pos, base);
                    let clear = self
                        .b
                        .ins()
                        .icmp(I::UnsignedGreaterThanOrEqual, offset, len);
                    eligible = self.b.ins().band(eligible, clear);
                }
            }
        }
        let stop = self.b.ins().select(eligible, end, first);
        self.b.def_var(height, rows);
        self.b.def_var(covered, stop);
        let run = self.b.ins().icmp(I::UnsignedLessThan, first, stop);
        self.loop_test(run, done);

        let block = self.b.ins().iconst(I64, HOST.dots);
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
                    this.dot_tile(&plan, matrices, j, k, begin, end)
                })
            })
        })?;
        self.write(out);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(Tiles {
            plan,
            width,
            first,
            rows: self.b.use_var(height),
            stop: self.b.use_var(covered),
        })
    }

    fn dot_tile(
        &mut self,
        plan: &Plan,
        [left, right, output]: [(Value, Value); 3],
        j: Value,
        k: Value,
        begin: Value,
        end: Value,
    ) -> Option<()> {
        let bytes = self.b.ins().imul_imm_s(k, 8);
        let dst = self.b.ins().iadd(output.0, bytes);
        let mut columns = |(base, step), column| {
            let offset = self.b.ins().imul(step, column);
            let start = self.b.ins().iadd(base, offset);
            self.column_bases(start, Some(step))
        };
        let x = columns(left, k);
        let y = columns(right, j);
        let out = columns((dst, output.1), j);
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
                    let (x, y) = if plan.swapped { (rhs, lhs) } else { (lhs, rhs) };
                    let sum = sums[2 * c + p];
                    let term = this.binary_double(plan.term, x, y, [false; 2]);
                    let acc = this.b.use_var(sum.value);
                    let next =
                        this.binary_double(plan.update, acc, term, [false, plan.term == Op::Mul]);
                    this.b.def_var(sum.value, next);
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
        let empty = self.b.ins().icmp_imm_s(I::Equal, count, 0);
        let resume = self.b.ins().bor(more, empty);
        self.loop_test(resume, full);
        self.for_from(plan.group.column, plan.columns, plan.body, skip)?;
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
