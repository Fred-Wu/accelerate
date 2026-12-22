//! Block the common rows of independent column dot products. Complete
//! 4 x 4 tiles run first, then the original loops cover the boundaries.
use super::{
    DOUBLE, Emitter, Expr, F, F64, F64X2, Group, I, I64, InstBuilder, MEM, Sequence, Slot, Stmt,
    Value, offset_of,
};

const BLOCK_ROWS: i64 = 1024;

pub(in crate::jit) struct Plan<'a> {
    left: usize,
    right: usize,
    group: Group<'a>,
    acc: usize,
    columns: &'a Sequence,
    triangular: bool,
    body: &'a Stmt,
    rest: &'a [Stmt],
    extra: Option<&'a Expr>,
}

pub(in crate::jit) struct Tiles<'a> {
    plan: Plan<'a>,
    rows: Value,
    width: Value,
    first: Value,
    stop: Value,
}

fn invariant(expr: &Expr, written: &[usize]) -> bool {
    match expr {
        Expr::Scalar(s) => !written.contains(s),
        Expr::Literal(..) | Expr::Size(..) => true,
        _ => false,
    }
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
        if dots.product || group.output.column != Some(j) {
            return None;
        }
        let (x, y) = (dots.x, dots.y?);
        let (left, right) = match (x.column, y.column) {
            (Some(a), Some(b)) if a == *k && b == j => (x.id, y.id),
            (Some(a), Some(b)) if b == *k && a == j => (y.id, x.id),
            _ => return None,
        };

        // A following independent reduction may write a vector or a separate
        // output column. Its bounds and inputs must survive loop interchange.
        let mut written = vec![j, *k, group.row, dots.acc];
        let mut extra = None;
        if !rest.is_empty() {
            let [
                Stmt::Set(v, at, Expr::Literal(_, DOUBLE)),
                Stmt::For(r, Sequence::Count(n), update),
                Stmt::Set(out, indices, Expr::Scalar(result)),
            ] = rest
            else {
                return None;
            };
            if !at.is_empty() || v != result || *v == dots.acc || [left, right].contains(out) {
                return None;
            }
            written.extend([*r, *v]);
            let last = self.reduction(*r, update, Some(j))?;
            if last.group.is_some()
                || last.acc != *v
                || !invariant(n, &written)
                || last.x.id == dst
                || last.y.is_some_and(|y| y.id == dst)
            {
                return None;
            }
            match indices.as_slice() {
                [Expr::Scalar(a)] if *a == j && *out != dst => {}
                [Expr::Scalar(a), col] if *a == j && invariant(col, &written) => {
                    if *out == dst {
                        extra = Some(col);
                    }
                }
                _ => return None,
            }
        }
        let triangular = matches!(count, Expr::Scalar(id) if *id == j);
        let Sequence::Count(rows) = group.rows else {
            return None;
        };
        if !invariant(rows, &written) || (!triangular && !invariant(count, &written)) {
            return None;
        }
        Some(Plan {
            left,
            right,
            group,
            acc: dots.acc,
            columns,
            triangular,
            body: inner,
            rest,
            extra,
        })
    }

    fn matrix_span(&mut self, id: usize, rows: Value, cols: Value) {
        self.read(id);
        for (count, dim) in [
            (rows, offset_of!(Slot, rows)),
            (cols, offset_of!(Slot, cols)),
        ] {
            let size = self.dim(id, dim);
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, size);
            self.guard(fits);
        }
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
        self.matrix_span(plan.left, rows, width);
        self.matrix_span(plan.right, rows, len);
        self.matrix_span(out, width, len);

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
        let complete = self.b.ins().band_imm_s(span, -4);
        let end = self.b.ins().iadd(first, complete);
        let initial = self.b.ins().icmp(I::Equal, start, zero);
        let wide = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, width, 4);
        let mut eligible = self.b.ins().band(initial, wide);
        if let Some(col) = plan.extra {
            let at = self.subscript(col, out, offset_of!(Slot, cols))?;
            let separate = self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, at, len);
            eligible = self.b.ins().band(eligible, separate);
        }
        let stop = self.b.ins().select(eligible, end, first);
        let tiles = Tiles {
            plan,
            rows,
            width,
            first,
            stop,
        };
        let done = self.b.create_block();
        let run = self.b.ins().icmp(I::UnsignedLessThan, first, stop);
        self.loop_test(run, done);

        let rpos = self.counter(zero);
        let rtop = self.loop_header();
        let begin = self.b.use_var(rpos);
        let next = self.b.ins().iadd_imm_s(begin, BLOCK_ROWS);
        let end = self.b.ins().umin(next, rows);

        let jpos = self.counter(first);
        let jtop = self.loop_header();
        let j = self.b.use_var(jpos);
        let count = if tiles.plan.triangular {
            self.b.ins().iadd_imm_s(j, 1)
        } else {
            width
        };
        let limit = self.b.ins().band_imm_s(count, -4);
        let kpos = self.counter(zero);
        let ktop = self.loop_header();
        let k = self.b.use_var(kpos);
        self.dot_tile(&tiles.plan, j, k, begin, end);
        let next = self.b.ins().iadd_imm_s(k, 4);
        self.b.def_var(kpos, next);
        let finished = self.b.ins().icmp(I::Equal, next, limit);
        self.loop_test(finished, ktop);
        let next = self.b.ins().iadd_imm_s(j, 4);
        self.b.def_var(jpos, next);
        let finished = self.b.ins().icmp(I::Equal, next, stop);
        self.loop_test(finished, jtop);
        self.b.def_var(rpos, end);
        let finished = self.b.ins().icmp(I::Equal, end, rows);
        self.b.ins().brif(finished, done, &[], rtop, &[]);
        self.b.switch_to_block(done);
        self.write(out);
        Some(tiles)
    }

    fn four_columns(&mut self, id: usize, column: Value, row: Value) -> [Value; 4] {
        let stride = self.dim(id, offset_of!(Slot, rows));
        let start = self.b.ins().imul(stride, column);
        let start = self.b.ins().iadd(start, row);
        let step = self.b.ins().imul_imm_s(stride, 8);
        let mut p = [self.element_address(id, start); 4];
        for c in 1..4 {
            p[c] = self.b.ins().iadd(p[c - 1], step);
        }
        p
    }

    fn dot_tile(&mut self, plan: &Plan, j: Value, k: Value, begin: Value, end: Value) {
        let zero = self.b.ins().iconst(I64, 0);
        let x = self.four_columns(plan.left, k, zero);
        let y = self.four_columns(plan.right, j, zero);
        let out = self.four_columns(plan.group.output.id, j, k);
        let sums = [(); 8].map(|_| self.b.declare_var(F64X2));
        // The private output carries the exact running values across blocks.
        // Only the first block starts with the literal from the R loop.
        let resume = self.b.create_block();
        let ready = self.b.create_block();
        let first = self.b.ins().icmp_imm_s(I::Equal, begin, 0);
        self.loop_test(first, resume);
        let seed = self.b.ins().f64const(plan.group.seed);
        let seed = self.b.ins().splat(F64X2, seed);
        for sum in sums {
            self.b.def_var(sum, seed);
        }
        self.b.ins().jump(ready, &[]);
        self.b.switch_to_block(resume);
        for (idx, sum) in sums.into_iter().enumerate() {
            let value = self
                .b
                .ins()
                .load(F64X2, MEM, out[idx / 2], (idx % 2 * 16) as i32);
            self.b.def_var(sum, value);
        }
        self.b.ins().jump(ready, &[]);
        self.b.switch_to_block(ready);

        let pos = self.counter(begin);
        let top = self.loop_header();
        let i = self.b.use_var(pos);
        let bytes = self.b.ins().imul_imm_s(i, 8);
        let mut load = |p| {
            let addr = self.b.ins().iadd(p, bytes);
            self.b.ins().load(F64, MEM, addr, 0)
        };
        let a = x.map(&mut load);
        let b = y.map(load);
        let pairs = [0, 2].map(|c| {
            let lo = self.b.ins().scalar_to_vector(F64X2, a[c]);
            self.b.ins().insertlane(lo, a[c + 1], 1)
        });
        for (c, value) in b.into_iter().enumerate() {
            let rhs = self.b.ins().splat(F64X2, value);
            for (p, lhs) in pairs.into_iter().enumerate() {
                let sum = sums[2 * c + p];
                let old = self.b.use_var(sum);
                let term = self.b.ins().fmul(lhs, rhs);
                let next = self.b.ins().fadd(old, term);
                self.b.def_var(sum, next);
            }
        }
        let next = self.b.ins().iadd_imm_s(i, 1);
        self.b.def_var(pos, next);
        let finished = self.b.ins().icmp(I::Equal, next, end);
        self.loop_test(finished, top);
        for (idx, sum) in sums.into_iter().enumerate() {
            let value = self.b.use_var(sum);
            let valid = self.b.ins().fcmp(F::Equal, value, value);
            let ok = self.b.ins().vall_true(valid);
            self.guard(ok);
            self.b
                .ins()
                .store(MEM, value, out[idx / 2], (idx % 2 * 16) as i32);
        }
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
        self.count_simd(elements);
        let full = self.b.create_block();
        let done = self.b.create_block();
        let more = self.b.ins().icmp(I::UnsignedLessThan, skip, count);
        self.loop_test(more, full);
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
