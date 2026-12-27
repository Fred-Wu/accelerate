//! A product written as a sum per cell or as repeated updates. In a
//! triangle only one of the two output bounds depends on another counter.
use super::transform::{Transform, scalar};
use super::{
    Emitter, Expr, I, I64, InstBuilder, LOWER, MIRROR, ONE_X, ONE_Y, Passes, Product, SYMMETRIC,
    Stmt, TRANSPOSE_X, TRANSPOSE_Y, UPPER, VECTOR_X, VECTOR_Y, Value,
};
use crate::ir::{Effects, Factor, Sequence, forward_saved, shifted, statements};
use crate::jit::{DOUBLE, UNBOUND};

pub(in crate::jit) struct Nest<'a> {
    pub(super) product: Product,
    pub(super) seed: Option<&'a Expr>,
    pub(super) transforms: [Option<Transform>; 3],
    // Logical output row, output column, reduction index.
    axes: [(usize, Option<&'a Expr>, &'a Expr); 3],
    order: [usize; 3],
    offsets: [i64; 3],
    shifts: [[i64; 2]; 2],
    integer_singleton: bool,
    acc: Option<usize>,
    pub(super) update: Option<(usize, &'a Sequence, &'a [Expr])>,
    prefix: [&'a [Stmt]; 2],
    active: Option<Expr>,
    output: Option<crate::ir::Output<'a>>,
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn product_nest<'a>(
        &self,
        outer: usize,
        seq: &'a Sequence,
        body: &'a Stmt,
    ) -> Option<Nest<'a>> {
        if self.checked_path
            || self.counts.is_some()
            || self.prefer_indexed()
            || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
        {
            return None;
        }
        let (mut active, nest) = match crate::ir::single(body) {
            Stmt::If(test, yes, None) => (Some(test.clone()), crate::ir::single(yes)),
            stmt => (None, stmt),
        };
        let outer_guard = active.is_some();
        let Stmt::For(mid, middle, body) = nest else {
            return None;
        };
        let region = match crate::ir::single(body) {
            Stmt::If(test, yes, None) if !outer_guard => {
                active = Some(test.clone());
                statements(yes)
            }
            body => statements(body),
        };
        let writes = Effects::inspect(region)
            .with_counter(outer)
            .with_counter(*mid);
        let guard_before_prefix = active.is_some();
        let mut before_guard = 0;
        let mut inside = false;
        let (last, end, mut expr, dst, at, init, mirror, prefix, output) = if let Some(r) =
            crate::ir::Reduction::read_with(
                region,
                || self.locals.iter().map(|l| l.kind).collect(),
                Some(&mut active),
                |value| Transform::read(value, writes).is_some(),
            ) {
            if !matches!(self.locals[r.acc].kind, UNBOUND | DOUBLE) {
                return None;
            }
            inside = !guard_before_prefix && active.is_some();
            let store = r.store(&[outer, *mid])?;
            (
                r.counter,
                r.sequence,
                r.update,
                store.dst,
                store.at,
                Some((r.acc, r.seed)),
                store.mirror,
                [&[][..]; 2],
                store.output,
            )
        } else {
            // A pass predicate can surround the loop or just the store.
            // Keep its position relative to any saved factors.
            let (tail, prefix) = region.split_last()?;
            let mut unguard = |stmt: &'a Stmt, saved, inner| match crate::ir::single(stmt) {
                Stmt::If(test, yes, None) if active.is_none() => {
                    active = Some(test.clone());
                    before_guard = saved;
                    inside = inner;
                    crate::ir::single(yes)
                }
                stmt => stmt,
            };
            let Stmt::For(last, end, inner) = unguard(tail, prefix.len(), false) else {
                return None;
            };
            let inner = unguard(inner, prefix.len(), true);
            let (store, local) = statements(inner).split_last()?;
            let Stmt::Set(dst, at, expr) = unguard(store, prefix.len() + local.len(), true) else {
                return None;
            };
            (
                *last,
                end,
                std::borrow::Cow::Borrowed(expr),
                *dst,
                at.as_slice(),
                None,
                false,
                [prefix, local],
                None,
            )
        };
        let [row, col] = at else {
            return None;
        };
        let ((i, row_offset), (j, col_offset)) = (shifted(row)?, shifted(col)?);
        let loops = [(outer, seq), (*mid, middle), (last, end)];
        let &(k, reduction) = loops.iter().find(|(id, _)| *id != i && *id != j)?;
        if i == j
            || self.locals[dst].kind != DOUBLE
            || loops
                .iter()
                .any(|(id, _)| init.is_some_and(|(s, _)| s == *id))
        {
            return None;
        }
        // A saved factor may use only counters in scope at its original
        // assignment. Replay the final assignments in that same order.
        let destination = at;
        let mut saved = Vec::new();
        let mut unused = 0u64;
        for (index, stmt) in prefix.into_iter().flatten().enumerate() {
            let Stmt::Set(t, target, rhs) = stmt else {
                return None;
            };
            let inner = index >= prefix[0].len();
            let mut operand = rhs.clone();
            forward_saved(&mut operand, &saved, &mut 0)?;
            let (value, kind) = if let Expr::Element(id, ..) = &operand {
                (&operand, self.locals[*id].kind)
            } else {
                let (cell @ Expr::Element(id, _), map) = Transform::read(&operand, writes)? else {
                    return None;
                };
                (cell, map.kind(self.locals[*id].kind))
            };
            let Expr::Element(id, at) = value else {
                return None;
            };
            // A saved recurrence input exposes the cell before the last
            // store. Replaying it after the panel would load the new value.
            // Other reads from this matrix still require disjoint spans.
            if (*id == dst && crate::ir::same_cell(at, destination))
                || !target.is_empty()
                || [i, j, k, dst, *id].contains(t)
                || self.locals[*t].index.is_some()
                || unused & (1 << t) != 0
                || (self.locals[*t].kind != UNBOUND && self.locals[*t].kind != kind)
                || !at.iter().all(|index| {
                    shifted(index).is_some_and(|(axis, _)| {
                        [outer, *mid].contains(&axis) || (inner && axis == last)
                    })
                })
            {
                return None;
            }
            unused |= 1 << t;
            saved.push(stmt.clone());
        }
        if let Some(test) = &mut active {
            forward_saved(test, &saved[..before_guard], &mut unused)?;
            let stable = writes.without_counter(outer);
            let stable = if outer_guard {
                stable
            } else {
                stable.without_counter(*mid)
            };
            let stable = if inside {
                stable.without_counter(last)
            } else {
                stable
            };
            // Scanning all three axes would duplicate the full traversal.
            let reads = test.bindings();
            if !stable.invariant(test) || loops.iter().all(|(id, _)| reads & (1 << id) != 0) {
                return None;
            }
        }
        // A dot product may start with the old destination cell. The
        // tile then loads that cell once just like a repeated update.
        let mut seed_map = None;
        let seed = match init {
            None => None,
            Some((_, Expr::Element(t, p))) if *t == dst && crate::ir::same_cell(p, at) => None,
            Some((_, seed)) if scalar(seed) && writes.invariant(seed) => {
                let kinds: Vec<_> = self.locals.iter().map(|l| l.kind).collect();
                if seed.storage(&kinds)? != DOUBLE {
                    return None;
                }
                Some(seed)
            }
            Some((_, seed)) => {
                let (Expr::Element(t, p), map) = Transform::read(seed, writes)? else {
                    return None;
                };
                if *t != dst || !crate::ir::same_cell(p, at) {
                    return None;
                }
                seed_map = Some(map);
                None
            }
        };
        let acc = init.map(|x| x.0);
        if acc.is_some() && k != last {
            return None;
        }
        let (id, target) = acc.map_or((dst, at), |id| (id, &[][..]));
        if !saved.is_empty() {
            forward_saved(expr.to_mut(), &saved, &mut unused)?;
            if unused != 0 {
                return None;
            }
        }
        let mut types = None;
        let contraction = crate::ir::Contraction::read(
            &expr,
            id,
            target,
            [i, j, k],
            [row_offset, col_offset],
            |value| {
                if let Expr::Element(..) = value {
                    return Some((value, None));
                }
                let (cell @ Expr::Element(src, _), map) = Transform::read(value, writes)? else {
                    return None;
                };
                let kinds: &Vec<_> =
                    types.get_or_insert_with(|| self.locals.iter().map(|l| l.kind).collect());
                map.check(kinds[*src], kinds)?;
                Some((cell, Some(map)))
            },
        )?;
        let offsets = contraction.offsets;
        let factor = |input, transpose, vector, unit| match input {
            Factor::Matrix(m) => Some((m.slot, if m.transposed { transpose } else { 0 })),
            Factor::Vector(id) if id != dst => Some((id, vector)),
            Factor::One => Some((dst, unit)),
            _ => None,
        };
        let (x, tx) = factor(contraction.left, TRANSPOSE_X, VECTOR_X, ONE_X)?;
        let (y, ty) = factor(contraction.right, TRANSPOSE_Y, VECTOR_Y, ONE_Y)?;
        // Division promotes both operands. Other integer terms need
        // their overflow check before they reach the double accumulator.
        let ops = contraction.ops;
        let [first, second] = contraction.maps;
        if contraction.symmetric {
            for (a, b) in first.iter().zip(&second) {
                match (a, b) {
                    (None, None) => (),
                    (Some(a), Some(b)) if a.same(b) => (),
                    _ => return None,
                }
            }
        }
        let [left, right] = first;
        let kind = |id: usize, map: &Option<Transform>| {
            let storage = self.locals[id].kind;
            map.as_ref().map_or(storage, |m| m.kind(storage))
        };
        if ops.term.op.result(kind(x, &left), kind(y, &right)) != DOUBLE {
            return None;
        }
        let transforms = [left, right, seed_map];
        let mut flags = 0;
        if contraction.symmetric {
            flags |= SYMMETRIC;
        }
        let integral = |x: &Expr| {
            self.integer_expr(x)
                || matches!(x, Expr::Size(..))
                || matches!(x, Expr::Scalar(counter) if [i,j,k].contains(counter))
        };
        let axis = |id| {
            let (_, sequence) = loops.iter().find(|(name, _)| *name == id)?;
            let moving = |x: &Expr| matches!(x, Expr::Scalar(s) if [i,j,k].contains(s));
            match sequence {
                Sequence::Count(to) => Some((None, to)),
                Sequence::Range(from, to) | Sequence::Seq { from, to, .. }
                    if sequence.unit_step(false, moving(from) || moving(to), integral) =>
                {
                    Some((Some(from), to))
                }
                _ => None,
            }
        };
        let (mut row, mut col) = (axis(i)?, axis(j)?);
        let pass = axis(k)?;
        // A short contraction may have a single pass. With an explicit
        // unit step seq.int can then return a double endpoint. Test only
        // ambiguous reductions at runtime, keeping the cached longer path.
        let integer_singleton = reduction.unit_step(false, true, integral);
        let position = |id| loops.iter().position(|(name, _)| *name == id);
        for (id, bound, other, opposite, upper, lower) in [
            (i, &mut row, j, col, UPPER, LOWER),
            (j, &mut col, i, axis(i)?, LOWER, UPPER),
        ] {
            // Replace the moving endpoint by the outer extent. Check the
            // fixed endpoints agree at runtime before clipping the tile.
            if position(id)? > position(other)? {
                if matches!(bound.0, Some(Expr::Scalar(s)) if *s == other) {
                    bound.0 = opposite.0;
                    flags |= lower;
                } else if matches!(bound.1, Expr::Scalar(s) if *s == other) {
                    bound.1 = opposite.1;
                    flags |= upper;
                }
            }
        }
        if flags & (UPPER | LOWER) != 0 && row_offset != col_offset {
            return None;
        }
        if mirror {
            if flags & (UPPER | LOWER) == 0 {
                return None;
            }
            flags |= MIRROR;
        }
        let axes = [(i, row.0, row.1), (j, col.0, col.1), (k, pass.0, pass.1)];
        // Only stable endpoints can move out of a tile. A moving
        // triangular edge has already been replaced by its envelope.
        if axes
            .iter()
            .flat_map(|&(_, from, to)| from.into_iter().chain([to]))
            .any(|bound| !writes.invariant(bound))
        {
            return None;
        }
        Some(Nest {
            product: Product {
                dst,
                x,
                y,
                flags: flags | tx | ty,
                seed: None,
                origins: None,
                maps: [None; 3],
                output: None,
                ops,
            },
            transforms,
            seed,
            axes,
            offsets,
            shifts: contraction.shifts,
            integer_singleton,
            order: crate::ir::cost::product_order(loops.map(|(id, _)| id), i, j),
            acc,
            update: (acc.is_none() && k == *mid).then_some((last, end, at)),
            active,
            output,
            prefix,
        })
    }

    pub(in crate::jit) fn run_product(
        &mut self,
        nest: Nest,
        start: Value,
        fallback: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let ordinary = self.b.create_block();
        let reads = self.product_reads();
        self.emit_product(nest, start, ordinary)?;
        self.update_fallback(ordinary, |this| {
            this.restore_product_reads(&reads);
            fallback(this)
        })
    }

    pub(super) fn emit_product(
        &mut self,
        nest: Nest,
        start: Value,
        ordinary: crate::jit::Block,
    ) -> Option<()> {
        let Nest {
            mut product,
            transforms,
            seed,
            axes,
            offsets,
            shifts,
            integer_singleton,
            order,
            acc,
            active,
            output,
            prefix,
            ..
        } = nest;
        let fresh = self.b.ins().icmp_imm_s(I::Equal, start, 0);
        self.loop_test(fresh, ordinary);
        let zero = self.b.ins().iconst(I64, 0);
        let mut starts = [zero; 3];
        let mut ends = [zero; 3];
        // Visit bounds in R order. An empty or descending interval keeps
        // the original traversal, including any unevaluated inner bounds.
        for axis in order {
            let (_, from, to) = axes[axis];
            let offset = offsets[axis];
            if let Some(from) = from {
                let value = self.sequence_value(from)?;
                let first = self.endpoint(value)?;
                starts[axis] = self.b.ins().iadd_imm_s(first, offset - 1);
            } else if offset != 0 {
                starts[axis] = self.b.ins().iconst(I64, offset);
            }
            if from.is_some() || offset != 0 {
                let valid = self
                    .b
                    .ins()
                    .icmp_imm_s(I::SignedGreaterThanOrEqual, starts[axis], 0);
                self.loop_test(valid, ordinary);
            }
            let value = self.sequence_value(to)?;
            let end = self.endpoint(value)?;
            ends[axis] = self.b.ins().iadd_imm_s(end, offset);
            let forward = self
                .b
                .ins()
                .icmp(I::SignedGreaterThan, ends[axis], starts[axis]);
            self.loop_test(forward, ordinary);
        }
        let [top, left, begin] = starts;
        let [bottom, right, end] = ends;
        if !integer_singleton {
            let length = self.b.ins().isub(end, begin);
            let distinct = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, length, 1);
            self.loop_test(distinct, ordinary);
        }
        let tri = product.flags & (UPPER | LOWER) != 0;
        if tri || product.flags & SYMMETRIC != 0 {
            for (a, b) in [(top, left), (bottom, right)] {
                let square = self.b.ins().icmp(I::Equal, a, b);
                self.loop_test(square, ordinary);
            }
        }
        let passes = Passes {
            reverse: false,
            id: axes[2].0,
            start: begin,
            end,
        };
        let enough = self.packable(
            product,
            top..bottom,
            left..right,
            passes,
            false,
            crate::ir::cost::product_depth(order),
        );
        self.loop_test(enough, ordinary);
        if let Some(test) = active {
            // The original guard may skip a read or preserve a previous
            // temporary. Prove every pass active before requiring any
            // conditionally accessed span, including the destination.
            let check = |this: &mut Self| {
                // Only condition failures can resume the original traversal.
                // Header polls still return interrupts to the caller.
                let bail = std::mem::replace(&mut this.bail, ordinary);
                // Forwarded factors have already rounded in the source.
                let flag = this.with_strict_arithmetic(|e| e.condition(&test))?;
                this.bail = bail;
                this.loop_test(flag, ordinary);
                Some(())
            };
            let reads = test.bindings();
            let mut scan = order
                .into_iter()
                .filter(|&axis| reads & (1 << axes[axis].0) != 0);
            if let Some(axis) = scan.next() {
                let a = axes[axis].0;
                let second = scan.next();
                self.for_range(starts[axis], ends[axis], 1, |this, pos| {
                    let one_based = this.b.ins().iadd_imm_s(pos, 1 - offsets[axis]);
                    this.locals[a].index = Some(crate::jit::LoopIndex {
                        one_based,
                        bound: None,
                    });
                    let Some(middle) = second else {
                        check(this)?;
                        this.locals[a].index = None;
                        return Some(());
                    };
                    let b = axes[middle].0;
                    // The envelope is rectangular only for scheduling. When
                    // both output axes enclose the predicate, its iteration
                    // space ends (or starts) at the original diagonal.
                    let (from, to) = if tri && axis != 2 && middle != 2 {
                        if (product.flags & UPPER != 0) == (middle == 0) {
                            (starts[middle], this.b.ins().iadd_imm_s(pos, 1))
                        } else {
                            (pos, ends[middle])
                        }
                    } else {
                        (starts[middle], ends[middle])
                    };
                    this.for_range(from, to, 1, |this, p| {
                        let one_based = this.b.ins().iadd_imm_s(p, 1 - offsets[middle]);
                        this.locals[b].index = Some(crate::jit::LoopIndex {
                            one_based,
                            bound: None,
                        });
                        check(this)?;
                        this.locals[b].index = None;
                        Some(())
                    })?;
                    this.locals[a].index = None;
                    Some(())
                })?;
            } else {
                check(self)?;
            }
        }
        self.matrix_span(product.dst, bottom, right);
        let mut origins = [zero; 2];
        for (axis, (id, rows, cols, flag, vector, unit)) in [
            (
                product.x,
                top..bottom,
                begin..end,
                TRANSPOSE_X,
                VECTOR_X,
                ONE_X,
            ),
            (
                product.y,
                begin..end,
                left..right,
                TRANSPOSE_Y,
                VECTOR_Y,
                ONE_Y,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if product.flags & unit != 0 {
                continue;
            }
            let mut translate = |span: std::ops::Range<Value>, shift: i64| {
                if shift == 0 {
                    return span;
                }
                let start = self.b.ins().iadd_imm_s(span.start, shift);
                let valid = self
                    .b
                    .ins()
                    .icmp_imm_s(I::SignedGreaterThanOrEqual, start, 0);
                self.loop_test(valid, ordinary);
                start..self.b.ins().iadd_imm_s(span.end, shift)
            };
            let [mut dr, mut dc] = shifts[axis];
            let mut rows = translate(rows, dr);
            let mut cols = translate(cols, dc);
            if product.flags & vector != 0 {
                self.read(id);
                let length = self.dim(id, std::mem::offset_of!(super::Slot, len));
                let (end, shift) = if axis == 0 {
                    (cols.end, dc)
                } else {
                    (rows.end, dr)
                };
                let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, end, length);
                self.guard(fits);
                origins[axis] = self.b.ins().iconst(I64, shift);
                continue;
            }
            if product.flags & flag != 0 {
                std::mem::swap(&mut rows, &mut cols);
                std::mem::swap(&mut dr, &mut dc);
            }
            self.matrix_span(id, rows.end, cols.end);
            if id == product.dst {
                self.disjoint_input([top..bottom, left..right], [rows, cols], ordinary);
            }
            if dr != 0 || dc != 0 {
                let pitch = self.dim(id, std::mem::offset_of!(super::Slot, rows));
                let col = self.b.ins().imul_imm_s(pitch, dc);
                origins[axis] = self.b.ins().iadd_imm_s(col, dr);
            }
        }
        product.origins = Some(origins);
        let mut saved = Vec::new();
        if let Some(seed) = seed {
            let value = self.expr(seed)?.for_cell(DOUBLE)?;
            product.seed = Some(value.0);
        }
        if let Some(output) = output {
            product.output = Some(self.compile_output(
                output,
                product.dst,
                axes.map(|a| a.0),
                offsets,
                &mut saved,
            )?);
        }
        for (axis, (id, map)) in [product.x, product.y, product.dst]
            .into_iter()
            .zip(transforms)
            .enumerate()
        {
            if let Some(map) = map {
                product.maps[axis] = Some(self.with_strict_arithmetic(|e| map.emit(e, id))?);
            }
        }
        self.packed_update(product, top..bottom, left..right, passes, false, None)?;
        self.write(product.dst);
        for (((id, _, _), size), offset) in axes.into_iter().zip(ends).zip(offsets) {
            let counter = self.b.ins().iadd_imm_s(size, -offset);
            self.assign_integer(id, counter)?;
        }
        for defs in prefix {
            self.with_strict_arithmetic(|e| e.block(defs, None))?;
        }
        if let Some([_, bindings]) = product.output {
            for (id, kind) in saved {
                let value =
                    self.b
                        .ins()
                        .load(crate::jit::F64, crate::jit::MEM, bindings, (8 * id) as i32);
                self.assign(id, &[], crate::jit::Number(value, kind))?;
            }
        } else if let Some(s) = acc {
            let row = self.b.ins().iadd_imm_s(bottom, -1);
            let col = self.b.ins().iadd_imm_s(right, -1);
            let ptr = self.matrix_address(product.dst, row, col);
            let v = self.load_element(product.dst, ptr);
            self.assign(s, &[], v)?;
        }
        let n = self.b.ins().isub(bottom, top);
        let m = self.b.ins().isub(right, left);
        let k = self.b.ins().isub(end, begin);
        let cells = if tri {
            let next = self.b.ins().iadd_imm_s(n, 1);
            let twice = self.b.ins().imul(n, next);
            self.b.ins().ushr_imm_s(twice, 1)
        } else {
            self.b.ins().imul(n, m)
        };
        let mut work = self.b.ins().imul(cells, k);
        if product.flags & SYMMETRIC != 0 {
            work = self.b.ins().iadd(work, work);
        }
        self.add_count(self.simd_elements, work);
        Some(())
    }
}
