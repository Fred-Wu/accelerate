//! A checked rank-k update, including the rectangular part of a triangular
//! sweep. Pack strided inputs once, then reuse them across output columns.
//! The generated loop retains the bounds, dependence and exit-state proofs.
mod band;
mod fold;
mod guards;
mod output;
mod prefix;
mod products;
mod transform;
use transform::Map;

use band::Band;

use super::{Emitter, Expr, HOST, I, I64, InstBuilder, Passes, Slot, Source, Stmt, Update, Value};
use crate::ir::{FoldOps, Op};
use crate::jit::{AbiParam, Run};
use cranelift_codegen::ir::Signature;
use std::{
    mem::offset_of,
    ops::Range,
    sync::{Arc, OnceLock},
};

const SUB: usize = 1;
const REVERSE: usize = 2;
const SKIP_ZERO: usize = 4;
const TRANSPOSE_X: usize = 8;
const TRANSPOSE_Y: usize = 16;
const FUSE: usize = 32;
const UPPER: usize = 64;
const LOWER: usize = 128;
const MIRROR: usize = 256;
const RESET: usize = 512;
const SYMMETRIC: usize = 1024;
const BAND: usize = 2048;
const DIVIDE: usize = 4096;
const MULTIPLY: usize = 8192;
const VECTOR: usize = 16384;
const ALL_COLUMNS: usize = 32768;
const VECTOR_X: usize = 1 << 16;
const VECTOR_Y: usize = 1 << 17;
const ONE_X: usize = 1 << 18;
const ONE_Y: usize = 1 << 19;
const ASYMMETRIC: usize = 1 << 20;
const MATRIX_SEED: usize = 1 << 21;

#[derive(Clone, Copy)]
enum Seed {
    Scalar(Value),
    Matrix(usize),
}

#[derive(Clone, Copy)]
pub(super) struct Product {
    dst: usize,
    x: usize,
    y: usize,
    flags: usize,
    seed: Option<Seed>,
    origins: Option<[Value; 2]>,
    maps: [Option<(usize, Value)>; 3],
    pub(super) ops: FoldOps,
    output: Option<[Value; 2]>,
}

impl Product {
    pub(super) fn factors(self) -> [(usize, bool); 2] {
        [
            (self.x, self.flags & TRANSPOSE_X != 0),
            (self.y, self.flags & TRANSPOSE_Y == 0),
        ]
    }
}

impl Update<'_> {
    pub(super) fn packed_product(&self, slots: &[Slot]) -> Option<Product> {
        let Stmt::Set(dst, at, rhs) = self.store else {
            return None;
        };
        let (mut ops, [lhs, rhs]) = FoldOps::read(rhs, *dst, at)?;
        // The layout proof below supplies precisely one row and one
        // column input. A saved scalar has the source of its original load.
        let row = |e: &Expr| match e {
            Expr::Element(_, at) => Some(
                at.iter()
                    .any(|x| matches!(x,Expr::Scalar(id) if *id == self.i)),
            ),
            Expr::Scalar(id) => Some(matches!(
                self.sources[*id]?,
                Source::RowByPass | Source::PassByRow
            )),
            _ => None,
        };
        match (row(lhs)?, row(rhs)?) {
            (true, false) => (),
            (false, true) => ops.term = ops.term.swapped(),
            _ => return None,
        }
        let mut flags = 0;
        // panel_inputs assigned distinct slots for reads of one physical
        // matrix through several axes, including saved scalar inputs.
        let mut x = None;
        let mut y = None;
        for (slot, source) in self.sources.iter().enumerate() {
            let id = Some(self.bindings[slot]);
            match source {
                Some(Source::RowByPass) => x = id,
                Some(Source::PassByRow) => {
                    x = id;
                    flags |= TRANSPOSE_X;
                }
                Some(Source::PassByColumn) => y = id,
                Some(Source::ColumnByPass) => {
                    y = id;
                    flags |= TRANSPOSE_Y;
                }
                Some(Source::Cell) if slot == self.dst => (),
                None => (),
                _ => return None,
            }
        }
        let (x, y) = (x?, y?);
        // The general SIMD expression retains checked integer arithmetic.
        // A fixed or packed tile can widen only a double-valued term.
        if ops.term.op.result(slots[x].kind, slots[y].kind) != crate::DOUBLE {
            return None;
        }
        Some(Product {
            dst: self.dst,
            x,
            y,
            flags,
            seed: None,
            origins: None,
            maps: [None; 3],
            ops,
            output: None,
        })
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packable(
        &mut self,
        product: Product,
        rows: Range<Value>,
        cols: Range<Value>,
        pass: Passes,
        sparse: bool,
        minimum_depth: i64,
    ) -> Value {
        let n = self.b.ins().isub(rows.end, rows.start);
        let m = self.b.ins().isub(cols.end, cols.start);
        let k = self.b.ins().isub(pass.end, pass.start);
        let cells = self.b.ins().imul(n, m);
        // Testing inactive columns and packing them again costs more than
        // the existing register loop on small ordered triangular sweeps.
        let guarded = sparse && !self.arithmetic.fuse();
        use crate::ir::cost::{MIN_PRODUCT_AXIS, MIN_PRODUCT_CELLS, MIN_PRODUCT_WORK};
        let minimum = if guarded { 1 << 17 } else { MIN_PRODUCT_CELLS };
        let mut ok = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, cells, minimum);
        if !guarded {
            // A deep reduction amortises packing even when the output is
            // a small diagonal block. Count work up to one cache panel.
            let depth = self.b.ins().iconst(I64, HOST.depth);
            let useful = self.b.ins().umin(k, depth);
            let work = self.b.ins().imul(cells, useful);
            let deep =
                self.b
                    .ins()
                    .icmp_imm_s(I::UnsignedGreaterThanOrEqual, work, MIN_PRODUCT_WORK);
            ok = self.b.ins().bor(ok, deep);
        }
        if guarded {
            let threads = self.b.ins().load(
                I64,
                crate::jit::LAYOUT,
                self.run,
                offset_of!(Run, threads) as i32,
            );
            let parallel = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, threads, 1);
            ok = self.b.ins().band(ok, parallel);
        }

        for (size, min) in [
            (n, MIN_PRODUCT_AXIS),
            (m, MIN_PRODUCT_AXIS),
            (k, minimum_depth),
        ] {
            let enough = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedGreaterThanOrEqual, size, min);
            ok = self.b.ins().band(ok, enough);
        }
        if sparse {
            // An inactive pivot need not have a coefficient column.
            // Read only prepared dimensions here, without forcing x.
            let mut end = [rows.end, pass.end];
            if product.flags & TRANSPOSE_X != 0 {
                end.reverse();
            }
            for (dim, count) in [offset_of!(Slot, rows), offset_of!(Slot, cols)]
                .into_iter()
                .zip(end)
            {
                let size = self.dim(product.x, dim);
                let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, size);
                ok = self.b.ins().band(ok, fits);
            }
        }
        ok
    }

    pub(super) fn packed_update(
        &mut self,
        product: Product,
        rows: Range<Value>,
        cols: Range<Value>,
        pass: Passes,
        sparse: bool,
        band: Option<Band>,
    ) -> Option<()> {
        self.sliced = None;
        let mut flags = product.flags;
        let kernel = if let Some(subtract) = product.ops.product() {
            if subtract {
                flags |= SUB;
            }
            self.b.ins().iconst(I64, 0)
        } else {
            if matches!(product.ops.term.op, Op::Sub | Op::Div) {
                flags |= ASYMMETRIC;
            }
            self.compile_fold(
                product.ops,
                sparse,
                band.is_some(),
                self.locals[product.x].kind != crate::DOUBLE,
            )?
        };
        let mut diagonal = 0;
        if let Some(band) = band {
            flags |= BAND;
            if let Band::Scale { id, divide, vector } = band {
                flags |= if divide { DIVIDE } else { MULTIPLY };
                diagonal = id;
                if vector {
                    flags |= VECTOR;
                    self.read(id);
                    let len = self.dim(id, offset_of!(Slot, len));
                    let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, pass.end, len);
                    self.guard(fits);
                } else {
                    self.matrix_span(id, pass.end, pass.end);
                }
            }
        }
        let diagonal = self.b.ins().iconst(I64, diagonal as i64);
        if sparse {
            flags |= SKIP_ZERO;
        }
        if pass.reverse {
            flags |= REVERSE;
        }
        if self.arithmetic.fuse() {
            flags |= FUSE;
        }
        let seed = match product.seed {
            Some(Seed::Scalar(value)) => {
                flags |= RESET;
                self.b.ins().bitcast(I64, crate::jit::MEM, value)
            }
            Some(Seed::Matrix(id)) => {
                flags |= MATRIX_SEED;
                self.b.ins().iconst(I64, id as i64)
            }
            None => self.b.ins().iconst(I64, 0),
        };
        let [dst, x, y, flags] =
            [product.dst, product.x, product.y, flags].map(|v| self.b.ins().iconst(I64, v as i64));
        let [store, bindings] = product
            .output
            .unwrap_or_else(|| [self.b.ins().iconst(I64, 0); 2]);
        let [dx, dy] = product
            .origins
            .unwrap_or_else(|| [self.b.ins().iconst(I64, 0); 2]);
        let mut ops = 0;
        let mut operands = [self.b.ins().iconst(I64, 0); 3];
        for (i, map) in product.maps.iter().enumerate() {
            if let Some((code, arg)) = *map {
                ops |= code << (4 * i);
                operands[i] = arg;
            }
        }
        let tags = self.b.ins().iconst(I64, ops as i64);
        let args = [
            self.run,
            dst,
            x,
            y,
            dx,
            dy,
            flags,
            rows.start,
            rows.end,
            cols.start,
            cols.end,
            pass.start,
            pass.end,
            seed,
            diagonal,
            store,
            bindings,
            kernel,
            tags,
            operands[0],
            operands[1],
            operands[2],
        ];
        let mut sig = Signature::new(self.b.func.signature.call_conv);
        sig.params.extend(args.map(|_| AbiParam::new(I64)));
        sig.returns.push(AbiParam::new(I64));
        let sig = self.b.import_signature(sig);
        let addr = self.b.ins().iconst(I64, apply as *const () as i64);
        let call = self.b.ins().call_indirect(sig, addr, &args);
        let ok = self.b.inst_results(call)[0];
        self.guard(ok);
        if band.is_some() {
            let extra = self.b.ins().iadd_imm_s(ok, -1);
            self.add_count(self.simd_elements, extra);
        }
        Some(())
    }
}

// Raw addresses are confined to one synchronous call. No slice may span
// an aliased input and output. The caller proves their rectangles disjoint.
#[derive(Clone, Copy)]
struct Matrix {
    base: usize,
    narrow: bool,
    row: usize,
    col: usize,
}
impl Matrix {
    fn at(self, i: usize, j: usize) -> *mut f64 {
        (self.base as *mut f64).wrapping_add(i * self.row + j * self.col)
    }
    fn input(self, i: usize, j: usize) -> *const u8 {
        let bytes = if self.narrow { 4 } else { 8 };
        (self.base as *const u8).wrapping_add((i * self.row + j * self.col) * bytes)
    }

    fn get(self, i: usize, j: usize) -> f64 {
        // SAFETY: spans have been checked before this job. Inputs are
        // either read-only or owned exclusively by the calling worker.
        if self.narrow {
            let x = unsafe { self.input(i, j).cast::<i32>().read() };
            if x == i32::MIN {
                f64::NAN
            } else {
                f64::from(x)
            }
        } else {
            unsafe { self.at(i, j).read() }
        }
    }
}

// Same signature as the anonymous function in output.rs.
type Store =
    unsafe extern "C" fn(usize, usize, usize, usize, usize, *mut f64, *const f64, usize) -> usize;

#[derive(Clone, Copy)]
struct Output {
    store: Store,
    slots: usize,
    bindings: usize,
    bottom: usize,
    right: usize,
    end: usize,
}

#[derive(Clone, Copy)]
struct Panel {
    tiles: u64,
    maps: [Map; 3],
    source: Matrix,
    output: Option<Output>,
    kernel: Option<fold::Kernel>,
    dst: Matrix,
    x: Matrix,
    y: Matrix,
    flags: usize,
    seed: Option<f64>,
}

// Scratch belongs to a worker for one kernel invocation. Refill it from
// the current operands on each use, even if their addresses did not change.
#[derive(Default)]
pub(in crate::jit) struct Workspace {
    left: Vec<[f64; ROWS]>,
    right: Vec<[f64; COLS]>,
    groups: Vec<([usize; COLS], Strip)>,
    mixed: Vec<usize>,
    singles: Vec<[f64; 1]>,
}

const ROWS: usize = if cfg!(target_arch = "aarch64") { 12 } else { 8 };
const COLS: usize = 4;
pub(super) const BAND_COLUMNS: usize = 2 * COLS;

#[derive(Default)]
struct SharedRows {
    values: Vec<[f64; ROWS]>,
    strips: Vec<Strip>,
}

// A diagonal, triangular or banded input can have long zero runs at
// either end of a strip. Discover them during packing, on every call.
struct Strip {
    active: Range<usize>,
    // Only a zero run in the opposite operand needs this check. All
    // column groups reading the same packed strip can use its result.
    finite: OnceLock<bool>,
}

impl Strip {
    fn inspect<const N: usize>(v: &[[f64; N]]) -> Self {
        let any = |row: &[f64; N]| row.iter().any(|&x| x != 0.);
        let active = if v.len() < 8 {
            0..v.len()
        } else if let Some(first) = v.iter().position(any) {
            let last = v.iter().rposition(any).unwrap_or(first);
            first..last + 1
        } else {
            0..0
        };
        Self {
            active,
            finite: OnceLock::new(),
        }
    }

    fn finite<const N: usize>(&self, data: &[[f64; N]]) -> bool {
        *self
            .finite
            .get_or_init(|| data.as_flattened().iter().all(|x| x.is_finite()))
    }

    fn overlap(&self, rhs: &Self, a: &[[f64; ROWS]], b: &[[f64; COLS]]) -> Range<usize> {
        let first = self.active.start.max(rhs.active.start);
        let last = self.active.end.min(rhs.active.end);
        // 0 * Inf and 0 * NA must reach the normal arithmetic guards.
        // Check an opposite strip at most once, and only for a real skip.
        if (self.active.len() != a.len() && !rhs.finite(b))
            || (rhs.active.len() != b.len() && !self.finite(a))
        {
            return 0..a.len();
        }
        first.min(last)..last
    }
}

impl Panel {
    // Compile the same register loop at the native vector width. The
    // scalar remainder and guarded columns keep the same zero checks.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2<const N: usize, const FMA: bool>(
        &self,
        sums: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> [[f64; ROWS]; N] {
        self.accumulate::<N, FMA>(sums, a, b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx512<const N: usize, const FMA: bool>(
        &self,
        sums: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> [[f64; ROWS]; N] {
        self.accumulate::<N, FMA>(sums, a, b)
    }

    #[inline(always)]
    fn kernel<const N: usize, const FMA: bool>(
        &self,
        sums: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> [[f64; ROWS]; N] {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: each check includes OS support for the register state.
        unsafe {
            if std::is_x86_feature_detected!("avx512f") {
                return self.avx512::<N, FMA>(sums, a, b);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return self.avx2::<N, FMA>(sums, a, b);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if N == COLS {
            // Keep each pair aligned to the same two rows for all columns.
            // The scalar loop can otherwise be split at odd row boundaries.
            use std::arch::aarch64::{
                float64x2_t, vaddq_f64, vfmaq_laneq_f64, vld1q_f64, vmulq_laneq_f64,
            };
            type Column = [float64x2_t; ROWS / 2];
            // SAFETY: both representations contain ROWS adjacent f64 lanes.
            let pairs = |v| unsafe { std::mem::transmute::<[f64; ROWS], Column>(v) };
            let mut acc = sums.map(pairs);
            let step = |x, y: &[f64; N]| {
                let u = pairs(x);
                // Load adjacent coefficients together. Select the lane in
                // the arithmetic instruction instead of extracting a double.
                for (cols, rhs) in acc
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(y.as_chunks::<2>().0)
                {
                    // SAFETY: each complete pair holds two f64 values.
                    unsafe {
                        let v = vld1q_f64(rhs.as_ptr());
                        for (r, &term) in u.iter().enumerate() {
                            let lo = cols[0][r];
                            let hi = cols[1][r];
                            cols[0][r] = if FMA {
                                vfmaq_laneq_f64::<0>(lo, term, v)
                            } else {
                                vaddq_f64(lo, vmulq_laneq_f64::<0>(term, v))
                            };
                            cols[1][r] = if FMA {
                                vfmaq_laneq_f64::<1>(hi, term, v)
                            } else {
                                vaddq_f64(hi, vmulq_laneq_f64::<1>(term, v))
                            };
                        }
                    }
                }
            };
            passes(a, b, step);
            // SAFETY: reverse the layout conversion above.
            return acc.map(|v| unsafe { std::mem::transmute::<Column, [f64; ROWS]>(v) });
        }
        self.accumulate::<N, FMA>(sums, a, b)
    }

    fn pack_rows(
        &self,
        a: &mut [[f64; ROWS]],
        i: usize,
        take: usize,
        index: impl Fn(usize) -> usize,
    ) {
        let symmetric = self.flags & SYMMETRIC != 0;
        let contiguous = self.x.row == 1
            && !self.x.narrow
            && !symmetric
            && take == ROWS
            && !self.maps[0].active();
        for (p, row) in a.iter_mut().enumerate() {
            let pivot = index(p);
            if contiguous {
                // SAFETY: the complete strip is inside the checked input.
                *row = unsafe { self.x.at(i, pivot).cast::<[f64; ROWS]>().read() };
                continue;
            }
            row[take..].fill(0.);
            for (r, v) in row.iter_mut().take(take).enumerate() {
                let (value, narrow) = if symmetric && p % 2 == 1 {
                    (self.y.get(pivot, i + r), self.y.narrow)
                } else {
                    (self.x.get(i + r, pivot), self.x.narrow)
                };
                *v = self.maps[0].apply(value, narrow);
            }
        }
    }

    // Pack the left input before splitting the columns. Each depth panel
    // contains consecutive row strips, including a padded final strip.
    // Workers receive an immutable view only for this synchronous batch.
    fn share_rows(
        &self,
        storage: &mut Arc<SharedRows>,
        rows: Range<usize>,
        passes: Range<usize>,
        depth: usize,
    ) -> Option<Arc<SharedRows>> {
        let strips = rows.len().div_ceil(ROWS);
        let size = strips * passes.len();
        if size > HOST.packed_cells / ROWS {
            return None;
        }
        let SharedRows {
            values: data,
            strips: metadata,
        } = Arc::get_mut(storage)?;
        metadata.clear();
        metadata
            .try_reserve_exact(strips * passes.len().div_ceil(depth))
            .ok()?;
        if size > data.len() {
            data.try_reserve_exact(size - data.len()).ok()?;
            data.resize(size, [0.; ROWS]);
        }
        for offset in (0..passes.len()).step_by(depth) {
            let k = depth.min(passes.len() - offset);
            let index = |p| {
                if self.flags & REVERSE != 0 {
                    passes.end - 1 - offset - p
                } else {
                    passes.start + offset + p
                }
            };
            let block = &mut data[offset * strips..(offset + k) * strips];
            for (i, strip) in rows.clone().step_by(ROWS).zip(block.chunks_exact_mut(k)) {
                self.pack_rows(strip, i, ROWS.min(rows.end - i), index);
                metadata.push(Strip::inspect(strip));
            }
        }
        Some(Arc::clone(storage))
    }

    #[inline(always)]
    fn chunk(
        &mut self,
        buffers: &mut Workspace,
        shared: Option<(&[[f64; ROWS]], &[Strip])>,
        rows: Range<usize>,
        cols: Range<usize>,
        passes: Range<usize>,
    ) -> bool {
        let rows = if self.flags & UPPER != 0 {
            rows.start..rows.end.min(cols.end)
        } else if self.flags & LOWER != 0 {
            rows.start.max(cols.start)..rows.end
        } else {
            rows
        };
        if rows.is_empty() {
            return true;
        }
        let symmetric = self.flags & SYMMETRIC != 0;
        let k = passes.len() << usize::from(symmetric);
        let index = |p: usize| {
            let p = p >> usize::from(symmetric);
            if self.flags & REVERSE != 0 {
                passes.end - 1 - p
            } else {
                passes.start + p
            }
        };
        // Keep dense columns together even when skipped pivots separate
        // them. A mixed column visits only its nonzero passes in R order.
        let Workspace {
            left: a,
            right: packed,
            groups: full,
            mixed,
            singles,
        } = buffers;
        full.clear();
        packed.clear();
        mixed.clear();
        singles.clear();
        full.reserve(cols.len() / COLS);
        packed.reserve(cols.len() / COLS * k);
        let signed = |p, j| {
            let (value, narrow) = if symmetric && p % 2 == 1 {
                (self.x.get(j, index(p)), self.x.narrow)
            } else {
                (self.y.get(index(p), j), self.y.narrow)
            };
            let value = self.maps[1].apply(value, narrow);
            if self.flags & SUB != 0 { -value } else { value }
        };
        let mut group = [0; COLS];
        let mut width = 0;
        for j in cols {
            if self.flags & SKIP_ZERO != 0 {
                let active = passes.clone().filter(|&p| self.y.get(p, j) != 0.).count();
                if active == 0 {
                    continue;
                }
                if active != k {
                    mixed.push(j);
                    continue;
                }
            }
            group[width] = j;
            width += 1;
            if width == COLS {
                if self.flags & (SYMMETRIC | REVERSE | SUB) == 0
                    && !self.y.narrow
                    && !self.maps[1].active()
                {
                    // Resolve the column bases once outside the pass loop.
                    let columns = group.map(|j| self.y.at(passes.start, j));
                    // SAFETY: the checked span covers k entries in each column.
                    packed.extend(
                        (0..k)
                            .map(|p| columns.map(|ptr| unsafe { ptr.add(p * self.y.row).read() })),
                    );
                } else {
                    packed.extend((0..k).map(|p| group.map(|j| signed(p, j))));
                }
                full.push((group, Strip::inspect(&packed[packed.len() - k..])));
                width = 0;
            }
        }
        mixed.extend_from_slice(&group[..width]);
        if full.is_empty() && mixed.is_empty() {
            return true;
        }
        if shared.is_none() {
            a.resize(k, [0.; ROWS]);
        }
        for &j in mixed.iter() {
            singles.extend((0..k).map(|p| [signed(p, j)]));
        }
        // A broadcast factor and a common seed give identical raw sums.
        // Keep them private to this panel. Each destination still gets
        // its own arithmetic, bounds and final-binding checks.
        let repeat_rows = self.seed.is_some() && self.x.row == 0;
        let repeat_cols = self.seed.is_some() && self.y.col == 0;
        let mut by_column = vec![None; if repeat_rows { full.len() } else { 0 }];
        let mut tiles = 0;
        for i in (rows.clone()).step_by(ROWS) {
            let take = (rows.end - i).min(ROWS);
            let local;
            let (a, left) = if let Some((data, metadata)) = shared {
                let strip = (i - rows.start) / ROWS;
                (&data[strip * k..(strip + 1) * k], &metadata[strip])
            } else {
                self.pack_rows(a, i, take, index);
                local = Strip::inspect(a);
                (a.as_slice(), &local)
            };
            let mut by_row = None;
            for (group, ((columns, right), b)) in
                full.iter().zip(packed.chunks_exact(k)).enumerate()
            {
                let columns = *columns;
                if self.flags & UPPER != 0 && i > columns[COLS - 1]
                    || self.flags & LOWER != 0 && i + take <= columns[0]
                {
                    continue;
                }
                tiles += 1;
                let whole = take == ROWS
                    && (self.flags & UPPER == 0 || i + ROWS <= columns[0] + 1)
                    && (self.flags & LOWER == 0 || i >= columns[COLS - 1]);
                let active = left.overlap(right, a, b);
                let ok = if whole {
                    let cache = if repeat_cols {
                        Some(&mut by_row)
                    } else {
                        by_column.get_mut(group)
                    };
                    self.tile::<COLS, true>(i, ROWS, columns, (a, b), active, cache)
                } else {
                    self.tile::<COLS, false>(i, take, columns, (a, b), active, None)
                };
                if !ok {
                    return false;
                }
            }
            for (j, b) in mixed.iter().zip(singles.chunks_exact(k)) {
                if self.flags & UPPER != 0 && i > *j || self.flags & LOWER != 0 && i + take <= *j {
                    continue;
                }
                tiles += 1;
                if !self.tile::<1, false>(i, take, [*j], (a, b), 0..k, None) {
                    return false;
                }
            }
        }
        self.tiles += tiles;
        true
    }

    #[inline(always)]
    fn tile<const N: usize, const WHOLE: bool>(
        &self,
        i: usize,
        take: usize,
        cols: [usize; N],
        (a, b): (&[[f64; ROWS]], &[[f64; N]]),
        active: Range<usize>,
        cache: Option<&mut Option<[[f64; ROWS]; N]>>,
    ) -> bool {
        // A mirrored store belongs to the job that owns the original cell.
        // Never read or write the other half as an independent destination.
        let ranges = cols.map(|j| {
            if WHOLE {
                0..ROWS
            } else if self.flags & UPPER != 0 {
                0..take.min((j + 1).saturating_sub(i))
            } else if self.flags & LOWER != 0 {
                take.min(j.saturating_sub(i))..take
            } else {
                0..take
            }
        });
        let mut sums = [[self.seed.unwrap_or_default(); ROWS]; N];
        if self.seed.is_none() {
            for ((sum, j), r) in sums.iter_mut().zip(cols).zip(&ranges) {
                if !r.is_empty() {
                    // SAFETY: only the checked portion owned by this job.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.source.at(i + r.start, j),
                            sum[r.clone()].as_mut_ptr(),
                            r.len(),
                        );
                    }
                    if self.maps[2].active() {
                        for value in &mut sum[r.clone()] {
                            *value = self.maps[2].apply(*value, false);
                        }
                    }
                }
            }
        }
        let compute = || self.reduce(sums, a, b, active);
        let mut sums = match cache {
            Some(entry) => *entry.get_or_insert_with(compute),
            None => compute(),
        };
        for ((sum, j), r) in sums.iter_mut().zip(cols).zip(ranges) {
            if r.is_empty() {
                continue;
            }
            let sum = &mut sum[r.clone()];
            if sum.iter().fold(false, |bad, x| bad | x.is_nan()) {
                return false;
            }
            if let Some(out) = self.output {
                let mut pos = 0;
                while pos < sum.len() {
                    let (row, col) = (i + r.start + pos + 1, j + 1);
                    let final_column = col == out.right && i + r.end == out.bottom;
                    let count = if final_column {
                        usize::from(row == out.bottom)
                    } else if sum.len() - pos == ROWS {
                        ROWS
                    } else {
                        0
                    };
                    // SAFETY: both pointers span the requested cells. Only
                    // the worker owning the final cell publishes bindings.
                    let done = unsafe {
                        (out.store)(
                            out.slots,
                            out.bindings,
                            row,
                            col,
                            out.end,
                            sum[pos..].as_mut_ptr(),
                            self.dst.at(row - 1, j),
                            count,
                        )
                    };
                    if done == 0 {
                        return false;
                    }
                    pos += done;
                }
            }
            // SAFETY: same exclusive rectangle as the initial load.
            unsafe {
                std::ptr::copy_nonoverlapping(sum.as_ptr(), self.dst.at(i + r.start, j), r.len());
                if self.flags & MIRROR != 0 {
                    for (row, &value) in r.zip(sum.iter()) {
                        self.dst.at(j, i + row).write(value);
                    }
                }
            }
        }
        true
    }

    #[inline(always)]
    fn reduce<const N: usize>(
        &self,
        seeds: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
        mut active: Range<usize>,
    ) -> [[f64; ROWS]; N] {
        if let Some(kernel) = self.kernel {
            // Only additive products can skip zero strips. Other operations
            // consume every pass, including zero denominators and factors.
            let mut sums = seeds;
            debug_assert!(N == 1 || N == COLS);
            debug_assert!(!a.is_empty() && a.len() == b.len());
            // SAFETY: the synchronous worker owns N columns of ROWS cells.
            // Each nonempty pass has ROWS inputs and N coefficients.
            unsafe {
                kernel(
                    sums.as_mut_ptr().cast(),
                    a.as_ptr().cast(),
                    b.as_ptr().cast(),
                    a.len(),
                    N,
                    0,
                )
            };
            return sums;
        }
        loop {
            let x = &a[active.clone()];
            let y = &b[active.clone()];
            let result = if self.flags & FUSE != 0 {
                self.kernel::<N, true>(seeds, x, y)
            } else {
                self.kernel::<N, false>(seeds, x, y)
            };
            // Skipping a zero addend can preserve a negative zero that
            // the original sequence turned positive. Replay those tiles.
            if active.len() == a.len()
                || !result
                    .as_flattened()
                    .iter()
                    .any(|v| v.to_bits() == (-0f64).to_bits())
            {
                return result;
            }
            active = 0..a.len();
        }
    }

    #[inline(always)]
    fn accumulate<const N: usize, const FMA: bool>(
        &self,
        mut sums: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> [[f64; ROWS]; N] {
        passes(a, b, |x, y| {
            for (sum, &v) in sums.iter_mut().zip(y) {
                if N == 1 && self.flags & SKIP_ZERO != 0 && v == 0. {
                    continue;
                }

                for (cell, u) in sum.iter_mut().zip(x) {
                    *cell = if FMA {
                        u.mul_add(v, *cell)
                    } else {
                        *cell + u * v
                    };
                }
            }
        });
        sums
    }
}

// Interleave the loads of consecutive passes while keeping every
// accumulator in source order. A rank-one update uses the same tail.
#[inline(always)]
fn passes<const N: usize>(
    a: &[[f64; ROWS]],
    b: &[[f64; N]],
    mut step: impl FnMut([f64; ROWS], &[f64; N]),
) {
    let (left, tail_x) = a.as_chunks::<2>();
    let (right, tail_y) = b.as_chunks::<2>();
    for (x, y) in left.iter().zip(right) {
        step(x[0], &y[0]);
        step(x[1], &y[1]);
    }
    if let (Some(&x), Some(y)) = (tail_x.first(), tail_y.first()) {
        step(x, y);
    }
}

// SAFETY: only called by packed_update, after all extents are proved.
// The pass loop is bounded separately so a tall or deep product still
// observes R interrupts. No R objects cross the worker boundary.
unsafe extern "C" fn apply(
    run: &mut Run,
    dst: usize,
    x: usize,
    y: usize,
    dx: isize,
    dy: isize,
    flags: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    start: usize,
    end: usize,
    seed: u64,
    diagonal: usize,
    store: Option<Store>,
    bindings: usize,
    kernel: Option<fold::Kernel>,
    tags: usize,
    left_arg: u64,
    right_arg: u64,
    init_arg: u64,
) -> usize {
    let matrix = |id, transpose| {
        let slot = unsafe { &*run.slots.add(id) };
        let mut strides = [1, slot.rows as usize];
        if transpose {
            strides.reverse();
        }
        Matrix {
            base: slot.data as usize,
            narrow: slot.kind != crate::DOUBLE,
            row: strides[0],
            col: strides[1],
        }
    };
    let factor = |id, offset: isize, transpose, vector, unit, left: bool| {
        if flags & unit != 0 {
            static ONE: f64 = 1.;
            return Matrix {
                base: (&raw const ONE) as usize,
                narrow: false,
                row: 0,
                col: 0,
            };
        }
        let mut input = matrix(id, flags & transpose != 0);
        // The logical origin can lie outside the allocation. Only the
        // independently checked physical spans are ever dereferenced.
        let bytes = if input.narrow { 4 } else { 8 };
        input.base = input.base.wrapping_add_signed(offset.wrapping_mul(bytes));
        if flags & vector != 0 {
            input.row = usize::from(!left);
            input.col = usize::from(left);
        }
        input
    };
    let target = matrix(dst, false);
    // A borrowed initial value belongs to the first depth panel only.
    // Later panels continue from their own partial sums.
    let initial = if flags & MATRIX_SEED != 0 {
        matrix(seed as usize, false)
    } else {
        target
    };
    let output = store.map(|store| Output {
        store,
        slots: run.slots as usize,
        bindings,
        bottom,
        right,
        end,
    });
    let panel = Panel {
        // SAFETY: the JIT caller owns any captured transformation lists
        // on its stack until this synchronous invocation returns.
        maps: unsafe {
            [
                Map::new(tags, left_arg),
                Map::new(tags >> 4, right_arg),
                Map::new(tags >> 8, init_arg),
            ]
        },
        kernel,
        source: target,
        output: None,
        seed: None,
        tiles: 0,
        flags,
        dst: target,
        x: factor(x, dx, TRANSPOSE_X, VECTOR_X, ONE_X, true),
        y: factor(y, dy, TRANSPOSE_Y, VECTOR_Y, ONE_Y, false),
    };
    // Keep a whole group of pivot columns on one worker. The checked
    // tail has already published the final R bindings and pivot values.
    let prepare = flags & BAND != 0;
    let band_end = if flags & ALL_COLUMNS != 0 {
        right
    } else if prepare {
        left + (right - left - 1) / BAND_COLUMNS * BAND_COLUMNS
    } else {
        left
    };
    let diagonal = (flags & (DIVIDE | MULTIPLY) != 0).then(|| matrix(diagonal, false));
    // Equal axes and one common input prove symmetry only for a fresh
    // scalar seed, before any asymmetric per-cell calculation.
    let gram =
        flags & (UPPER | LOWER | ASYMMETRIC | SYMMETRIC | VECTOR_X | VECTOR_Y | ONE_X | ONE_Y) == 0
            && tags == 0
            && flags & RESET != 0
            && output.is_none()
            && x == y
            && dx == dy
            && top == left
            && bottom == right
            && (flags & TRANSPOSE_X != 0) != (flags & TRANSPOSE_Y != 0);
    let flags = if gram { flags | UPPER | MIRROR } else { flags };
    let triangular = flags & (UPPER | LOWER) != 0;
    // Triangles have varying row spans, guarded pivots can skip a read,
    // and broadcasts already reuse sums across their constant axis.
    let dense = flags & (UPPER | LOWER | SYMMETRIC | BAND | SKIP_ZERO) == 0
        && panel.x.row != 0
        && panel.y.col != 0;
    let terms = if flags & SYMMETRIC != 0 { 2 } else { 1 };
    let depth = if dense {
        HOST.dense_depth
    } else {
        HOST.depth as usize / terms
    };
    let footprint = terms * depth.min(end - start);
    let cap = if dense { 1024 } else { 256 };
    let width = (HOST.packed_cells / footprint / run.threads).clamp(64, cap) & !(COLS - 1);
    let columns = 1024.max(width * run.threads);
    // A deep product spans several cache panels. Keep partial sums in
    // a bounded block so the old destination remains available at the
    // final store. A single panel uses the register sums directly.
    let split = output.is_some() && end - start > depth;
    let mut block = Vec::<f64>::new();
    let mut slab = Arc::new(SharedRows::default());
    for first in (left..right).step_by(columns) {
        let last = (first + columns).min(right);
        // Bound the interval between polls. Workers finish each batch
        // before R proceeds to the next set of dependent pivots.
        let budget = 64 * 1024 * 1024 * run.threads / (last - first) / terms;
        // A narrow block can cover more rows without growing the cache
        // budget. Keep its coefficients packed across those rows.
        let mut limit = if split { 256 } else { 2048 };
        if dense {
            limit = limit.max(HOST.packed_cells / (last - first));
        }
        let height = (budget / depth.min(end - start)).clamp(64, limit);
        // A band alone still needs one job for its dependent rows.
        for i in (top..bottom.max(top + 1)).step_by(height) {
            let stop = (i + height).min(bottom);
            let partial = if split {
                let pitch = stop - i;
                let cells = pitch * (last - first);
                if cells > block.len() {
                    if block.try_reserve_exact(cells - block.len()).is_err() {
                        return 0;
                    }
                    block.resize(cells, 0.);
                }
                // The same global row and column indices address the block.
                // Only [i,stop) x [first,last) can be reached by these jobs.
                Matrix {
                    base: block.as_mut_ptr().wrapping_sub(i + first * pitch) as usize,
                    narrow: false,
                    row: 1,
                    col: pitch,
                }
            } else {
                target
            };
            let batch = (budget / (stop - i).max(1) / depth).max(1) * depth;
            for base in (start..end).step_by(batch) {
                let finish = (base + batch).min(end);
                let band_rows = if prepare && i == top && base == start {
                    (end - start) / 2
                } else {
                    0
                };
                let cells = (stop - i + band_rows) * (last - first);
                let cost = crate::jit::parallel::panel_cost(
                    cells,
                    (finish - base) * terms,
                    prepare || flags & SKIP_ZERO != 0,
                    output.is_some(),
                );
                let centre = if triangular {
                    first + (last - first).div_ceil(2)
                } else {
                    last
                };
                // Partition the longer axis in whole register tiles. For a
                // tall product this keeps each left strip on just one worker.
                let by_rows = dense && stop - i > last - first && last - first <= width;
                let (size, grain) = if by_rows {
                    (stop - i, ROWS)
                } else if prepare {
                    (centre - first, BAND_COLUMNS)
                } else if dense {
                    (centre - first, COLS)
                } else {
                    (centre - first, 1)
                };
                let work = 0..size.div_ceil(grain);
                let window = move |p, limit| {
                    if flags & REVERSE != 0 {
                        (end - (limit - start))..(end - (p - start))
                    } else {
                        p..limit
                    }
                };
                // Amortise each shared copy across several coefficient strips.
                // Short folds keep their whole coefficient panel together.
                let strips = (stop - i).div_ceil(ROWS);
                let shared = if dense && !by_rows && strips >= 16 && size >= 128 && footprint >= 128
                {
                    panel.share_rows(&mut slab, i..stop, window(base, finish), depth)
                } else {
                    None
                };
                let width = if shared.is_some() {
                    run.counts.shared_panels += (finish - base).div_ceil(depth) as u64;
                    8 * COLS
                } else {
                    width
                };
                let (tiles, workers) =
                    run.panels
                        .run(work, run.threads, cost, move |buffers, groups| {
                            let range = groups.start * grain..(groups.end * grain).min(size);
                            let (rows, cols) = if by_rows {
                                (i + range.start..i + range.end, first..last)
                            } else {
                                (i..stop, first + range.start..first + range.end)
                            };
                            // A tall rectangle can span several batches. Finish
                            // its dependent rows only once, before the first read.
                            if prepare && i == top && base == start && cols.start < band_end {
                                let edge = if flags & REVERSE != 0 { bottom } else { top };
                                panel.prepare_band(
                                    cols.start..cols.end.min(band_end),
                                    start..end,
                                    edge,
                                    diagonal,
                                )?;
                            }
                            // A short column and its long counterpart have roughly
                            // the same combined cost everywhere in a triangle.
                            let opposite =
                                (first + last - cols.end).max(centre)..(first + last - cols.start);
                            let mut panel = panel;
                            for p in (base..finish).step_by(depth) {
                                let limit = (p + depth).min(finish);
                                let passes = window(p, limit);
                                panel.seed = (p == start && flags & RESET != 0)
                                    .then_some(f64::from_bits(seed));
                                if p != start {
                                    panel.maps[2] = Map::default();
                                }
                                panel.source = if p == start { initial } else { partial };
                                panel.dst = if limit == end { target } else { partial };
                                panel.output = if limit == end { output } else { None };
                                panel.flags = if limit == end { flags } else { flags & !MIRROR };
                                let shared = shared.as_ref().map(|buf| {
                                    let first = (p - base) / depth * strips;
                                    (
                                        &buf.values[(p - base) * strips..(limit - base) * strips],
                                        &buf.strips[first..first + strips],
                                    )
                                });
                                for span in [cols.clone(), opposite.clone()] {
                                    for j in (span.clone()).step_by(width) {
                                        let range = j..(j + width).min(span.end);
                                        if !panel.chunk(
                                            buffers,
                                            shared,
                                            rows.clone(),
                                            range,
                                            passes.clone(),
                                        ) {
                                            return None;
                                        }
                                    }
                                }
                            }
                            Some(panel.tiles)
                        });
                run.counts.workers += workers as u64;
                run.counts.packed_panels += (finish - base).div_ceil(depth) as u64;
                let Some(tiles) = tiles else {
                    return 0;
                };
                run.counts.packed_tiles += tiles;
                if !run.poll() {
                    return 0;
                }
            }
        }
    }
    // Zero signals failure. Return one plus the paired row count
    // previously recorded by the generated loop for the deferred columns.
    if prepare {
        let extra = (start..end)
            .map(|p| {
                if flags & REVERSE != 0 {
                    p - top
                } else {
                    bottom - p - 1
                }
            })
            .map(|n| n & !1)
            .sum::<usize>();
        return 1 + (band_end - left) * extra;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_ranges_preserve_non_finite_products() {
        let mut a = [[-0.; ROWS]; 32];
        let mut b = [[0.; COLS]; 32];
        a[5][0] = 3.;
        a[13][ROWS - 1] = 2.;
        b[9][0] = 1.;
        b[21][COLS - 1] = -1.;
        let overlap = |x: &[[f64; ROWS]], y: &[[f64; COLS]]| {
            Strip::inspect(x).overlap(&Strip::inspect(y), x, y)
        };
        assert_eq!(overlap(&a, &b), 9..14);
        a[13][ROWS - 1] = 0.;
        assert!(overlap(&a, &b).is_empty());
        a[1][0] = f64::INFINITY;
        assert_eq!(overlap(&a, &b), 0..32);
        a[1][0] = 0.;
        b[15][0] = f64::NAN;
        assert_eq!(overlap(&a, &b), 0..32);
    }
}
