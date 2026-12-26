//! A checked rank-k update, including the rectangular part of a triangular
//! sweep. Pack strided inputs once, then reuse them across output columns.
//! The generated loop retains the bounds, dependence and exit-state proofs.
mod band;
mod output;
mod prefix;
mod products;

use band::Band;

use super::{Emitter, Expr, HOST, I, I64, InstBuilder, Passes, Slot, Source, Stmt, Update, Value};
use crate::jit::{AbiParam, Run};
use cranelift_codegen::ir::Signature;
use std::{mem::offset_of, ops::Range};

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

#[derive(Clone, Copy)]
pub(super) struct Product {
    dst: usize,
    x: usize,
    y: usize,
    flags: usize,
    seed: Option<f64>,
    output: Option<[Value; 2]>,
}

impl Product {
    pub(super) fn factors(self) -> [(usize, bool); 2] {
        [
            (self.x, self.flags & TRANSPOSE_X != 0),
            (self.y, self.flags & TRANSPOSE_Y == 0),
        ]
    }

    pub(super) fn subtract(self) -> bool {
        self.flags & SUB != 0
    }
}

impl Update<'_> {
    pub(super) fn packed_product(&self) -> Option<Product> {
        let Stmt::Set(dst, at, rhs) = self.store else {
            return None;
        };
        let product = crate::ir::Product::read(rhs, *dst, at)?;
        if !product
            .factors
            .iter()
            .all(|e| matches!(e, Expr::Element(..) | Expr::Scalar(_)))
        {
            return None;
        }
        let mut flags = if product.subtract { SUB } else { 0 };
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
        Some(Product {
            dst: self.dst,
            x: x?,
            y: y?,
            flags,
            seed: None,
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
    ) -> Value {
        let n = self.b.ins().isub(rows.end, rows.start);
        let m = self.b.ins().isub(cols.end, cols.start);
        let k = self.b.ins().isub(pass.end, pass.start);
        let cells = self.b.ins().imul(n, m);
        // Testing inactive columns and packing them again costs more than
        // the existing register loop on small ordered triangular sweeps.
        let guarded = sparse && !self.arithmetic.fuse();
        use crate::ir::cost::{
            MIN_PRODUCT_AXIS, MIN_PRODUCT_CELLS, MIN_PRODUCT_DEPTH, MIN_PRODUCT_WORK,
        };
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
            (k, MIN_PRODUCT_DEPTH),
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
    ) {
        let mut flags = product.flags;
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
        if product.seed.is_some() {
            flags |= RESET;
        }
        let seed = self
            .b
            .ins()
            .iconst(I64, product.seed.unwrap_or_default().to_bits() as i64);
        let [dst, x, y, flags] =
            [product.dst, product.x, product.y, flags].map(|v| self.b.ins().iconst(I64, v as i64));
        let [store, bindings] = product
            .output
            .unwrap_or_else(|| [self.b.ins().iconst(I64, 0); 2]);
        let args = [
            self.run, dst, x, y, flags, rows.start, rows.end, cols.start, cols.end, pass.start,
            pass.end, seed, diagonal, store, bindings,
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
    }
}

// Raw addresses are confined to one synchronous call. No slice may span
// an aliased input and output. The caller proves their rectangles disjoint.
#[derive(Clone, Copy)]
struct Matrix {
    base: usize,
    row: usize,
    col: usize,
}
impl Matrix {
    fn at(self, i: usize, j: usize) -> *mut f64 {
        (self.base as *mut f64).wrapping_add(i * self.row + j * self.col)
    }
    fn get(self, i: usize, j: usize) -> f64 {
        // SAFETY: spans have been checked before this job. Inputs are
        // either read-only or owned exclusively by the calling worker.
        unsafe { self.at(i, j).read() }
    }
}

// Same signature as the anonymous function in output.rs.
type Store = unsafe extern "C" fn(usize, usize, usize, usize, usize, f64, usize) -> f64;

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
    source: Matrix,
    output: Option<Output>,
    dst: Matrix,
    x: Matrix,
    y: Matrix,
    flags: usize,
    seed: Option<f64>,
}

const ROWS: usize = 8;
const COLS: usize = 4;
pub(super) const BAND_COLUMNS: usize = 2 * COLS;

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
            use std::arch::aarch64::{float64x2_t, vaddq_f64, vfmaq_n_f64, vmulq_n_f64};
            type Column = [float64x2_t; ROWS / 2];
            // SAFETY: both representations contain eight adjacent f64 lanes.
            let pairs = |v| unsafe { std::mem::transmute::<[f64; ROWS], Column>(v) };
            let mut acc = sums.map(pairs);
            for (&x, y) in a.iter().zip(b) {
                let u = pairs(x);
                for (col, &v) in acc.iter_mut().zip(y) {
                    for (sum, &term) in col.iter_mut().zip(&u) {
                        // SAFETY: this block is compiled only with NEON enabled.
                        *sum = unsafe {
                            if FMA {
                                vfmaq_n_f64(*sum, term, v)
                            } else {
                                vaddq_f64(*sum, vmulq_n_f64(term, v))
                            }
                        };
                    }
                }
            }
            // SAFETY: reverse the layout conversion above.
            return acc.map(|v| unsafe { std::mem::transmute::<Column, [f64; ROWS]>(v) });
        }
        self.accumulate::<N, FMA>(sums, a, b)
    }

    #[inline(always)]
    fn chunk(&mut self, rows: Range<usize>, cols: Range<usize>, passes: Range<usize>) -> bool {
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
        let mut full = Vec::with_capacity(cols.len() / COLS);
        let mut packed = Vec::with_capacity(cols.len() / COLS * k);
        let signed = |p, j| {
            let value = if symmetric && p % 2 == 1 {
                self.x.get(j, index(p))
            } else {
                self.y.get(index(p), j)
            };
            if self.flags & SUB != 0 { -value } else { value }
        };
        let mut mixed = Vec::new();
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
                packed.extend((0..k).map(|p| group.map(|j| signed(p, j))));
                full.push(group);
                width = 0;
            }
        }
        mixed.extend_from_slice(&group[..width]);
        if full.is_empty() && mixed.is_empty() {
            return true;
        }
        let mut a = vec![[0.; ROWS]; k];
        let singles: Vec<_> = mixed
            .iter()
            .map(|&j| {
                let b: Vec<_> = (0..k).map(|p| [signed(p, j)]).collect();
                (j, b)
            })
            .collect();
        let mut tiles = 0;
        for i in (rows.clone()).step_by(ROWS) {
            let take = (rows.end - i).min(ROWS);
            for (p, row) in a.iter_mut().enumerate() {
                let pivot = index(p);
                for (r, v) in row.iter_mut().take(take).enumerate() {
                    *v = if symmetric && p % 2 == 1 {
                        self.y.get(pivot, i + r)
                    } else {
                        self.x.get(i + r, pivot)
                    };
                }
            }
            for (&columns, b) in full.iter().zip(packed.chunks_exact(k)) {
                if self.flags & UPPER != 0 && i > columns[COLS - 1]
                    || self.flags & LOWER != 0 && i + take <= columns[0]
                {
                    continue;
                }
                tiles += 1;
                let whole = take == ROWS
                    && (self.flags & UPPER == 0 || i + ROWS <= columns[0] + 1)
                    && (self.flags & LOWER == 0 || i >= columns[COLS - 1]);
                let ok = if whole {
                    self.tile::<COLS, true>(i, ROWS, columns, &a, b)
                } else {
                    self.tile::<COLS, false>(i, take, columns, &a, b)
                };
                if !ok {
                    return false;
                }
            }
            for (j, b) in &singles {
                if self.flags & UPPER != 0 && i > *j || self.flags & LOWER != 0 && i + take <= *j {
                    continue;
                }
                tiles += 1;
                if !self.tile::<1, false>(i, take, [*j], &a, b) {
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
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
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
                }
            }
        }
        let mut sums = if self.flags & FUSE != 0 {
            self.kernel::<N, true>(sums, a, b)
        } else {
            self.kernel::<N, false>(sums, a, b)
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
                for (row, value) in r.clone().zip(sum.iter_mut()) {
                    let (row, col) = (i + row + 1, j + 1);
                    let last = row == out.bottom && col == out.right;
                    // SAFETY: the compiled body reads stable inputs and this
                    // cell. Only the final cell can publish scalar results.
                    *value = unsafe {
                        (out.store)(
                            out.slots,
                            out.bindings,
                            row,
                            col,
                            out.end,
                            *value,
                            usize::from(last),
                        )
                    };
                    if value.is_nan() {
                        return false;
                    }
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
    fn accumulate<const N: usize, const FMA: bool>(
        &self,
        mut sums: [[f64; ROWS]; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> [[f64; ROWS]; N] {
        for (x, y) in a.iter().zip(b) {
            for (sum, &v) in sums.iter_mut().zip(y) {
                if N == 1 && self.flags & SKIP_ZERO != 0 && v == 0. {
                    continue;
                }

                for (cell, &u) in sum.iter_mut().zip(x) {
                    *cell = if FMA {
                        u.mul_add(v, *cell)
                    } else {
                        *cell + u * v
                    };
                }
            }
        }
        sums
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
) -> usize {
    let matrix = |id, transpose| {
        let slot = unsafe { &*run.slots.add(id) };
        let mut strides = [1, slot.rows as usize];
        if transpose {
            strides.reverse();
        }
        Matrix {
            base: slot.data as usize,
            row: strides[0],
            col: strides[1],
        }
    };
    let target = matrix(dst, false);
    let output = store.map(|store| Output {
        store,
        slots: run.slots as usize,
        bindings,
        bottom,
        right,
        end,
    });
    let panel = Panel {
        source: target,
        output: None,
        seed: None,
        tiles: 0,
        flags,
        dst: target,
        x: matrix(x, flags & TRANSPOSE_X != 0),
        y: matrix(y, flags & TRANSPOSE_Y != 0),
    };
    // Keep a whole group of pivot columns on one worker. The checked
    // tail has already published the final R bindings and pivot values.
    let prepare = flags & BAND != 0;
    let grain = if prepare { BAND_COLUMNS } else { 1 };
    let band_end = if flags & ALL_COLUMNS != 0 {
        right
    } else if prepare {
        left + (right - left - 1) / BAND_COLUMNS * BAND_COLUMNS
    } else {
        left
    };
    let diagonal = (flags & (DIVIDE | MULTIPLY) != 0).then(|| matrix(diagonal, false));
    let width = HOST.columns.clamp(64, 256) as usize;
    let terms = if flags & SYMMETRIC != 0 { 2 } else { 1 };
    let depth = HOST.depth as usize / terms;
    let columns = 1024.max(width * run.threads);
    let triangular = flags & (UPPER | LOWER) != 0;
    // A deep product spans several cache panels. Keep partial sums in
    // a bounded block so the old destination remains available at the
    // final store. A single panel uses the register sums directly.
    let split = output.is_some() && end - start > depth;
    let mut block = Vec::<f64>::new();
    for first in (left..right).step_by(columns) {
        let last = (first + columns).min(right);
        // Bound the interval between polls. Workers finish each batch
        // before R proceeds to the next set of dependent pivots.
        let budget = 64 * 1024 * 1024 * run.threads / (last - first) / terms;
        let height = (budget / depth.min(end - start)).clamp(64, if split { 256 } else { 2048 });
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
                let cost = (stop - i + band_rows) * (last - first) * (finish - base) * terms;
                let centre = if triangular {
                    first + (last - first).div_ceil(2)
                } else {
                    last
                };
                let work = 0..(centre - first).div_ceil(grain);
                let (tiles, workers) = run.panels.run(work, run.threads, cost, move |groups| {
                    let cols =
                        first + groups.start * grain..(first + groups.end * grain).min(centre);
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
                        let passes = if flags & REVERSE != 0 {
                            (end - (limit - start))..(end - (p - start))
                        } else {
                            p..limit
                        };
                        panel.seed =
                            (p == start && flags & RESET != 0).then_some(f64::from_bits(seed));
                        panel.source = if p == start { target } else { partial };
                        panel.dst = if limit == end { target } else { partial };
                        panel.output = if limit == end { output } else { None };
                        panel.flags = if limit == end { flags } else { flags & !MIRROR };
                        for span in [cols.clone(), opposite.clone()] {
                            for j in (span.clone()).step_by(width) {
                                let range = j..(j + width).min(span.end);
                                if !panel.chunk(i..stop, range, passes.clone()) {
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
