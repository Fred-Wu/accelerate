//! A checked rank-k update, including the rectangular part of a triangular
//! sweep. Pack strided inputs once, then reuse them across output columns.
//! The generated loop retains the bounds, dependence and exit-state proofs.
use super::{Emitter, Expr, HOST, I, I64, InstBuilder, Passes, Slot, Source, Stmt, Update, Value};
use crate::jit::{AbiParam, Run, parallel};
use cranelift_codegen::ir::Signature;
use std::{
    mem::offset_of,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

const SUB: usize = 1;
const REVERSE: usize = 2;
const SKIP_ZERO: usize = 4;
const TRANSPOSE_X: usize = 8;
const TRANSPOSE_Y: usize = 16;
const FUSE: usize = 32;

#[derive(Clone, Copy)]
pub(super) struct Product {
    dst: usize,
    x: usize,
    y: usize,
    flags: usize,
}

impl Update<'_> {
    pub(super) fn packed_product(&self) -> Option<Product> {
        let Stmt::Set(_, _, Expr::Binary(op, lhs, rhs)) = self.store else {
            return None;
        };
        let cell = |x: &Expr| matches!(x,Expr::Element(id,at) if *id==self.dst && super::cell(at,self.i,self.j));
        let (term, mut flags) = match op.as_str() {
            "+" if cell(lhs) => (rhs, 0),
            "+" if cell(rhs) => (lhs, 0),
            "-" if cell(lhs) => (rhs, SUB),
            _ => return None,
        };
        let Expr::Binary(op, a, b) = term.as_ref() else {
            return None;
        };
        if op != "*"
            || ![a, b]
                .iter()
                .all(|e| matches!(e.as_ref(), Expr::Element(..) | Expr::Scalar(_)))
        {
            return None;
        }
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
        let minimum = if guarded { 1 << 17 } else { 1 << 14 };
        let mut ok = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, cells, minimum);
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
        for (size, min) in [(n, 32), (m, 16), (k, 8)] {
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
    ) {
        let mut flags = product.flags;
        if sparse {
            flags |= SKIP_ZERO;
        }
        if pass.reverse {
            flags |= REVERSE;
        }
        if self.arithmetic.fuse() {
            flags |= FUSE;
        }
        let [dst, x, y, flags] =
            [product.dst, product.x, product.y, flags].map(|v| self.b.ins().iconst(I64, v as i64));
        let args = [
            self.run, dst, x, y, flags, rows.start, rows.end, cols.start, cols.end, pass.start,
            pass.end,
        ];
        let mut sig = Signature::new(self.b.func.signature.call_conv);
        sig.params.extend(args.map(|_| AbiParam::new(I64)));
        sig.returns.push(AbiParam::new(I64));
        let sig = self.b.import_signature(sig);
        let addr = self.b.ins().iconst(I64, apply as *const () as i64);
        let call = self.b.ins().call_indirect(sig, addr, &args);
        let ok = self.b.inst_results(call)[0];
        self.guard(ok);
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
        // immutable for the duration of all workers in the panel.
        unsafe { self.at(i, j).read() }
    }
}

struct Panel {
    tiles: AtomicU64,
    dst: Matrix,
    x: Matrix,
    y: Matrix,
    flags: usize,
}

const ROWS: usize = 8;
const COLS: usize = 4;
const DEPTH: usize = 32;

impl Panel {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fused_chunk(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        passes: Range<usize>,
    ) -> bool {
        self.chunk(rows, cols, passes)
    }

    #[inline(always)]
    fn chunk(&self, rows: Range<usize>, cols: Range<usize>, passes: Range<usize>) -> bool {
        let k = passes.len();
        let index = |p| {
            if self.flags & REVERSE != 0 {
                passes.end - 1 - p
            } else {
                passes.start + p
            }
        };
        // Keep dense columns together even when skipped pivots separate
        // them. A mixed column visits only its nonzero passes in R order.
        let mut full = Vec::with_capacity(cols.len() / COLS);
        let signed = |p, j| {
            let value = self.y.get(index(p), j);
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
                let mut b = [[0.; COLS]; DEPTH];
                for (p, row) in b.iter_mut().take(k).enumerate() {
                    *row = group.map(|j| signed(p, j));
                }
                full.push((group, b));
                width = 0;
            }
        }
        mixed.extend_from_slice(&group[..width]);
        if full.is_empty() && mixed.is_empty() {
            return true;
        }
        self.tiles.fetch_add(
            (rows.len().div_ceil(ROWS) * (full.len() + mixed.len())) as u64,
            Ordering::Relaxed,
        );
        let mut a = [[0.; ROWS]; DEPTH];
        for i in (rows.clone()).step_by(ROWS) {
            let take = (rows.end - i).min(ROWS);
            for (p, row) in a.iter_mut().take(k).enumerate() {
                let pivot = index(p);
                for (r, v) in row.iter_mut().take(take).enumerate() {
                    *v = self.x.get(i + r, pivot);
                }
            }
            for (columns, b) in &full {
                let ok = if take == ROWS {
                    self.tile(i, ROWS, *columns, &a[..k], &b[..k])
                } else {
                    self.tile(i, take, *columns, &a[..k], &b[..k])
                };
                if !ok {
                    return false;
                }
            }
            for &j in &mixed {
                let mut b = [[0.]; DEPTH];
                for (p, row) in b.iter_mut().take(k).enumerate() {
                    row[0] = signed(p, j);
                }
                if !self.tile(i, take, [j], &a[..k], &b[..k]) {
                    return false;
                }
            }
        }
        true
    }

    #[inline(always)]
    fn tile<const N: usize>(
        &self,
        i: usize,
        take: usize,
        cols: [usize; N],
        a: &[[f64; ROWS]],
        b: &[[f64; N]],
    ) -> bool {
        let mut sums = [[0.; ROWS]; N];
        for (sum, j) in sums.iter_mut().zip(cols) {
            // SAFETY: each job owns distinct columns and copies only
            // the valid rows, including the partial tile at the edge.
            unsafe {
                std::ptr::copy_nonoverlapping(self.dst.at(i, j), sum.as_mut_ptr(), take);
            }
        }
        let sums = if self.flags & FUSE != 0 {
            self.accumulate::<N, true>(sums, a, b)
        } else {
            self.accumulate::<N, false>(sums, a, b)
        };
        for (sum, j) in sums.iter().zip(cols) {
            if sum[..take].iter().fold(false, |bad, x| bad | x.is_nan()) {
                return false;
            }
            // SAFETY: same exclusive rectangle as the initial load.
            unsafe {
                std::ptr::copy_nonoverlapping(sum.as_ptr(), self.dst.at(i, j), take);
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
    let panel = Panel {
        tiles: AtomicU64::new(0),
        flags,
        dst: matrix(dst, false),
        x: matrix(x, flags & TRANSPOSE_X != 0),
        y: matrix(y, flags & TRANSPOSE_Y != 0),
    };
    let width = HOST.columns.clamp(64, 256) as usize;
    let depth = HOST.passes as usize;
    for p in (start..end).step_by(depth) {
        let limit = (p + depth).min(end);
        let passes = if flags & REVERSE != 0 {
            (end - (limit - start))..(end - (p - start))
        } else {
            p..limit
        };
        let columns = 1024.max(width * run.threads);
        for first in (left..right).step_by(columns) {
            let last = (first + columns).min(right);
            for i in (top..bottom).step_by(2048) {
                let stop = (i + 2048).min(bottom);
                let cost = (stop - i) * (last - first) * passes.len();
                let (ok, workers) = parallel::split(first..last, run.threads, cost, |cols| {
                    (cols.clone()).step_by(width).all(|j| {
                        let range = j..(j + width).min(cols.end);
                        #[cfg(target_arch = "x86_64")]
                        if flags & FUSE != 0 {
                            // SAFETY: Arithmetic::fuse checks CPU and OS support.
                            return unsafe { panel.fused_chunk(i..stop, range, passes.clone()) };
                        }
                        panel.chunk(i..stop, range, passes.clone())
                    })
                });
                run.counts.workers += workers as u64;
                run.counts.packed_panels += 1;
                if !ok || !run.poll() {
                    return 0;
                }
            }
        }
    }
    run.counts.packed_tiles += panel.tiles.into_inner();
    1
}
