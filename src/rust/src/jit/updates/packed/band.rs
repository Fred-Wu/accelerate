//! Complete the dependent rows of a dense triangular update in pivot order.
//! Each worker owns the same columns for this band and its rectangle.
use super::{
    BAND_COLUMNS, DIVIDE, Expr, FUSE, Matrix, Panel, Product, REVERSE, SUB, Stmt, TRANSPOSE_Y,
    VECTOR,
};
use crate::ir::{Op, cell};
use crate::jit::hardware::MAX_BAND;
use std::ops::Range;

#[derive(Clone, Copy)]
pub(in crate::jit::updates) enum Band {
    Unit,
    Scale {
        id: usize,
        divide: bool,
        vector: bool,
    },
}

impl Product {
    // The triangular planner already proved the pivot store and any
    // saved scalar agree. Leave more complex expressions in generated code.
    pub(in crate::jit::updates) fn band_setup(
        self,
        k: usize,
        j: usize,
        setup: &[Stmt],
    ) -> Option<Band> {
        if self.dst != self.y || self.flags & TRANSPOSE_Y != 0 {
            return None;
        }
        let rhs = match setup.first() {
            None => return Some(Band::Unit),
            Some(Stmt::Set(_, _, rhs)) => rhs,
            _ => return None,
        };
        let pivot =
            |e: &Expr| matches!(e, Expr::Element(id, at) if *id == self.dst && cell(at, k, j));
        Band::from_value(rhs, k, pivot)
    }
}

impl Band {
    pub(in crate::jit::updates) fn from_value(
        rhs: &Expr,
        k: usize,
        pivot: impl Fn(&Expr) -> bool,
    ) -> Option<Self> {
        if pivot(rhs) {
            return Some(Band::Unit);
        }
        let Expr::Binary(op, x, y) = rhs else {
            return None;
        };
        let factor = match *op {
            Op::Div | Op::Mul if pivot(x) => y,
            Op::Mul if pivot(y) => x,
            _ => return None,
        };
        let Expr::Element(id, at) = factor.as_ref() else {
            return None;
        };
        let vector = matches!(at.as_slice(), [Expr::Scalar(i)] if *i == k);
        if !vector && !cell(at, k, k) {
            return None;
        }
        Some(Band::Scale {
            id: *id,
            divide: *op == Op::Div,
            vector,
        })
    }
}

impl Panel {
    pub(super) fn prepare_band(
        &self,
        cols: Range<usize>,
        pivots: Range<usize>,
        edge: usize,
        diagonal: Option<Matrix>,
    ) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        if self.flags & FUSE != 0 {
            // SAFETY: Arithmetic::fuse checks FMA support on this CPU.
            return unsafe { self.fused_band(cols, pivots, edge, diagonal) };
        }
        self.band_rows(cols, pivots, edge, diagonal)
    }

    // Without the target feature, mul_add can call libm once per lane.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn fused_band(
        &self,
        cols: Range<usize>,
        pivots: Range<usize>,
        edge: usize,
        diagonal: Option<Matrix>,
    ) -> Option<()> {
        self.band_rows(cols, pivots, edge, diagonal)
    }

    #[inline(always)]
    fn band_rows(
        &self,
        cols: Range<usize>,
        pivots: Range<usize>,
        edge: usize,
        diagonal: Option<Matrix>,
    ) -> Option<()> {
        let upper = self.flags & REVERSE != 0;
        let n = pivots.len();
        let height = if upper {
            pivots.end.checked_sub(edge)?
        } else {
            edge.checked_sub(pivots.start)?
        };
        // An odd rectangular height leaves one extra row in this band.
        if !(n..=n + 1).contains(&height) || !cols.len().is_multiple_of(BAND_COLUMNS) {
            return None;
        }
        let row = |r: usize| {
            if upper {
                pivots.end - 1 - r
            } else {
                pivots.start + r
            }
        };
        // The pivot factor is the writable view of the destination. It
        // may be transposed when the recurrence advances along a row.
        // Keep adjacent right-hand sides in adjacent lanes while each
        // coefficient updates all eight columns.
        let mut scratch = [[0.; BAND_COLUMNS]; MAX_BAND as usize + 1];
        let rows = scratch.get_mut(..height)?;
        for j in cols.step_by(BAND_COLUMNS) {
            for (t, item) in rows.iter_mut().enumerate() {
                *item = std::array::from_fn(|c| self.y.get(row(t), j + c));
            }
            for t in 0..n {
                let k = row(t);
                if let Some(d) = diagonal {
                    let diag = d.get(k, if self.flags & VECTOR != 0 { 0 } else { k });
                    for v in &mut rows[t] {
                        if self.flags & DIVIDE != 0 {
                            *v /= diag;
                        } else {
                            *v *= diag;
                        }
                    }
                }
                let mut u = rows[t];
                if self.flags & SUB != 0 {
                    u = u.map(|x| -x);
                }
                if let Some(kernel) = self.kernel {
                    let rest = &mut rows[t + 1..];
                    if !rest.is_empty() {
                        let bytes = if self.x.narrow { 4 } else { 8 };
                        let step = self.x.row as isize * if upper { -bytes } else { bytes };
                        let first = self.x.input(row(t + 1), k);
                        // SAFETY: the triangular planner checks the
                        // coefficient span. Each worker owns all remaining
                        // rows of this scratch band in pivot order.
                        unsafe {
                            kernel(
                                rest.as_mut_ptr().cast(),
                                first,
                                u.as_ptr(),
                                rest.len(),
                                BAND_COLUMNS,
                                step,
                            )
                        };
                    }
                    continue;
                }
                for (offset, item) in rows[t + 1..].iter_mut().enumerate() {
                    let coeff = self.x.get(row(t + 1 + offset), k);
                    for c in 0..BAND_COLUMNS {
                        item[c] = if self.flags & FUSE != 0 {
                            u[c].mul_add(coeff, item[c])
                        } else {
                            item[c] + coeff * u[c]
                        };
                    }
                }
            }
            for (t, item) in rows.iter().enumerate() {
                if item.iter().any(|v| v.is_nan()) {
                    return None;
                }
                for (c, &value) in item.iter().enumerate() {
                    // SAFETY: the planner checked the destination span.
                    // Each entire group belongs to this worker alone.
                    unsafe {
                        self.y.at(row(t), j + c).write(value);
                    }
                }
            }
        }
        Some(())
    }
}
