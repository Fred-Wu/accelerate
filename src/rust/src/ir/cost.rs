use super::{Expr, Op, Sequence};
use crate::Slot;

// Only inspect values already prepared by the caller. Unknown bounds
// retain the general plan. These estimates never replace a loop guard.
fn number(x: &Expr, slots: &[Slot]) -> Option<f64> {
    let value = match x {
        Expr::Literal(n, _) => *n,
        Expr::Unary(op, x) if *op == Op::Sub => -number(x, slots)?,
        Expr::Unary(op, x) if *op == Op::Add => number(x, slots)?,
        Expr::Scalar(id) if slots[*id].kind != crate::UNBOUND => slots[*id].scalar,
        Expr::Size(dimension, id) => match dimension {
            crate::ir::Dimension::Length => f64::from(slots[*id].len),
            crate::ir::Dimension::Rows => f64::from(slots[*id].rows),
            crate::ir::Dimension::Columns => f64::from(slots[*id].cols),
        },
        _ => return None,
    };
    value.is_finite().then_some(value)
}

pub(crate) fn prepared(x: &Expr, slots: &[Slot]) -> Option<i64> {
    integer(number(x, slots)?)
}

fn integer(value: f64) -> Option<i64> {
    let n = value as i32;
    (n as f64 == value).then_some(i64::from(n))
}

pub(crate) fn span(seq: &Sequence, slots: &[Slot]) -> Option<u64> {
    visits(seq, |x| number(x, slots))
}

fn visits(seq: &Sequence, value: impl Fn(&Expr) -> Option<f64>) -> Option<u64> {
    let n = |x: &Expr| integer(value(x)?);
    match seq {
        Sequence::Count(x) => n(x)?.try_into().ok(),
        Sequence::Elements(id) => n(&Expr::Size(super::Dimension::Length, *id))?
            .try_into()
            .ok(),
        Sequence::Range(a, b)
        | Sequence::Seq {
            from: a,
            to: b,
            by: None,
            ..
        } => Some(n(a)?.abs_diff(n(b)?) + 1),
        Sequence::Seq {
            from,
            to,
            by: Some(step),
            ..
        } => {
            let step = value(step)?;
            if step == 0. {
                return None;
            }
            let steps = (value(to)? - value(from)?) / step;
            // Allow the same endpoint tolerance as sequence::stepped.
            (0.0..i32::MAX as f64)
                .contains(&steps)
                .then(|| (steps + 1e-10) as u64 + 1)
        }
    }
}

pub(crate) const MIN_PRODUCT_AXIS: i64 = 16;
// A register sweep can update several columns directly for short depths.
// For shifted accesses the fallback depends on the innermost axis.
pub(crate) const MIN_UPDATE_DEPTH: i64 = 8;

pub(crate) fn product_depth(order: [usize; 3]) -> i64 {
    match order {
        [_, _, 2] => 1,        // A complete dot product per destination.
        [_, _, 0] => 4,        // Direct contiguous row SIMD.
        [0, 2, 1] => 2,        // Strided columns within a row.
        _ => MIN_UPDATE_DEPTH, // The outer pass permits a column sweep.
    }
}
pub(crate) const MIN_PRODUCT_CELLS: i64 = 1 << 14;
pub(crate) const MIN_PRODUCT_WORK: i64 = 1 << 15;

// A versioned region also pays for inspecting its selectors, staging
// inputs, and running the original loop over the final columns.
pub(crate) fn region(cols: usize, work: usize) -> bool {
    cols >= 4 && cols.saturating_mul(work) >= 2 * MIN_PRODUCT_WORK as usize
}

// Split both independent axes when one column panel would force
// repeated packing of a tall input. Prefer taller panels since the
// right operand carries checks for conditional passes and scaling.
pub(crate) fn region_block(
    rows: usize,
    passes: usize,
    poll: usize,
    strip: usize,
    lanes: usize,
) -> Option<(usize, usize)> {
    let area = poll.checked_div(passes)?;
    if area < strip * lanes {
        return None;
    }
    // Limit the number of times each worker must repack a tall left
    // operand while keeping the conditional right panel in use longer.
    let target = (2 * area.isqrt() / strip).max(1) * strip;
    let height = rows.min(target.min(area / lanes / strip * strip));
    let width = area / height / lanes * lanes;
    Some((height, width))
}

// Bound the number of adjacent register groups streamed per panel.
pub(crate) const PANEL_GROUPS: usize = 32;

// Keep a complete short traversal in registers. For longer ones,
// share the cache budget between a left strip and a panel of right
// operands, accounting for every contribution per logical pass.
pub(crate) fn panel_shape(
    terms: usize,
    passes: usize,
    strip_depth: usize,
    cols: usize,
    cells: usize,
    rows: usize,
    lanes: usize,
) -> (usize, usize) {
    // Each logical pass may interleave several terms. Both strips must
    // fit in L1 and the complete right panel must fit its L2 allowance.
    let budget = cells / terms;
    let target = cols.div_ceil(lanes).clamp(1, PANEL_GROUPS) * lanes;
    let depth = passes.min((strip_depth / terms).min(budget / (rows + target)).max(1));
    let width = ((budget / depth).saturating_sub(rows) / lanes).max(1) * lanes;
    (width.min(target), depth)
}

// Leave room for address arithmetic and polling in grouped loops.
pub(crate) fn registers(arm64: bool) -> usize {
    if arm64 { 28 } else { 14 }
}

// Estimate the cost of one copy independently of its logical step. Allow
// headroom for temporaries on targets with sixteen vector registers.
pub(crate) struct LoopCost {
    pub operations: usize,
    pub loads: usize,
    pub live: usize,
}

impl LoopCost {
    pub(crate) fn factor(&self, ordered: bool) -> i64 {
        // A compact body can hide loop control. Larger copies tend to
        // spill registers or add compilation work for little benefit.
        // Ordered folds update the same sums in source order. Two pairs
        // can amortise a poll even with extra live inputs on AArch64.
        let wide = ordered && cfg!(target_arch = "aarch64");
        let work = if wide { 48 } else { 32 };
        for copies in [4, 2] {
            if (!ordered || copies == 2)
                && (self.operations + self.loads) * copies <= work
                && self.live + self.loads * copies <= registers(wide)
            {
                return copies as i64;
            }
        }
        1
    }
}

// A standalone traversal must recover compilation of a second body
// in one call. Reusable kernels still pack each complete pair.
pub(crate) fn worth_packing(visits: Option<u64>, operations: usize, streams: usize) -> bool {
    const MIN_WORK: u64 = 1 << 17;
    let work = (operations + streams).max(1) as u64;
    visits.is_none_or(|n| n.saturating_mul(work) > MIN_WORK)
}

#[cfg(test)]
mod tests {
    use super::LoopCost;

    #[test]
    fn region_panels_respect_poll_and_cache_budgets() {
        for strip in [8, 12] {
            let poll = 1 << 24;
            for depth in [12, 64, 1000, 2000, poll / (strip * 4)] {
                let (h, w) = super::region_block(1000, depth, poll, strip, 4).unwrap();
                assert!(h <= 1000 && (h == 1000 || h % strip == 0));
                assert!(w >= 4 && w % 4 == 0 && h * w * depth <= poll);
            }
            assert!(super::region_block(1000, poll, poll, strip, 4).is_none());
            for terms in [1, 2, 3, 9] {
                let (w, d) = super::panel_shape(terms, 511, 256, 243, 32768, strip, 4);
                assert!(w >= 4 && w % 4 == 0 && d >= 1);
                assert!(terms * d <= 256 && terms * d * (w + strip) <= 32768);
            }
        }
    }

    #[test]
    fn code_size_and_register_pressure_can_independently_limit_unrolling() {
        let factor = |operations, loads, live| {
            LoopCost {
                operations,
                loads,
                live,
            }
            .factor(false)
        };
        assert_eq!(factor(5, 3, 2), 4);
        assert_eq!(factor(6, 3, 2), 2);
        assert_eq!(factor(5, 3, 3), 2);
        assert_eq!(factor(14, 3, 2), 1);
        assert_eq!(factor(6, 5, 5), 1);
    }
}
