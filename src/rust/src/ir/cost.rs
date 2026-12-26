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

// Logical coordinates index private storage independently of the
// physical result. Require a prepared, positive, bounded extent. The
// generated accesses retain the ordinary per-dimension bounds guards.
pub(crate) fn axis_limit(seq: &Sequence, slots: &[Slot]) -> Option<i32> {
    let bound = |x: &Expr| {
        let n = integer(estimate(x, slots)?)? as i32;
        (n > 0).then_some(n)
    };
    match seq {
        Sequence::Count(n) => bound(n),
        Sequence::Range(a, b) | Sequence::Seq { from: a, to: b, .. } => {
            Some(bound(a)?.max(bound(b)?))
        }
        Sequence::Elements(_) => None,
    }
}

// Estimate arithmetic on prepared scalars and dimensions without
// evaluating R. Generated code checks types, overflow and actual bounds.
// Standalone compilation still requires directly prepared endpoints.
fn estimate(x: &Expr, slots: &[Slot]) -> Option<f64> {
    evaluate(x, slots, false)
}

pub(crate) fn whole_stride(x: &Expr, slots: &[Slot]) -> bool {
    evaluate(x, slots, true)
        .and_then(integer)
        .is_some_and(|n| n != 0)
}

fn evaluate(x: &Expr, slots: &[Slot], exact: bool) -> Option<f64> {
    let Expr::Binary(op, a, b) = x else {
        return number(x, slots);
    };
    // A fused multiply-add can round differently in generated code.
    // Only use its separate operations for a cost estimate.
    if exact && matches!(op, Op::Add | Op::Sub) && (super::multiply(a) || super::multiply(b)) {
        return None;
    }
    let (a, b) = (evaluate(a, slots, exact)?, evaluate(b, slots, exact)?);
    let n = match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Max => a.max(b),
        _ => return None,
    };
    n.is_finite().then_some(n)
}

pub(crate) fn footprint(seq: &Sequence, slots: &[Slot]) -> Option<u64> {
    if let Sequence::Count(x) = seq {
        // Nonpositive while limits execute no iterations. Keep the
        // original traversal so it also handles invalid seq_len inputs.
        return Some(integer(estimate(x, slots)?)?.max(0) as u64);
    }
    visits(seq, |x| estimate(x, slots))
}

// Packed products amortise an extra traversal across a panel. A
// two-axis scalar fold instead adds a full matrix read and write,
// plus allocation and initialisation if the old result is live.
// A single output axis can already group adjacent dot products.
pub(crate) fn worth_distributing(
    depth: Option<u64>,
    product: bool,
    axes: usize,
    reuse: bool,
) -> bool {
    let min = if product {
        MIN_PRODUCT_DEPTH as u64
    } else {
        let terms = if axes == 2 { 16 } else { 2 };
        if reuse { terms } else { terms * 2 }
    };
    depth.is_none_or(|n| n >= min)
}

pub(crate) const MIN_PRODUCT_AXIS: i64 = 16;
pub(crate) const MIN_PRODUCT_DEPTH: i64 = 8;
pub(crate) const MIN_PRODUCT_CELLS: i64 = 1 << 14;
pub(crate) const MIN_PRODUCT_WORK: i64 = 1 << 15;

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
