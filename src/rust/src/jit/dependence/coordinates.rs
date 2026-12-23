//! Identify equivalent subscripts of a rectangular traversal. The pitch
//! is the row count of this binding, never that of another argument.
use super::{Emitter, Expr, I, InstBuilder, Slot, Value};
use crate::jit::bounds::literal;
use std::mem::offset_of;

// Coefficients of 1, row, column, pitch and column * pitch.
type Form = [i64; 5];
const ROW: Form = [0, 1, 0, 0, 0];
const COL: Form = [0, 0, 1, 0, 0];
const CELL: Form = [0, 1, 0, -1, 1];

// row - 1, pitch - row, column - 1 and (pitch - 1)*(column - 1)
// are nonnegative and sum to pitch*column - 1 for matrix coordinates.
// A linear index may have row > pitch. In that case use pitch - 1
// and row - pitch for the first two terms. The sum is then the linear
// position minus one. The extra vertex with slope r covers this case.
fn bounded([a, r, c, p, q]: Form) -> bool {
    let base = i128::from(a) + i128::from(r) + i128::from(c) + i128::from(p) + i128::from(q);
    let limit = i128::from(i32::MAX);
    let [r, c, p, q] = [r, c, p, q].map(i128::from);
    [0, r + p + q, p + q, c + q, q, r]
        .iter()
        .all(|slope| (base + slope * (limit - 1)).abs() <= limit)
}

fn product(a: Form, b: Form) -> Option<Form> {
    let mut out = [0_i64; 5];
    for (i, x) in a.into_iter().enumerate().filter(|(_, x)| *x != 0) {
        for (j, y) in b.into_iter().enumerate().filter(|(_, y)| *y != 0) {
            let k = match (i, j) {
                (0, j) => j,
                (i, 0) => i,
                (2, 3) | (3, 2) => 4,
                _ => return None,
            };
            out[k] = out[k].checked_add(x.checked_mul(y)?)?;
        }
    }
    Some(out)
}

fn form(expr: &Expr, row: usize, matrix: Option<(usize, usize)>) -> Option<Form> {
    let value = match expr {
        Expr::Scalar(i) if *i == row => ROW,
        Expr::Scalar(j) if matrix.is_some_and(|(_, col)| col == *j) => COL,
        Expr::Size(op, id) if op == "nrow" && matrix.is_some_and(|(src, _)| src == *id) => {
            [0, 0, 0, 1, 0]
        }
        Expr::Literal(..) => [literal(expr)?, 0, 0, 0, 0],
        Expr::Unary(op, arg) if matches!(op.as_str(), "+" | "-") => {
            let a = form(arg, row, matrix)?;
            if op == "-" { a.map(|x| -x) } else { a }
        }
        Expr::Binary(op, a, b) => {
            let a = form(a, row, matrix)?;
            let b = form(b, row, matrix)?;
            match op.as_str() {
                "+" => std::array::from_fn(|k| a[k] + b[k]),
                "-" => std::array::from_fn(|k| a[k] - b[k]),
                "*" => product(a, b)?,
                "/" if matches!(b, [1 | -1, 0, 0, 0, 0]) => product(a, b)?,
                _ => return None,
            }
        }
        _ => return None,
    };
    bounded(value).then_some(value)
}

pub(in crate::jit) fn axis(expr: &Expr, counter: usize) -> bool {
    form(expr, counter, None) == Some(ROW)
}

pub(in crate::jit) fn cell(id: usize, at: &[Expr], row: usize, col: usize) -> bool {
    match at {
        [r, c] => axis(r, row) && axis(c, col),
        [x] => form(x, row, Some((id, col))) == Some(CELL),
        _ => false,
    }
}

fn other(x: &Expr, row: usize) -> Option<&Expr> {
    match x {
        Expr::Scalar(j) if *j != row => Some(x),
        Expr::Binary(_, a, b) => other(a, row).or_else(|| other(b, row)),
        Expr::Unary(_, a) => other(a, row),
        _ => None,
    }
}

// A contiguous slice can spell the row on either side of an addition.
fn parts(at: &[Expr]) -> Option<[(&Expr, &Expr); 2]> {
    let [Expr::Binary(op, a, b)] = at else {
        return None;
    };
    (op == "+").then_some([(a, b), (b, a)])
}

// A stable expression can supply the physical stride. Its value must
// match this binding's pitch on the invocation that uses the schedule.
fn stride(base: &Expr, col: usize) -> Option<&Expr> {
    let Expr::Binary(op, x, y) = base else {
        return None;
    };
    if op != "*" {
        return None;
    }
    [(x.as_ref(), y.as_ref()), (y.as_ref(), x.as_ref())]
        .into_iter()
        .find_map(|(index, pitch)| {
            (form(index, col, None) == Some([-1, 1, 0, 0, 0])).then_some(pitch)
        })
}

pub(in crate::jit) fn pitched_cell(at: &[Expr], row: usize, col: usize) -> Option<&Expr> {
    parts(at)?.into_iter().find_map(|(r, base)| {
        if axis(r, row) {
            stride(base, col)
        } else {
            None
        }
    })
}

pub(in crate::jit) fn panel_row(
    id: usize,
    at: &[Expr],
    column: usize,
) -> Option<(&Expr, Option<&Expr>)> {
    if let [row, col] = at
        && axis(col, column)
    {
        return Some((row, None));
    }
    parts(at)?.into_iter().find_map(|(row, base)| {
        if form(base, usize::MAX, Some((id, column))) == Some([0, 0, 0, -1, 1]) {
            Some((row, None))
        } else {
            Some((row, Some(stride(base, column)?)))
        }
    })
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn matching_pitch(&mut self, id: usize, expr: &Expr) -> Option<Value> {
        let value = self.expr(expr)?;
        let rows = self.dim(id, offset_of!(Slot, rows));
        let matrix = self.b.ins().icmp_imm_s(I::NotEqual, rows, 0);
        let actual = self.b.ins().fcvt_from_sint(super::F64, rows);
        let same = self.b.ins().fcmp(crate::jit::F::Equal, value.0, actual);
        Some(self.b.ins().band(matrix, same))
    }
}

#[derive(Clone, Copy)]
pub(in crate::jit) enum Column<'a> {
    Index(&'a Expr),
    // Keep the actual R displacement. A fractional multiplier of the
    // pitch can still give an integral position within a column.
    Offset(&'a Expr),
}

impl<'a> Column<'a> {
    pub(in crate::jit) fn expression(self) -> &'a Expr {
        match self {
            Self::Index(x) | Self::Offset(x) => x,
        }
    }

    pub(in crate::jit) fn counter(self) -> Option<usize> {
        match self {
            Self::Offset(_) => None,
            Self::Index(x) => {
                let Expr::Scalar(id) = other(x, usize::MAX)? else {
                    return None;
                };
                axis(x, *id).then_some(*id)
            }
        }
    }

    pub(in crate::jit) fn stride(self, counter: usize) -> Option<&'a Expr> {
        let Self::Offset(base) = self else {
            return None;
        };
        stride(base, counter)
    }

    pub(in crate::jit) fn start(self, e: &mut Emitter, id: usize) -> Option<Value> {
        match self {
            Self::Index(expr) => {
                let pitch = e.dim(id, offset_of!(Slot, rows));
                e.guard(pitch);
                let col = e.subscript(expr, id, offset_of!(Slot, cols))?;
                Some(e.b.ins().imul(col, pitch))
            }
            Self::Offset(expr) => {
                let x = e.expr(expr)?;
                // Test the actual first subscript. A small displacement
                // can round away in R's addition. At later positive
                // integer positions the spacing only increases, and
                // every R integer is even at the last binary64 bit.
                let one = e.b.ins().f64const(1.0);
                let first = e.b.ins().fadd(x.0, one);
                let (n, exact) = e.whole_number(first);
                e.guard(exact);
                let valid = e.b.ins().icmp_imm_s(I::SignedGreaterThan, n, 0);
                e.guard(valid);
                Some(e.b.ins().iadd_imm_s(n, -1))
            }
        }
    }
}

pub(in crate::jit) fn column(
    id: usize,
    at: &[Expr],
    row: usize,
    counter: impl Fn(usize) -> bool,
) -> Option<Column<'_>> {
    if let [r, col] = at
        && axis(r, row)
    {
        return Some(Column::Index(col));
    }
    // Only an actual integral loop index can replace the full
    // coordinate. Evaluate other offsets with their original R types.
    if let [x] = at
        && let Some(col @ Expr::Scalar(j)) = other(x, row)
        && counter(*j)
        && cell(id, at, row, *j)
    {
        return Some(Column::Index(col));
    }
    parts(at)?
        .into_iter()
        .find_map(|(r, base)| axis(r, row).then_some(Column::Offset(base)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_proof_checks_even_cancelled_intermediates() {
        assert!(bounded(CELL));
        assert!(bounded([0, 0, 0, 0, 1]));
        assert!(!bounded([0, 1, 0, 0, 1]));
        assert!(!bounded([1, 1, 0, 0, 0]));
        assert!(!bounded([i64::from(i32::MAX), 1, 0, -1, 0]));
        assert!(product(ROW, ROW).is_none());
    }
}
