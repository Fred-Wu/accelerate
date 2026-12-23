//! Identify equivalent subscripts of a rectangular traversal. The pitch
//! is the row count of this binding, never that of another argument.
use super::Expr;
use crate::jit::bounds::literal;

// Coefficients of 1, row, column, pitch and column * pitch.
type Form = [i64; 5];
const ROW: Form = [0, 1, 0, 0, 0];
const COL: Form = [0, 0, 1, 0, 0];
const CELL: Form = [0, 1, 0, -1, 1];

// row - 1, pitch - row, column - 1 and (pitch - 1)*(column - 1)
// are nonnegative and sum to pitch*column - 1. Bounding a linear form
// at the five vertices therefore checks every legal matrix coordinate.
fn bounded([a, r, c, p, q]: Form) -> bool {
    let base = i128::from(a) + i128::from(r) + i128::from(c) + i128::from(p) + i128::from(q);
    let limit = i128::from(i32::MAX);
    let [r, c, p, q] = [r, c, p, q].map(i128::from);
    [0, r + p + q, p + q, c + q, q]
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

// Grouped and tiled reductions use the same column identity as updates.
pub(in crate::jit) fn column(id: usize, at: &[Expr], row: usize) -> Option<&Expr> {
    let arg = other(at.last()?, row)?;
    let Expr::Scalar(col) = arg else { return None };
    cell(id, at, row, *col).then_some(arg)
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
        assert!(product(ROW, ROW).is_none());
    }
}
