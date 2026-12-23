//! Identify equivalent subscripts of a rectangular traversal. The pitch
//! is the row count of this binding, never that of another argument.
use super::{Emitter, Expr, I, I64, InstBuilder, Slot, Value};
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

// A cancelled intermediate may overflow even if the final position
// fits. Keep just those intermediates that need invocation-specific
// bounds. Each matrix coordinate is affine for a fixed physical pitch.
#[derive(Clone)]
struct Check<'a> {
    expr: &'a Expr,
    form: Form,
    row: usize,
    matrix: Option<(usize, usize)>,
}

#[derive(Clone, Default)]
pub(in crate::jit) struct Checks<'a>(Vec<Check<'a>>);

// All extents and the pitch are at most INT_MAX. Even the product of
// two extents and a signed 64-bit coefficient fits a signed 128-bit
// intermediate. The extrema lie at the corners of the rectangle.
extern "C" fn fits(
    a: i64,
    r: i64,
    c: i64,
    p: i64,
    q: i64,
    rows: i64,
    columns: i64,
    pitch: i64,
    limit: i64,
) -> i64 {
    let [a, r, c, p, q, rows, columns, pitch, limit] =
        [a, r, c, p, q, rows, columns, pitch, limit].map(i128::from);
    let base = a + p * pitch;
    let slope = c + q * pitch;
    i64::from([1, rows].into_iter().all(|i| {
        [1, columns]
            .into_iter()
            .all(|j| (base + r * i + slope * j).abs() <= limit)
    }))
}

impl<'a> Checks<'a> {
    fn matches(
        &mut self,
        expr: &'a Expr,
        row: usize,
        matrix: Option<(usize, usize)>,
        pitches: Option<&mut Vec<&'a Expr>>,
        wanted: Form,
    ) -> bool {
        let start = self.0.len();
        let matched = coordinate(expr, row, matrix, pitches, self) == Some(wanted);
        if !matched {
            self.0.truncate(start);
        }
        matched
    }

    pub(in crate::jit) fn axis(&mut self, expr: &'a Expr, counter: usize) -> bool {
        self.matches(expr, counter, None, None, ROW)
    }

    pub(in crate::jit) fn cell(
        &mut self,
        id: usize,
        at: &'a [Expr],
        row: usize,
        col: usize,
    ) -> bool {
        match at {
            [r, c] => self.axis(r, row) && self.axis(c, col),
            [x] => self.matches(x, row, Some((id, col)), None, CELL),
            _ => false,
        }
    }

    pub(in crate::jit) fn valid(
        &self,
        e: &mut Emitter,
        ranges: &[(usize, Value)],
    ) -> Option<Option<Value>> {
        let mut safe = None;
        for check in &self.0 {
            let one = e.b.ins().iconst(I64, 1);
            let extent = |i: usize| {
                if i == usize::MAX {
                    return Some(one);
                }
                ranges
                    .iter()
                    .find(|(id, _)| *id == i)
                    .map(|&(_, n)| n)
                    .or_else(|| e.locals[i].index.map(|index| index.one_based))
            };
            let rows = extent(check.row);
            let columns = check.matrix.map_or(Some(one), |(_, j)| extent(j));
            let Some((rows, columns)) = rows.zip(columns) else {
                return Some(Some(e.b.ins().icmp_imm_s(I::Equal, one, 0)));
            };
            let pitch = check
                .matrix
                .map_or(one, |(id, _)| e.dim(id, offset_of!(Slot, rows)));
            let limit = if check.double(e, check.expr) {
                1_i64 << 53
            } else {
                i64::from(i32::MAX)
            };
            let limit = e.b.ins().iconst(I64, limit);
            let [a, r, c, p, q] = check.form.map(|v| e.b.ins().iconst(I64, v));
            let result = e.r_api(
                fits as *const (),
                &[a, r, c, p, q, rows, columns, pitch, limit],
                Some(I64),
            )?;
            let valid = e.b.ins().icmp_imm_s(I::NotEqual, result, 0);
            safe = Some(match safe {
                Some(prior) => e.b.ins().band(prior, valid),
                None => valid,
            });
        }
        Some(safe)
    }
}

impl Check<'_> {
    // seq_len counters are integers even when their previous binding
    // held a double. Every subexpression has its own promotion point.
    fn double(&self, e: &Emitter, expr: &Expr) -> bool {
        match expr {
            Expr::Literal(_, kind) => *kind == super::DOUBLE,
            Expr::Scalar(i) if *i == self.row || self.matrix.is_some_and(|(_, j)| j == *i) => false,
            Expr::Scalar(i) | Expr::Element(i, _) => {
                e.locals[*i].index.is_none() && e.locals[*i].kind == super::DOUBLE
            }
            Expr::Unary(_, x) => self.double(e, x),
            Expr::Binary(op, a, b) if matches!(op.as_str(), "+" | "-" | "*" | "/") => {
                op == "/" || self.double(e, a) || self.double(e, b)
            }
            _ => false,
        }
    }
}

fn mentions(expr: &Expr, row: usize, col: usize) -> bool {
    match expr {
        Expr::Scalar(i) => *i == row || *i == col,
        Expr::Unary(_, arg) => mentions(arg, row, col),
        Expr::Binary(_, a, b) => mentions(a, row, col) || mentions(b, row, col),
        Expr::Element(_, args) | Expr::Call(_, args) => args.iter().any(|x| mentions(x, row, col)),
        _ => false,
    }
}

// A guarded pitch is a runtime hypothesis. Retain every occurrence,
// including independently supplied multipliers and displacements.
fn coordinate<'a>(
    expr: &'a Expr,
    row: usize,
    matrix: Option<(usize, usize)>,
    mut pitches: Option<&mut Vec<&'a Expr>>,
    checks: &mut Checks<'a>,
) -> Option<Form> {
    if let Some(checks) = pitches.as_deref_mut()
        && let Some((_, col)) = matrix
        && !matches!(literal(expr), Some(-1..=1))
        && !mentions(expr, row, col)
    {
        checks.push(expr);
        return Some([0, 0, 0, 1, 0]);
    }
    let value = match expr {
        Expr::Scalar(i) if *i == row => ROW,
        Expr::Scalar(j) if matrix.is_some_and(|(_, col)| col == *j) => COL,
        Expr::Size(op, id) if op == "nrow" && matrix.is_some_and(|(src, _)| src == *id) => {
            [0, 0, 0, 1, 0]
        }
        Expr::Literal(..) => [literal(expr)?, 0, 0, 0, 0],
        Expr::Unary(op, arg) if matches!(op.as_str(), "+" | "-") => {
            let a = coordinate(arg, row, matrix, pitches, checks)?;
            if op == "-" {
                product(a, [-1, 0, 0, 0, 0])?
            } else {
                a
            }
        }
        Expr::Binary(op, a, b) => {
            let a = coordinate(a, row, matrix, pitches.as_deref_mut(), checks)?;
            let b = coordinate(b, row, matrix, pitches, checks)?;
            match op.as_str() {
                "+" | "-" => {
                    let mut sum = a;
                    for (x, y) in sum.iter_mut().zip(b) {
                        *x = if op == "+" {
                            x.checked_add(y)?
                        } else {
                            x.checked_sub(y)?
                        };
                    }
                    sum
                }
                "*" => product(a, b)?,
                "/" if matches!(b, [1 | -1, 0, 0, 0, 0]) => product(a, b)?,
                _ => return None,
            }
        }
        _ => return None,
    };
    if !bounded(value) {
        checks.0.push(Check {
            expr,
            form: value,
            row,
            matrix,
        });
    }
    Some(value)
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
fn stride<'a>(
    base: &'a Expr,
    id: usize,
    col: usize,
    checks: &mut Checks<'a>,
) -> Option<Vec<&'a Expr>> {
    // A literal unit pitch also occurs in single-row matrices. Keep
    // the complete factor for the guard, including any internal arithmetic.
    if let Expr::Binary(op, a, b) = base
        && op == "*"
    {
        for (index, pitch) in [(a, b), (b, a)] {
            if checks.matches(index, col, None, None, [-1, 1, 0, 0, 0]) {
                return Some(vec![pitch]);
            }
        }
    }
    let mut pitches = Vec::new();
    checks
        .matches(
            base,
            usize::MAX,
            Some((id, col)),
            Some(&mut pitches),
            [0, 0, 0, -1, 1],
        )
        .then_some(pitches)
}

pub(in crate::jit) fn pitched_cell<'a>(
    id: usize,
    at: &'a [Expr],
    row: usize,
    col: usize,
    checks: &mut Checks<'a>,
) -> Option<Vec<&'a Expr>> {
    let [expr] = at else {
        return None;
    };
    if let Some(parts) = parts(at) {
        for (r, base) in parts {
            if checks.axis(r, row)
                && let Some(pitches) = stride(base, id, col, checks)
            {
                return Some(pitches);
            }
        }
    }
    let mut pitches = Vec::new();
    checks
        .matches(expr, row, Some((id, col)), Some(&mut pitches), CELL)
        .then_some(pitches)
}

// Group and tile plans can use the column counter itself after
// validating a full linear coordinate, even if the row occurs inside
// a difference. Ordinary slices still evaluate the original offset.
pub(in crate::jit) fn guarded_column<'a>(
    id: usize,
    at: &'a [Expr],
    row: usize,
    col: usize,
    checks: &mut Checks<'a>,
) -> Option<(Column<'a>, Vec<&'a Expr>)> {
    fn counter(expr: &Expr, col: usize) -> Option<&Expr> {
        match expr {
            Expr::Scalar(j) if *j == col => Some(expr),
            Expr::Unary(_, arg) => counter(arg, col),
            Expr::Binary(_, a, b) => counter(a, col).or_else(|| counter(b, col)),
            _ => None,
        }
    }
    let pitches = pitched_cell(id, at, row, col, checks)?;
    Some((Column::Index(counter(&at[0], col)?), pitches))
}

pub(in crate::jit) fn panel_row<'a>(
    id: usize,
    at: &'a [Expr],
    column: usize,
    checks: &mut Checks<'a>,
) -> Option<(&'a Expr, Vec<&'a Expr>)> {
    if let [row, col] = at
        && checks.axis(col, column)
    {
        return Some((row, Vec::new()));
    }
    parts(at)?.into_iter().find_map(|(row, base)| {
        if checks.matches(base, usize::MAX, Some((id, column)), None, [0, 0, 0, -1, 1]) {
            Some((row, Vec::new()))
        } else {
            Some((row, stride(base, id, column, checks)?))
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
                Checks::default().axis(x, *id).then_some(*id)
            }
        }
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

pub(in crate::jit) fn column<'a>(
    id: usize,
    at: &'a [Expr],
    row: usize,
    checks: &mut Checks<'a>,
    counter: impl Fn(usize) -> bool,
) -> Option<Column<'a>> {
    if let [r, col] = at
        && checks.axis(r, row)
    {
        if let Some(Expr::Scalar(j)) = other(col, usize::MAX)
            && counter(*j)
        {
            checks.axis(col, *j);
        }
        return Some(Column::Index(col));
    }
    // Only an actual integral loop index can replace the full
    // coordinate. Evaluate other offsets with their original R types.
    if let [x] = at
        && let Some(col @ Expr::Scalar(j)) = other(x, row)
        && counter(*j)
        && checks.cell(id, at, row, *j)
    {
        return Some(Column::Index(col));
    }
    parts(at)?
        .into_iter()
        .find_map(|(r, base)| checks.axis(r, row).then_some(Column::Offset(base)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_extrema_follow_the_current_shape_and_type() {
        let max = i64::from(i32::MAX);
        assert_eq!(fits(0, 1, 0, 0, 1, 5, 4, 5, max), 1);
        assert_eq!(fits(0, 1, 0, 0, 1, 1, 1, max, max), 0);
        assert_eq!(fits(0, 1, 0, 0, 1, 1, 1, max, 1 << 53), 1);
        assert_eq!(fits(max, 1, 0, -1, 0, 4, 4, 4, max), 1);
        assert_eq!(fits(max, 1, 0, -1, 0, 4, 4, 3, max), 0);
        assert_eq!(fits(-max, 1, -1, 0, 0, 4, 4, 3, max), 0);
    }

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
