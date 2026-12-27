use super::*;
use crate::ir::region::sweep::{Sweep, Value};
const WIDTH: usize = 8;
type Lanes = [f64; WIDTH];

struct SharedRows<'a> {
    a: Matrix,
    z: &'a mut [Lanes],
    x: &'a [Lanes],
    pivots: [usize; 2],
}

impl Sweep {
    pub(super) fn suffix(&self, inputs: &Buffers, cols: usize, reverse: bool) -> Option<usize> {
        if !self.guard {
            return Some(cols - 1);
        }
        // Before the first active pivot, a solve cannot have changed
        // any row. A backward scatter never changes a future pivot.
        let mut budget = SEARCH_LIMIT;
        for pos in (0..cols).rev() {
            let j = if reverse { cols - 1 - pos } else { pos };
            for p in 0..self.rows {
                budget = budget.checked_sub(1)?;
                let k = if self.reverse { self.rows - 1 - p } else { p };
                let mut x = inputs.bind(self.dst).get(k, j);
                if let Some(a) = self.scale {
                    x *= a
                }
                if x.is_nan() {
                    return None;
                }
                if x != 0. && !self.range(k).is_empty() {
                    return Some(pos);
                }
            }
        }
        None
    }

    fn range(&self, k: usize) -> Range<usize> {
        if self.before { 0..k } else { k + 1..self.rows }
    }

    fn eval(
        &self,
        inputs: &Buffers,
        regs: &mut [Lanes],
        range: Range<usize>,
        k: usize,
        columns: Range<usize>,
        active: &[bool; WIDTH],
    ) -> Option<()> {
        for pos in range {
            let v = match self.setup[pos] {
                Value::Copy(r) => regs[r],
                Value::Number(x) => [x; WIDTH],
                Value::Diagonal(m) => [inputs.bind(m).get(k, k); WIDTH],
                Value::Column(m) => std::array::from_fn(|c| {
                    inputs
                        .bind(m)
                        .get(k, (columns.start + c).min(columns.end - 1))
                }),
                Value::Fused {
                    product: [x, y],
                    addend,
                    negative_product,
                    negative_addend,
                } => std::array::from_fn(|c| {
                    let a = regs[x][c];
                    let b = regs[addend][c];
                    let a = if negative_product { -a } else { a };
                    let b = if negative_addend { -b } else { b };
                    a.mul_add(regs[y][c], b)
                }),
                Value::Binary(op, a, b) => {
                    let (x, y) = (regs[a], regs[b]);
                    match op {
                        Op::Add => std::array::from_fn(|c| x[c] + y[c]),
                        Op::Sub => std::array::from_fn(|c| x[c] - y[c]),
                        Op::Mul => std::array::from_fn(|c| x[c] * y[c]),
                        Op::Div => std::array::from_fn(|c| x[c] / y[c]),
                        _ => unreachable!(),
                    }
                }
            };
            if v.iter().zip(active).any(|(x, on)| *on && x.is_nan()) {
                return None;
            }
            regs[pos + 1] = v;
        }
        Some(())
    }

    pub(super) fn run(&self, inputs: &Buffers, cols: Range<usize>) -> Option<(u64, u64)> {
        let mut elements = 0;
        let dst = inputs.bind(self.dst);
        let coefficients = inputs.bind(self.coefficients);
        let mut z = vec![[0.; WIDTH]; self.rows];
        let mut x = vec![
            [0.; WIDTH];
            if self.gather.is_some_and(|g| g.rhs.is_some()) {
                self.rows
            } else {
                0
            }
        ];
        let mut regs = vec![[0.; WIDTH]; self.setup.len() + 1];
        let mut second = regs.clone();
        let mut strips = 0;
        for j in (cols.clone()).step_by(WIDTH) {
            let width = WIDTH.min(cols.end - j);
            for (i, row) in z.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate().take(width) {
                    *v = dst.get(i, j + c);
                    if let Some(a) = self.scale {
                        *v *= a
                    }
                    if self.scale.is_some() && v.is_nan() {
                        return None;
                    }
                    if let Some(input) = self.gather.and_then(|g| g.rhs) {
                        x[i][c] = inputs.bind(input).get(i, j + c)
                    }
                }
            }
            let pair = width == WIDTH
                && !self.guard
                && self.before != self.reverse
                && self.scatter.is_some()
                && self.gather.is_some_and(|g| g.rhs.is_some());
            for p in (0..self.rows).step_by(if pair { 2 } else { 1 }) {
                let k = if self.reverse { self.rows - 1 - p } else { p };
                // A pivot is a condition before it is an operand. Its
                // value may be overwritten by the first active statement.
                if self.guard && z[k][..width].iter().any(|x| x.is_nan()) {
                    return None;
                }
                regs[0] = z[k];
                let active = std::array::from_fn(|c| c < width && (!self.guard || z[k][c] != 0.));
                if !active.iter().any(|&a| a) {
                    continue;
                }
                self.eval(inputs, &mut regs, 0..self.split, k, j..j + width, &active)?;
                let range = self.range(k);
                if pair && p + 1 < self.rows {
                    let next = if self.reverse { k - 1 } else { k + 1 };
                    second[0] = z[next];
                    self.eval(
                        inputs,
                        &mut second,
                        0..self.split,
                        next,
                        j..j + width,
                        &active,
                    )?;
                    let mut rows = SharedRows {
                        a: coefficients,
                        z: &mut z,
                        x: &x,
                        pivots: [k, next],
                    };
                    let regs_pair = [&mut regs[..], &mut second[..]];
                    if self.fuse {
                        self.shared::<true>(&mut rows, regs_pair);
                    } else {
                        self.shared::<false>(&mut rows, regs_pair);
                    }
                    let sum = self.gather?.sum;
                    for (index, r) in [(k, &mut regs), (next, &mut second)] {
                        if r[sum].iter().any(|v| v.is_nan()) {
                            return None;
                        }
                        self.eval(
                            inputs,
                            r,
                            self.split..self.setup.len(),
                            index,
                            j..j + width,
                            &active,
                        )?;
                        z[index] = r[self.output];
                    }
                    // The second scatter touches the first pivot after
                    // the latter has published its completed value.
                    let sc = self.scatter?;
                    let a = coefficients.get(k, next);
                    let a = if sc.subtract { -a } else { a };
                    for (v, &b) in z[k].iter_mut().zip(&second[sc.factor]) {
                        *v = if self.fuse {
                            a.mul_add(b, *v)
                        } else {
                            *v + a * b
                        };
                    }
                    elements += ((2 * range.len() + 1) * WIDTH) as u64;
                    strips += 1 + u64::from(!range.is_empty());
                    continue;
                }
                if !range.is_empty() {
                    let full = active.iter().all(|&a| a);
                    match (self.fuse, full) {
                        (true, true) => {
                            self.apply::<true, true>(coefficients, &mut regs, &mut z, &x, k, active)
                        }
                        (true, false) => self.apply::<true, false>(
                            coefficients,
                            &mut regs,
                            &mut z,
                            &x,
                            k,
                            active,
                        ),
                        (false, true) => self.apply::<false, true>(
                            coefficients,
                            &mut regs,
                            &mut z,
                            &x,
                            k,
                            active,
                        ),
                        (false, false) => self.apply::<false, false>(
                            coefficients,
                            &mut regs,
                            &mut z,
                            &x,
                            k,
                            active,
                        ),
                    }
                    elements += (active.iter().filter(|a| **a).count() * range.len()) as u64;
                    if let Some(g) = self.gather
                        && regs[g.sum]
                            .iter()
                            .zip(active)
                            .any(|(x, on)| on && x.is_nan())
                    {
                        return None;
                    }
                    strips += 1;
                }
                self.eval(
                    inputs,
                    &mut regs,
                    self.split..self.setup.len(),
                    k,
                    j..j + width,
                    &active,
                )?;
                for (c, &on) in active.iter().enumerate() {
                    if on {
                        z[k][c] = regs[self.output][c]
                    }
                }
            }
            for (i, row) in z.iter().enumerate() {
                for (c, &value) in row.iter().enumerate().take(width) {
                    if value.is_nan() {
                        return None;
                    }
                    // SAFETY: the strip lies inside the checked rectangle
                    // and this worker has sole access to these columns.
                    unsafe { dst.at(i, j + c).write(value) }
                }
            }
        }
        Some((strips, elements))
    }

    // The two scatters run in pivot order. The gathers use a separate
    // read-only stream. Its extra diagonal neighbour belongs to the
    // beginning or end of the second reduction, depending on direction.
    fn shared<const FUSE: bool>(&self, rows: &mut SharedRows, [first, second]: [&mut [Lanes]; 2]) {
        let [k, next] = rows.pivots;
        let g = self.gather.unwrap();
        let s = self.scatter.unwrap();
        let factor = |v: Lanes| v.map(|b| if s.subtract { -b } else { b });
        let [a, b] = [factor(first[s.factor]), factor(second[s.factor])];
        let [mut u, mut v] = [first[g.sum], second[g.sum]];
        let add = |c: f64, l: f64, r: f64| if FUSE { l.mul_add(r, c) } else { c + l * r };
        let gather = |sum: &mut Lanes, x: &Lanes, value: f64| {
            let value = if g.subtract { -value } else { value };
            for c in 0..WIDTH {
                sum[c] = add(sum[c], value, x[c]);
            }
        };
        let extra = rows.a.get(k, next);
        if !self.before {
            gather(&mut v, &rows.x[k], extra)
        }
        for i in self.range(k) {
            let l = rows.a.get(i, k);
            let r = rows.a.get(i, next);
            let x = &rows.x[i];
            gather(&mut u, x, l);
            gather(&mut v, x, r);
            let row = &mut rows.z[i];
            for c in 0..WIDTH {
                row[c] = add(add(row[c], a[c], l), b[c], r);
            }
        }
        if self.before {
            gather(&mut v, &rows.x[k], extra)
        }
        first[g.sum] = u;
        second[g.sum] = v;
    }

    fn apply<const FUSE: bool, const FULL: bool>(
        &self,
        coefficients: Matrix,
        regs: &mut [Lanes],
        z: &mut [Lanes],
        x: &[Lanes],
        k: usize,
        active: [bool; WIDTH],
    ) {
        let mut sum = self.gather.map_or([0.; WIDTH], |g| regs[g.sum]);
        let v = self.scatter.map_or([0.; WIDTH], |s| {
            regs[s.factor].map(|u| if s.subtract { -u } else { u })
        });
        let add = |a: f64, b: f64, c: f64| if FUSE { a.mul_add(b, c) } else { c + a * b };
        for i in self.range(k) {
            let a = coefficients.get(i, k);
            let row = &mut z[i];
            if let Some(g) = self.gather {
                let u = if g.rhs.is_some() { x[i] } else { *row };
                let a = if g.subtract { -a } else { a };
                for c in 0..WIDTH {
                    if FULL || active[c] {
                        sum[c] = add(a, u[c], sum[c])
                    }
                }
            }
            if self.scatter.is_some() {
                for c in 0..WIDTH {
                    if FULL || active[c] {
                        row[c] = add(v[c], a, row[c])
                    }
                }
            }
        }
        if let Some(g) = self.gather {
            regs[g.sum] = sum
        }
    }
}

use crate::ir::region::sweep::{Columns, Scale, ScaleStep};

impl Scale {
    fn value(self, inputs: &Buffers, j: usize) -> Option<f64> {
        let a = match self {
            Self::Constant(a) => a,
            Self::Diagonal(a, m, op) => {
                let v = inputs.bind(m).get(j, j);
                match op {
                    Op::Mul => a * v,
                    Op::Div => a / v,
                    Op::Add => a + v,
                    Op::Sub => a - v,
                    _ => unreachable!(),
                }
            }
        };
        (!a.is_nan()).then_some(a)
    }
}

impl Columns {
    fn pivot(&self, p: usize) -> (usize, Range<usize>) {
        let j = if self.reverse { self.pivots - 1 - p } else { p };
        (
            j,
            if self.before {
                0..j
            } else {
                j + 1..self.pivots
            },
        )
    }

    pub(super) fn suffix(&self, inputs: &Buffers) -> Option<usize> {
        let coeff = inputs.bind(self.coefficients);
        let mut budget = SEARCH_LIMIT;
        // Each conditional scale may read a distinct promise in its loop
        // bounds. Retain its last active pivot even if all later scales
        // equal one. An always-skipped scale needs no such read.
        let mut stop = self.pivots - 1;
        for step in self
            .start
            .iter()
            .chain(&self.finish)
            .filter(|s| s.conditional)
        {
            for p in (0..self.pivots).rev() {
                budget = budget.checked_sub(1)?;
                let (j, _) = self.pivot(p);
                if step.factor.value(inputs, j)? != 1. {
                    stop = stop.min(p);
                    break;
                }
            }
        }
        for p in (1..self.pivots).rev() {
            let (j, range) = self.pivot(p);
            for k in range {
                budget = budget.checked_sub(1)?;
                if coeff.get(k, j) != 0. {
                    return Some(stop.min(p));
                }
            }
        }
        None
    }

    pub(super) fn run(
        &self,
        inputs: &Buffers,
        rows: Range<usize>,
        stop: usize,
    ) -> Option<(u64, u64)> {
        const N: usize = 32;
        let dst = inputs.bind(self.dst);
        let coeff = inputs.bind(self.coefficients);
        let mut z = vec![[0.; N]; self.pivots];
        let mut elements = 0;
        let mut strips = 0;
        for first in (rows.clone()).step_by(N) {
            let width = N.min(rows.end - first);
            for (j, col) in z.iter_mut().enumerate() {
                // SAFETY: every column spans this job's checked rows.
                unsafe { std::ptr::copy_nonoverlapping(dst.at(first, j), col.as_mut_ptr(), width) }
            }
            for p in 0..stop {
                let (j, range) = self.pivot(p);
                let mut pivot = z[j];
                let scale = |values: &mut [f64; N], steps: &[ScaleStep]| {
                    for step in steps {
                        let a = step.factor.value(inputs, j)?;
                        if step.conditional && a == 1. {
                            continue;
                        }
                        for x in &mut *values {
                            *x *= a
                        }
                    }
                    Some(())
                };
                scale(&mut pivot, &self.start)?;
                for k in range {
                    let mut a = coeff.get(k, j);
                    if a == 0. {
                        continue;
                    }
                    if let Some(s) = self.scale {
                        a *= s
                    }
                    if self.subtract {
                        a = -a
                    }
                    let (to, from) = if self.scatter {
                        (&mut z[k], &pivot)
                    } else {
                        (&mut pivot, &z[k])
                    };
                    if self.fuse {
                        for r in 0..N {
                            to[r] = a.mul_add(from[r], to[r])
                        }
                    } else {
                        for r in 0..N {
                            to[r] += a * from[r]
                        }
                    }
                    elements += width as u64;
                }
                scale(&mut pivot, &self.finish)?;
                z[j] = pivot;
                strips += 1;
            }
            for (j, col) in z.iter().enumerate() {
                if col[..width].iter().any(|v| v.is_nan()) {
                    return None;
                }
                // SAFETY: this job owns the same row slice in every column.
                unsafe { std::ptr::copy_nonoverlapping(col.as_ptr(), dst.at(first, j), width) }
            }
        }
        Some((strips, elements))
    }
}
