use super::*;
use crate::ir::region::sweep::{Gather, Sweep, Value};
const WIDTH: usize = 8;
type Lanes = [f64; WIDTH];

// Three independent gathers and three factors use 24 paired
// registers on AArch64. Leave the rest for streaming inputs.
const GROUP: usize = 3;
type Block = [Lanes; GROUP];

struct SharedRows<'a> {
    a: Matrix,
    z: &'a mut [Lanes],
    x: &'a [Lanes],
    pivots: [usize; GROUP],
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
        let mut registers = vec![vec![[0.; WIDTH]; self.setup.len() + 1]; GROUP];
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
            // A scatter to future pivots must publish each diagonal update
            // before preparing the next pivot. A gather from solved rows
            // can share a prefix, but never move a suffix before the diagonal.
            let independent = self.before != self.reverse;
            let group = self.gather.is_none()
                || (!self.guard
                    && (self.scatter.is_none() || independent)
                    && (self.before
                        || !self.reverse
                        || self.gather.is_some_and(|g| g.rhs.is_some())));
            let mut p = 0;
            while p < self.rows {
                let pivot = |n| if self.reverse { self.rows - 1 - n } else { n };
                let count = if group && p + GROUP <= self.rows {
                    GROUP
                } else {
                    1
                };
                let pivots = std::array::from_fn(|i| pivot(p + i.min(count - 1)));
                p += count;
                let low = pivots[0].min(pivots[count - 1]);
                let high = pivots[0].max(pivots[count - 1]) + 1;
                let outside = if count == 1 {
                    0..0
                } else if self.before {
                    0..low
                } else {
                    high..self.rows
                };
                let mut block = SharedRows {
                    a: coefficients,
                    z: &mut z,
                    x: &x,
                    pivots,
                };
                let mut active = [[false; WIDTH]; GROUP];
                let mut factors = [[0.; WIDTH]; GROUP];
                let mut sums = [[0.; WIDTH]; GROUP];
                // Scatter-only groups can complete their diagonal immediately.
                // With a gather, prepare all seeds before the shared traversal.
                for (r, regs) in registers.iter_mut().enumerate().take(count) {
                    let k = pivots[r];
                    if self.guard && block.z[k][..width].iter().any(|x| x.is_nan()) {
                        return None;
                    }
                    regs[0] = block.z[k];
                    active[r] =
                        std::array::from_fn(|c| c < width && (!self.guard || block.z[k][c] != 0.));
                    let lanes = active[r].iter().filter(|&&v| v).count();
                    if lanes == 0 {
                        continue;
                    }
                    let range = self.range(k);
                    elements += (lanes * range.len()) as u64;
                    strips += u64::from(!range.is_empty());
                    self.eval(inputs, regs, 0..self.split, k, j..j + width, &active[r])?;
                    if let Some(s) = self.scatter {
                        factors[r] = regs[s.factor].map(|v| if s.subtract { -v } else { v });
                    }
                    let local = if count == 1 {
                        range
                    } else if self.before {
                        low..k
                    } else {
                        k + 1..high
                    };
                    if let Some(g) = self.gather {
                        sums[r] = regs[g.sum];
                        // Local rows precede the shared suffix. Any scatter
                        // to these rows waits until their pivots are complete.
                        if !self.before && count > 1 {
                            self.local(&mut block, r, local, Some(&mut sums[r]), None, active[r]);
                        }
                    } else {
                        self.local(&mut block, r, local, None, Some(factors[r]), active[r]);
                        self.finish(inputs, regs, k, j..j + width, &active[r], &mut block.z[k])?;
                    }
                }
                if !outside.is_empty() {
                    // Ignore unused lanes in a short strip. A genuine hole
                    // must preserve the previous value even for -0 and NaN.
                    let dense =
                        !self.guard || active.iter().all(|a| a[..width].iter().all(|&on| on));
                    if dense {
                        if self.fuse {
                            block.run::<true>(self, outside, &mut sums, &factors);
                        } else {
                            block.run::<false>(self, outside, &mut sums, &factors);
                        }
                    } else {
                        // Guarded groups contain only scatters. The pivots
                        // already contain every update from this group.
                        for r in 0..GROUP {
                            if active[r].iter().any(|&on| on) {
                                self.local(
                                    &mut block,
                                    r,
                                    outside.clone(),
                                    None,
                                    Some(factors[r]),
                                    active[r],
                                );
                            }
                        }
                    }
                }
                if let Some(g) = self.gather {
                    for (r, regs) in registers.iter_mut().enumerate().take(count) {
                        if !active[r].iter().any(|&on| on) {
                            continue;
                        }
                        let k = pivots[r];
                        let local = if count == 1 {
                            self.range(k)
                        } else if self.before {
                            low..k
                        } else {
                            k + 1..high
                        };
                        if count == 1 && self.scatter.is_none() {
                            // A dependency between pivots still permits SIMD
                            // across independent right-hand sides. Only the
                            // active lanes are checked and committed below.
                            let one = std::array::from_mut(&mut sums[r]);
                            if self.fuse {
                                block.gather::<true, 1>(g, local, one);
                            } else {
                                block.gather::<false, 1>(g, local, one);
                            }
                        } else if count == 1 || self.before || self.scatter.is_some() {
                            let sum = if count == 1 || self.before {
                                Some(&mut sums[r])
                            } else {
                                None
                            };
                            self.local(
                                &mut block,
                                r,
                                local,
                                sum,
                                self.scatter.map(|_| factors[r]),
                                active[r],
                            );
                        }
                        regs[g.sum] = sums[r];
                        if regs[g.sum]
                            .iter()
                            .zip(active[r])
                            .any(|(x, on)| on && x.is_nan())
                        {
                            return None;
                        }
                        self.finish(inputs, regs, k, j..j + width, &active[r], &mut block.z[k])?;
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

    fn finish(
        &self,
        inputs: &Buffers,
        regs: &mut [Lanes],
        k: usize,
        columns: Range<usize>,
        active: &[bool; WIDTH],
        row: &mut Lanes,
    ) -> Option<()> {
        self.eval(
            inputs,
            regs,
            self.split..self.setup.len(),
            k,
            columns,
            active,
        )?;
        for (c, &on) in active.iter().enumerate() {
            if on {
                row[c] = regs[self.output][c]
            }
        }
        Some(())
    }

    fn local(
        &self,
        block: &mut SharedRows,
        r: usize,
        range: Range<usize>,
        mut sum: Option<&mut Lanes>,
        factor: Option<Lanes>,
        active: [bool; WIDTH],
    ) {
        let add = |a: f64, b: f64, c: f64| {
            if self.fuse {
                a.mul_add(b, c)
            } else {
                c + a * b
            }
        };
        for i in range {
            let coeff = block.a.get(i, block.pivots[r]);
            let row = &mut block.z[i];
            if let Some(s) = sum.as_deref_mut() {
                let g = self.gather.unwrap();
                let values = if g.rhs.is_some() { block.x[i] } else { *row };
                let a = if g.subtract { -coeff } else { coeff };
                for c in 0..WIDTH {
                    if active[c] {
                        s[c] = add(a, values[c], s[c]);
                    }
                }
            }
            if let Some(v) = factor {
                for c in 0..WIDTH {
                    if active[c] {
                        row[c] = add(coeff, v[c], row[c]);
                    }
                }
            }
        }
    }
}

impl SharedRows<'_> {
    fn run<const FUSE: bool>(
        &mut self,
        sweep: &Sweep,
        range: Range<usize>,
        sums: &mut Block,
        factors: &Block,
    ) {
        let Some(g) = sweep.gather else {
            return self.scatter::<FUSE, false, false>(range, sums, factors);
        };
        if sweep.scatter.is_some() {
            if g.subtract {
                self.scatter::<FUSE, true, true>(range, sums, factors);
            } else {
                self.scatter::<FUSE, true, false>(range, sums, factors);
            }
        } else {
            self.gather::<FUSE, GROUP>(g, range, sums)
        }
    }

    fn gather<const FUSE: bool, const N: usize>(
        &self,
        g: Gather,
        range: Range<usize>,
        sums: &mut [Lanes; N],
    ) {
        let src = if g.rhs.is_some() { self.x } else { &*self.z };
        let mut acc = *sums;
        for (n, values) in src[range.clone()].iter().enumerate() {
            for (sum, &k) in acc.iter_mut().zip(&self.pivots) {
                let a = self.a.get(range.start + n, k);
                let a = if g.subtract { -a } else { a };
                for (s, &x) in sum.iter_mut().zip(values) {
                    *s = if FUSE { a.mul_add(x, *s) } else { *s + a * x };
                }
            }
        }
        *sums = acc;
    }

    #[inline(never)]
    fn scatter<const FUSE: bool, const GATHER: bool, const SUB: bool>(
        &mut self,
        range: Range<usize>,
        sums: &mut Block,
        factors: &Block,
    ) {
        let add = |a: f64, b: f64, c: f64| if FUSE { a.mul_add(b, c) } else { c + a * b };
        let mut acc = *sums;
        let factors = *factors;
        let rows = &mut self.z[range.clone()];
        // Prove both spans before the loop. Paired gathers always use
        // a separate, read-only input, so each row is loaded just once.
        let input = if GATHER { &self.x[range.clone()] } else { &[] };
        let base = self.pivots;
        for (n, row) in rows.iter_mut().enumerate() {
            let coeff = base.map(|k| self.a.get(range.start + n, k));
            if GATHER {
                let values = input[n];
                for r in 0..GROUP {
                    let a = if SUB { -coeff[r] } else { coeff[r] };
                    for (s, &x) in acc[r].iter_mut().zip(&values) {
                        *s = add(a, x, *s);
                    }
                }
            }
            let mut out = *row;
            for r in 0..GROUP {
                for (v, &b) in out.iter_mut().zip(&factors[r]) {
                    *v = add(coeff[r], b, *v);
                }
            }
            *row = out;
        }
        if GATHER {
            *sums = acc;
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
