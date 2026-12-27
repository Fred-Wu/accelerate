use super::super::{COLS, ROWS, RegisterKernel};
use super::*;
use crate::ir::region::contraction::{Mask, Output, Product, Seed, Shape, Term};
impl Mask {
    fn active(self, inputs: &Buffers, k: usize, j: usize) -> Option<bool> {
        let test = |m: MatrixInput| {
            let v = inputs.bind(m).get(k, j);
            (!v.is_nan()).then_some(v != 0.)
        };
        Some(match self {
            Self::All => true,
            Self::Nonzero(a, b) => {
                test(a)?
                    || match b {
                        Some(b) => test(b)?,
                        None => false,
                    }
            }
            Self::Split(_) => k != j,
        })
    }
}

impl Seed {
    fn get(self, inputs: &Buffers, z: Matrix, i: usize, j: usize, fuse: bool) -> f64 {
        match self {
            Self::Constant(n) => n,
            Self::Old(None) => z.get(i, j),
            Self::Old(Some(b)) => b * z.get(i, j),
            Self::Element(x, y, a, b) => {
                let v = a * inputs.bind(y).get(j, j);
                let u = inputs.bind(x).get(i, j);
                match b {
                    None => v * u,
                    Some(b) if fuse => v.mul_add(u, b * z.get(i, j)),
                    Some(b) => b * z.get(i, j) + v * u,
                }
            }
        }
    }
}

impl Output {
    fn get(self, sums: [f64; 2], z: Matrix, i: usize, j: usize, fuse: bool) -> f64 {
        let value = |id: usize| if id == 2 { z.get(i, j) } else { sums[id] };
        let (first, scale) = self.items[0];
        let initial = value(first);
        let mut result = scale.map_or(initial, |a| a * initial);
        for (pos, &(id, factor)) in self.items[..self.len].iter().enumerate().skip(1) {
            let x = value(id);
            result = match (factor, scale) {
                (Some(a), _) if fuse => a.mul_add(x, result),
                (Some(a), _) => result + a * x,
                // Only the first sum can have an inline left product.
                (None, Some(a)) if fuse && pos == 1 => a.mul_add(initial, x),
                (None, _) => result + x,
            };
        }
        result
    }
}

type Tile = [[f64; ROWS]; COLS];
type Left = [f64; ROWS];
type Right = [f64; COLS];

#[inline(always)]
fn binary<const OP: u8>(x: f64, y: f64) -> f64 {
    match OP {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        _ => x / y,
    }
}

fn arithmetic<const UPDATE: u8, const TERM: u8>(
    mut sums: Tile,
    x: &[Left],
    y: &[Right],
    swap: bool,
) -> Tile {
    for (left, right) in x.iter().zip(y) {
        for (col, &v) in sums.iter_mut().zip(right) {
            for (s, &u) in col.iter_mut().zip(left) {
                let (a, b) = if swap { (v, u) } else { (u, v) };
                *s = binary::<UPDATE>(*s, binary::<TERM>(a, b));
            }
        }
    }
    sums
}

// An explicit scale in (x +/- a*y) can contract. A coefficient
// previously assigned to a temporary has already rounded during packing.
fn scaled<const UPDATE: u8>(
    mut sums: Tile,
    x: &[Left],
    y: &[Right],
    factor: f64,
    term: Term,
) -> Tile {
    let subtract = term.combine == Op::Sub;
    let a = if subtract && !term.swap {
        -factor
    } else {
        factor
    };
    for (left, right) in x.iter().zip(y) {
        for (col, &v) in sums.iter_mut().zip(right) {
            for (s, &u) in col.iter_mut().zip(left) {
                let b = if subtract && term.swap { -u } else { u };
                *s = binary::<UPDATE>(*s, a.mul_add(v, b));
            }
        }
    }
    sums
}

impl Term {
    fn reduce(self, fuse: bool, sums: Tile, x: &[Left], y: &[Right]) -> Tile {
        if self.ordinary() {
            let p = RegisterKernel { flags: 0 };
            return if fuse {
                p.kernel::<COLS, true>(sums, x, y)
            } else {
                p.kernel::<COLS, false>(sums, x, y)
            };
        }
        macro_rules! combine {
            ($u:literal) => {{
                if let Some(factor) = self.inline_scale {
                    return scaled::<$u>(sums, x, y, factor, self);
                }
                match self.combine {
                    Op::Add => arithmetic::<$u, 0>(sums, x, y, self.swap),
                    Op::Sub => arithmetic::<$u, 1>(sums, x, y, self.swap),
                    Op::Mul => arithmetic::<$u, 2>(sums, x, y, self.swap),
                    Op::Div => arithmetic::<$u, 3>(sums, x, y, self.swap),
                    _ => unreachable!(),
                }
            }};
        }
        match self.update {
            Op::Add => combine!(0),
            Op::Sub => combine!(1),
            Op::Mul => combine!(2),
            Op::Div => combine!(3),
            _ => unreachable!(),
        }
    }
}

// Dense stretches share the ordinary register kernel. On an exceptional
// pass, select the old register for each inactive column. Multiplying a
// zero coefficient would change signed zeros and propagate skipped NaNs.
fn masked(
    term: Term,
    fuse: bool,
    mut sums: Tile,
    x: &[Left],
    y: &[Right],
    holes: &[(usize, u8)],
) -> Tile {
    let mut from = 0;
    for &(p, mask) in holes {
        if p > from {
            sums = term.reduce(fuse, sums, &x[from..p], &y[from..p])
        }
        if mask != 0 {
            let next = term.reduce(fuse, sums, &x[p..=p], &y[p..=p]);
            for c in 0..COLS {
                if mask & (1 << c) != 0 {
                    sums[c] = next[c]
                }
            }
        }
        from = p + 1;
    }
    term.reduce(fuse, sums, &x[from..], &y[from..])
}

impl Product {
    pub(super) fn suffix(&self, inputs: &Buffers, cols: usize, reverse: bool) -> Option<usize> {
        let mut stop = cols - 1;
        if let Mask::Nonzero(..) = self.mask {
            // The suffix must contain a successful pass for every saved
            // factor and for the row counter, even with trailing zero columns.
            let mut budget = SEARCH_LIMIT;
            while stop > 0 {
                let mut found = false;
                for k in 0..self.depth {
                    budget = budget.checked_sub(1)?;
                    if self
                        .mask
                        .active(inputs, k, if reverse { cols - 1 - stop } else { stop })?
                    {
                        found = true;
                        break;
                    }
                }
                if found {
                    break;
                }
                stop -= 1;
            }
        }
        if matches!(self.mask, Mask::Split(_)) {
            stop -= 1
        }
        Some(stop)
    }
    pub(super) fn run(self, inputs: &Buffers, cols: Range<usize>) -> Option<(u64, u64)> {
        let mut elements = 0;
        let dst = inputs.bind(self.dst);
        let chains = if self.separate { self.count } else { 1 };
        let steps = self.count / chains;
        let len = self.depth * steps;
        let pass = |p| self.reverse_passes.map_or(p, |end| end - p - 1);
        let mut a = vec![[0.; ROWS]; len * chains];
        let mut tiles = 0;
        let mut b = Vec::new();
        let mut holes = Vec::new();
        let mut offsets = Vec::new();
        // Bound packed coefficient storage for deep or wide rectangles.
        let width = (32768 / (len * chains)).clamp(1, 16) * COLS;
        for start in (cols.clone()).step_by(width) {
            let end = (start + width).min(cols.end);
            b.clear();
            holes.clear();
            offsets.clear();
            for j in (start..end).step_by(COLS) {
                let take = COLS.min(end - j);
                for chain in 0..chains {
                    offsets.push(holes.len());
                    for p in 0..self.depth {
                        let k = pass(p);
                        let mut mask = 0u8;
                        for c in 0..take {
                            if self.mask.active(inputs, k, j + c)? {
                                mask |= 1 << c;
                                let height = match self.shape {
                                    Shape::All => self.rows - self.first_row,
                                    Shape::Upper => j + c + 1,
                                    Shape::Lower => self.rows - j - c,
                                };
                                elements += (height * steps) as u64
                            }
                        }
                        for s in 0..steps {
                            let t = self.terms[chain + s];
                            if mask != (1 << take) - 1 {
                                holes.push((p * steps + s, mask))
                            }
                            let mut right = [0.; COLS];
                            for (c, v) in right.iter_mut().enumerate().take(take) {
                                if mask & (1 << c) == 0 {
                                    continue;
                                }
                                let y = match self.mask {
                                    Mask::Split(other) if k > j + c => other,
                                    _ => t.y,
                                };
                                *v = inputs.bind(y).get(k, j + c);
                                if let Some(alpha) = t.scale {
                                    *v *= alpha
                                }
                                if t.ordinary() && t.update == Op::Sub {
                                    *v = -*v
                                }
                            }
                            b.push(right);
                        }
                    }
                }
            }
            offsets.push(holes.len());
            let top = if self.shape == Shape::Lower {
                start
            } else {
                self.first_row
            };
            let bottom = if self.shape == Shape::Upper {
                end
            } else {
                self.rows
            };
            for i in (top..bottom).step_by(ROWS) {
                let height = ROWS.min(bottom - i);
                for chain in 0..chains {
                    for p in 0..self.depth {
                        let k = pass(p);
                        for s in 0..steps {
                            let x = inputs.bind(self.terms[chain + s].x);
                            let row = &mut a[chain * len + p * steps + s];
                            if height == ROWS && x.row == 1 && !x.narrow {
                                // SAFETY: input() proved the whole strip.
                                *row = unsafe { x.at(i, k).cast::<Left>().read() };
                            } else {
                                for (r, v) in row.iter_mut().enumerate().take(height) {
                                    *v = x.get(i + r, k);
                                }
                            }
                        }
                    }
                }
                for (g, j) in (start..end).step_by(COLS).enumerate() {
                    let take = COLS.min(end - j);
                    if (self.shape == Shape::Upper && i >= j + take)
                        || (self.shape == Shape::Lower && i + height <= j)
                    {
                        continue;
                    }
                    let active = |r: usize, c: usize| match self.shape {
                        Shape::All => true,
                        Shape::Upper => i + r <= j + c,
                        Shape::Lower => i + r >= j + c,
                    };
                    let mut sums = [[[0.; ROWS]; COLS]; 2];
                    for (chain, tile) in sums.iter_mut().enumerate().take(chains) {
                        for (c, col) in tile.iter_mut().enumerate().take(take) {
                            for (r, v) in col.iter_mut().enumerate().take(height) {
                                if active(r, c) {
                                    *v = self.seed[chain].get(inputs, dst, i + r, j + c, self.fuse)
                                }
                            }
                        }
                        let pos = g * chains + chain;
                        *tile = masked(
                            self.terms[chain],
                            self.fuse,
                            *tile,
                            &a[chain * len..(chain + 1) * len],
                            &b[pos * len..(pos + 1) * len],
                            &holes[offsets[pos]..offsets[pos + 1]],
                        );
                        tiles += 1;
                    }
                    for c in 0..take {
                        for r in 0..height {
                            if !active(r, c) {
                                continue;
                            }
                            let pair = [sums[0][c][r], sums[1][c][r]];
                            let result = self.output.get(pair, dst, i + r, j + c, self.fuse);
                            if pair[0].is_nan() || pair[1].is_nan() || result.is_nan() {
                                return None;
                            }
                            // SAFETY: one job owns this column. The complete
                            // output rectangle was validated before execution.
                            unsafe { dst.at(i + r, j + c).write(result) }
                        }
                    }
                }
            }
        }
        Some((tiles, elements))
    }
}
