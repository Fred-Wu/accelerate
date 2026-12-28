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

    // If every first predicate is true, even a short-circuit OR cannot
    // mask a term. A zero or missing first operand needs the ordered checks.
    fn dense(
        self,
        inputs: &Buffers,
        axis: crate::ir::region::Axis,
        passes: Range<usize>,
        cols: [usize; COLS],
    ) -> bool {
        match self {
            Self::All => true,
            Self::Nonzero(m, _) => {
                let a = inputs.bind(m);
                passes.into_iter().all(|p| {
                    let k = axis.at(p);
                    cols.into_iter().all(|col| {
                        let v = a.get(k, col);
                        !v.is_nan() && v != 0.
                    })
                })
            }
            Self::Split(_) => {
                let a = axis.at(passes.start);
                let b = axis.at(passes.end - 1);
                cols.into_iter().all(|j| j < a.min(b) || j > a.max(b))
            }
        }
    }
}

impl Seed {
    fn get(self, inputs: &Buffers, z: Matrix, i: usize, j: usize, fuse: bool) -> f64 {
        match self {
            Self::Constant(n, _) => n,
            Self::Old(m, None) => inputs.bind(m).get(i, j),
            Self::Old(m, Some(b)) => b * inputs.bind(m).get(i, j),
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
    // A full strip and a scalar fringe share exactly the same arithmetic,
    // including the rounding points at the end of each reduction.
    fn get<const N: usize>(
        &self,
        value: impl Fn(Option<usize>) -> [f64; N],
        fuse: bool,
    ) -> [f64; N] {
        let (first, scale, _) = self.items[0];
        let initial = value(first);
        let mut result = scale.map_or(initial, |a| initial.map(|v| a * v));
        for (pos, &(id, factor, op)) in self.items.iter().enumerate().skip(1) {
            let x = value(id);
            let sub = op == Op::Sub;
            result = std::array::from_fn(|r| {
                let v = match (factor, scale) {
                    (Some(a), _) if fuse => (if sub { -a } else { a }).mul_add(x[r], result[r]),
                    (None, Some(a)) if fuse && pos == 1 => {
                        a.mul_add(initial[r], if sub { -x[r] } else { x[r] })
                    }
                    _ => {
                        let y = factor.map_or(x[r], |a| a * x[r]);
                        if sub { result[r] - y } else { result[r] + y }
                    }
                };
                if pos < self.integer_prefix {
                    checked(v)
                } else {
                    v
                }
            });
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

// All valid R integers are exactly representable. A result outside the
// domain (including NA) poisons the tile and triggers whole-loop recovery.
// Integer zero has no sign, including after multiplication by a negative.
fn checked(x: f64) -> f64 {
    if x.abs() <= i32::MAX as f64 {
        x + 0.
    } else {
        f64::NAN
    }
}

fn arithmetic<const UPDATE: u8, const TERM: u8, const INT: bool>(
    mut sums: Tile,
    x: &[Left],
    y: &[Right],
    term: Term,
) -> Tile {
    for (left, right) in x.iter().zip(y) {
        for (col, &v) in sums.iter_mut().zip(right) {
            for (s, &u) in col.iter_mut().zip(left) {
                let (a, b) = if term.swap { (v, u) } else { (u, v) };
                let y = binary::<TERM>(a, b);
                let next = binary::<UPDATE>(*s, if INT { checked(y) } else { y });
                *s = if INT && term.integer_sum {
                    checked(next)
                } else {
                    next
                };
            }
        }
    }
    sums
}

// An explicit scale on either input of a sum can contract. A coefficient
// previously assigned to a temporary has already rounded during packing.
fn scaled<const UPDATE: u8>(
    mut sums: Tile,
    x: &[Left],
    y: &[Right],
    (factor, on_left): (f64, bool),
    term: Term,
) -> Tile {
    let subtract = term.combine == Op::Sub;
    let first = on_left != term.swap;
    let a = if subtract && !first { -factor } else { factor };
    for (left, right) in x.iter().zip(y) {
        for (col, &v) in sums.iter_mut().zip(right) {
            for (s, &u) in col.iter_mut().zip(left) {
                let (x, y) = if on_left { (u, v) } else { (v, u) };
                let b = if subtract && first { -y } else { y };
                *s = binary::<UPDATE>(*s, a.mul_add(x, b));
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
        macro_rules! apply {
            ($u:literal, $op:literal) => {{
                if self.integer {
                    arithmetic::<$u, $op, true>(sums, x, y, self)
                } else {
                    arithmetic::<$u, $op, false>(sums, x, y, self)
                }
            }};
        }
        macro_rules! combine {
            ($u:literal) => {{
                if let Some(factor) = self.inline_scale {
                    return scaled::<$u>(sums, x, y, factor, self);
                }
                match self.combine {
                    Op::Add => apply!($u, 0),
                    Op::Sub => apply!($u, 1),
                    Op::Mul => apply!($u, 2),
                    Op::Div => apply!($u, 3),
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
    pub(super) fn suffix(&self, inputs: &Buffers) -> Option<usize> {
        let mut stop = self.columns.len - 1;
        if let Mask::Nonzero(..) = self.mask {
            let mut budget = SEARCH_LIMIT;
            while stop > 0 {
                let mut found = false;
                for p in 0..self.passes.len {
                    budget = budget.checked_sub(1)?;
                    if self
                        .mask
                        .active(inputs, self.passes.at(p), self.columns.at(stop))?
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

    fn active(&self, i: usize, j: usize) -> bool {
        match self.shape {
            Shape::All => true,
            Shape::Upper => i <= j,
            Shape::Lower => i >= j,
        }
    }

    fn left_views(&self, inputs: &Buffers) -> Vec<Matrix> {
        self.terms.iter().map(|t| inputs.bind(t.x)).collect()
    }

    fn pack_strip(
        &self,
        left: &[Matrix],
        i: usize,
        height: usize,
        passes: Range<usize>,
        a: &mut [Left],
    ) {
        let start_row = self.rows.at(i);
        let steps = self.terms.len() / self.seed.len();
        for (chain, part) in a.chunks_exact_mut(passes.len() * steps).enumerate() {
            for s in 0..steps {
                let x = left[chain * steps + s];
                let scale = self.terms[chain * steps + s].left_scale;
                let rows = part.iter_mut().skip(s).step_by(steps).zip(passes.clone());
                if height == ROWS && self.rows.step == 1 && x.row == 1 && !x.narrow {
                    for (row, p) in rows {
                        // SAFETY: this full unit-stride strip is inside the checked axis.
                        *row = unsafe { x.at(start_row, self.passes.at(p)).cast::<Left>().read() };
                        if let Some(a) = scale {
                            *row = row.map(|v| v * a);
                        }
                    }
                } else {
                    for (row, p) in rows {
                        let k = self.passes.at(p);
                        for (r, v) in row.iter_mut().enumerate().take(height) {
                            *v = x.get(self.rows.at(i + r), k);
                            if let Some(a) = scale {
                                *v *= a;
                            }
                        }
                    }
                }
            }
        }
    }

    // Reuse the same read-only strips across column jobs. The panel
    // belongs to this row interval and is discarded before the next.
    pub(super) fn shared_left(
        &self,
        inputs: &Buffers,
        rows: Range<usize>,
        multiple_batches: bool,
    ) -> Option<Arc<Vec<Left>>> {
        let size = self.passes.len.checked_mul(self.terms.len())?;
        let total = rows.len().div_ceil(ROWS).checked_mul(size)?;
        if total > crate::jit::hardware::HOST.packed_cells / ROWS {
            return None;
        }
        // A single batch can load a contiguous double strip directly
        // in each worker. Avoid a serial copy before dispatching it.
        if !multiple_batches
            && let [t] = self.terms.as_slice()
            && self.rows.step == 1
            && t.left_scale.is_none()
            && !t.x.transposed
            && !inputs.bind(t.x).narrow
        {
            return None;
        }
        let left = self.left_views(inputs);
        let mut a = vec![[0.; ROWS]; total];
        for (strip, i) in a.chunks_exact_mut(size).zip(rows.clone().step_by(ROWS)) {
            self.pack_strip(&left, i, ROWS.min(rows.end - i), 0..self.passes.len, strip);
        }
        Some(Arc::new(a))
    }

    pub(super) fn run(
        &self,
        inputs: &Buffers,
        rows: Range<usize>,
        cols: Range<usize>,
        panel: Option<&[Left]>,
    ) -> Option<(u64, u64)> {
        let chains = self.seed.len();
        let steps = self.terms.len() / chains;
        let host = &crate::jit::hardware::HOST;
        let (width, depth) = crate::ir::cost::panel_shape(
            self.terms.len(),
            self.passes.len,
            host.depth as usize,
            cols.len(),
            host.packed_cells,
            ROWS,
            COLS,
        );
        let outputs = self
            .outputs
            .iter()
            .map(|o| (inputs.bind(o.dst), o))
            .collect::<Vec<_>>();
        let dst = outputs[0].0;
        let (left, mut a) = if panel.is_some() {
            (Vec::new(), Vec::new())
        } else {
            (
                self.left_views(inputs),
                vec![[0.; ROWS]; depth * self.terms.len()],
            )
        };
        let mut b = Vec::with_capacity(width / COLS * depth * self.terms.len());
        let mut holes = Vec::new();
        let mut offsets = Vec::new();
        let mut tiles = 0;
        let mut elements = 0;
        let mut sums = vec![[[0.; ROWS]; COLS]; chains];
        let mut partial = Vec::new();
        let wide = outputs.iter().all(|(m, _)| !m.narrow && m.row == 1);
        let seed = self
            .seed
            .iter()
            .map(|s| match *s {
                Seed::Old(m, b) => Some((inputs.bind(m), b)),
                _ => None,
            })
            .collect::<Vec<_>>();
        for start in (cols.clone()).step_by(width) {
            let end = (start + width).min(cols.end);
            let groups = (end - start).div_ceil(COLS);
            let first = self.columns.at(start);
            let last = self.columns.at(end - 1);
            let top = if self.shape == Shape::Lower {
                first.min(last)
            } else {
                0
            };
            let bottom = if self.shape == Shape::Upper {
                first.max(last) + 1
            } else {
                self.rows.len
            };
            // A shared strip starts on the row block's grid. On a lower
            // triangle, the first strip can include inactive leading rows.
            let top = if panel.is_some() {
                rows.start + top.saturating_sub(rows.start) / ROWS * ROWS
            } else {
                top.max(rows.start)
            };
            let bottom = bottom.min(rows.end);
            if top >= bottom {
                continue;
            }
            // Deep traversals carry one tile per active group across
            // cache blocks. No extra output or rounding is introduced.
            if self.passes.len > depth {
                partial.resize(
                    (bottom - top).div_ceil(ROWS) * groups * chains,
                    [[0.; ROWS]; COLS],
                );
            }
            for from in (0..self.passes.len).step_by(depth) {
                let to = (from + depth).min(self.passes.len);
                let len = (to - from) * steps;
                b.clear();
                holes.clear();
                offsets.clear();
                for j in (start..end).step_by(COLS) {
                    let take = COLS.min(end - j);
                    for chain in 0..chains {
                        offsets.push(holes.len());
                        let extent = |col: usize| match self.shape {
                            Shape::All => bottom - top,
                            Shape::Upper => (col + 1).min(bottom).saturating_sub(top),
                            Shape::Lower => bottom.saturating_sub(col.max(top)),
                        };
                        // Resolve each view once per strip and interleave
                        // successive terms in the original update order.
                        if take == COLS {
                            let cols = std::array::from_fn(|c| self.columns.at(j + c));
                            if self.mask.dense(inputs, self.passes, from..to, cols) {
                                let first = b.len();
                                b.resize(first + len, [0.; COLS]);
                                for s in 0..steps {
                                    let t = self.terms[chain * steps + s];
                                    let y = inputs.bind(t.y);
                                    let views = cols.map(|col| match self.mask {
                                        Mask::Split(other) if self.passes.at(from) > col => {
                                            inputs.bind(other)
                                        }
                                        _ => y,
                                    });
                                    let scale = t.scale.unwrap_or(1.);
                                    let scale = if t.ordinary() && t.update == Op::Sub {
                                        -scale
                                    } else {
                                        scale
                                    };
                                    for (right, p) in
                                        b[first + s..].iter_mut().step_by(steps).zip(from..to)
                                    {
                                        let k = self.passes.at(p);
                                        *right = std::array::from_fn(|c| {
                                            views[c].get(k, cols[c]) * scale
                                        });
                                    }
                                }
                                elements += (cols.map(extent).iter().sum::<usize>() * len) as u64;
                                continue;
                            }
                        }
                        for p in from..to {
                            let k = self.passes.at(p);
                            let mut mask = 0u8;
                            for c in 0..take {
                                let col = self.columns.at(j + c);
                                if self.mask.active(inputs, k, col)? {
                                    mask |= 1 << c;
                                    elements += (extent(col) * steps) as u64
                                }
                            }
                            for s in 0..steps {
                                let t = self.terms[chain * steps + s];
                                if mask != (1 << take) - 1 {
                                    holes.push(((p - from) * steps + s, mask))
                                }
                                let mut right = [0.; COLS];
                                for (c, v) in right.iter_mut().enumerate().take(take) {
                                    if mask & (1 << c) == 0 {
                                        continue;
                                    }
                                    let col = self.columns.at(j + c);
                                    let y = match self.mask {
                                        Mask::Split(other) if k > col => other,
                                        _ => t.y,
                                    };
                                    *v = inputs.bind(y).get(k, col);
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
                for (block, i) in (top..bottom).step_by(ROWS).enumerate() {
                    let height = ROWS.min(bottom - i);
                    let start_row = self.rows.at(i);
                    let (a, stride, offset) = if let Some(panel) = panel {
                        let stride = self.passes.len * steps;
                        let base = (i - rows.start) / ROWS * chains * stride;
                        (&panel[base..], stride, from * steps)
                    } else {
                        self.pack_strip(&left, i, height, from..to, &mut a[..chains * len]);
                        (&a[..], len, 0)
                    };
                    for (g, j) in (start..end).step_by(COLS).enumerate() {
                        let take = COLS.min(end - j);
                        let lo = self.columns.at(j);
                        let hi = self.columns.at(j + take - 1);
                        if (self.shape == Shape::Upper && i > lo.max(hi))
                            || (self.shape == Shape::Lower && i + height <= lo.min(hi))
                        {
                            continue;
                        }
                        let full = height == ROWS
                            && self.rows.step == 1
                            && match self.shape {
                                Shape::All => true,
                                Shape::Upper => start_row + ROWS <= lo.min(hi) + 1,
                                Shape::Lower => start_row >= lo.max(hi),
                            };
                        let base = (block * groups + g) * chains;
                        for (chain, tile) in sums.iter_mut().enumerate() {
                            if from != 0 {
                                *tile = partial[base + chain];
                            } else if let Seed::Constant(n, _) = self.seed[chain] {
                                *tile = [[n; ROWS]; COLS];
                            } else if full
                                && let Some((m, scale)) = seed[chain]
                                && m.row == 1
                                && !m.narrow
                            {
                                for (c, column) in tile.iter_mut().enumerate().take(take) {
                                    let j = self.columns.at(j + c);
                                    // SAFETY: the entire contiguous column belongs to the checked tile.
                                    *column = unsafe { m.at(start_row, j).cast::<Left>().read() };
                                    if let Some(a) = scale {
                                        *column = column.map(|v| a * v)
                                    }
                                }
                            } else {
                                for (c, col) in tile.iter_mut().enumerate().take(take) {
                                    let j = self.columns.at(j + c);
                                    for (r, v) in col.iter_mut().enumerate().take(height) {
                                        let i = self.rows.at(i + r);
                                        if self.active(i, j) {
                                            *v = self.seed[chain].get(inputs, dst, i, j, self.fuse);
                                        }
                                    }
                                }
                            }
                            let pos = g * chains + chain;
                            *tile = masked(
                                self.terms[chain * steps],
                                self.fuse,
                                *tile,
                                &a[chain * stride + offset..][..len],
                                &b[pos * len..(pos + 1) * len],
                                &holes[offsets[pos]..offsets[pos + 1]],
                            );
                            if to < self.passes.len {
                                partial[base + chain] = *tile;
                            }
                            tiles += 1;
                        }
                        if to < self.passes.len {
                            continue;
                        }
                        if full && wide {
                            for (c, j) in (j..j + take).enumerate() {
                                let col = self.columns.at(j);
                                for (dst, out) in &outputs {
                                    let ptr = dst.at(start_row, col).cast::<Left>();
                                    // SAFETY: all rows of this contiguous double
                                    // column belong to this job's checked tile.
                                    let column = out.get(
                                        |id| match id {
                                            Some(id) => sums[id][c],
                                            None => unsafe { ptr.read() },
                                        },
                                        self.fuse,
                                    );
                                    if column.iter().any(|x| x.is_nan()) {
                                        return None;
                                    }
                                    // SAFETY: same private range as the optional read.
                                    unsafe { ptr.write(column) };
                                }
                            }
                            continue;
                        }
                        for (c, j) in (j..j + take).enumerate() {
                            let col = self.columns.at(j);
                            for (r, i) in (i..i + height).enumerate() {
                                let row = self.rows.at(i);
                                if !self.active(row, col) {
                                    continue;
                                }
                                for (dst, out) in &outputs {
                                    let [result] = out.get(
                                        |id| {
                                            [id.map_or_else(
                                                || dst.get(row, col),
                                                |id| sums[id][c][r],
                                            )]
                                        },
                                        self.fuse,
                                    );
                                    if result.is_nan() {
                                        return None;
                                    }
                                    // SAFETY: each writable R binding has a separate private
                                    // buffer. The checked column axis has nonzero stride.
                                    unsafe {
                                        if dst.narrow {
                                            (dst.base as *mut i32)
                                                .wrapping_add(row * dst.row + col * dst.col)
                                                .write(result as i32)
                                        } else {
                                            dst.at(row, col).write(result)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Some((tiles, elements))
    }
}
