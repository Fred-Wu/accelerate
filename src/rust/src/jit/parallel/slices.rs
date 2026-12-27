//! Independent outer iterations may contain ordered work within a row
//! or column. Prove physical separation, local scalar definitions and a
//! finite bound on each job before handing any pointers to a worker.
use super::{Effects, Entry, Expr, Run, Sequence, Slot, Stmt, jobs, worker_expr};
use crate::ir::{Op, cost::prepared, same_index, split_shift, statements};
use std::sync::{Arc, OnceLock};

const BATCH: usize = 1 << 23;
type Bounds = (i64, i64);

fn union(a: Bounds, b: Bounds) -> Bounds {
    (a.0.min(b.0), a.1.max(b.1))
}

#[derive(Clone)]
struct Values {
    defined: u64,
    bounds: [Option<Bounds>; 64],
}

struct Proof<'a> {
    outer: usize,
    writes: Effects,
    slots: &'a [Slot],
    axes: [Option<usize>; 64],
}

impl Proof<'_> {
    fn cell(&mut self, id: usize, at: &[Expr], vars: &Values) -> Option<()> {
        if self.writes.writes(id) {
            let candidates = match at {
                [Expr::Scalar(i)] if *i == self.outer => 1,
                [a, b] => {
                    let outer =
                        |x: &Expr| usize::from(matches!(x, Expr::Scalar(i) if *i == self.outer));
                    (2 * outer(a)) | (4 * outer(b))
                }
                _ => 0,
            };
            let common = self.axes[id].unwrap_or(candidates) & candidates;
            if common == 0 {
                return None;
            }
            self.axes[id] = Some(common);
        }
        at.iter().try_for_each(|x| self.checked(x, vars))
    }

    fn expr(&mut self, x: &Expr, vars: &Values) -> Option<()> {
        match x {
            Expr::Literal(..) | Expr::Size(..) => Some(()),
            Expr::Scalar(id) => {
                (!self.writes.writes(*id) || vars.defined & (1 << *id) != 0).then_some(())
            }
            Expr::Element(id, at) => self.cell(*id, at, vars),
            Expr::Binary(_, a, b) => {
                self.expr(a, vars)?;
                self.expr(b, vars)
            }
            Expr::Unary(_, x) => self.expr(x, vars),
            Expr::Call(_, args) => args.iter().try_for_each(|arg| self.expr(arg, vars)),
            _ => None,
        }
    }

    fn checked(&mut self, x: &Expr, vars: &Values) -> Option<()> {
        if !worker_expr(x, true) {
            return None;
        }
        self.expr(x, vars)
    }

    fn bounds(&self, x: &Expr, vars: &Values) -> Option<Bounds> {
        match x {
            Expr::Scalar(i) if self.writes.writes(*i) => vars.bounds[*i],
            // Signs must use the current iteration's definitions, even
            // when the entry slot held a different value.
            Expr::Unary(Op::Add, x) => self.bounds(x, vars),
            Expr::Unary(Op::Sub, x) => {
                let (lo, hi) = self.bounds(x, vars)?;
                (lo > i32::MIN as i64).then_some((-hi, -lo))
            }
            Expr::Binary(op @ (Op::Add | Op::Sub), a, b) => {
                let (low, high) = self.bounds(a, vars)?;
                let (p, q) = self.bounds(b, vars)?;
                let range = if *op == Op::Add {
                    (low + p, high + q)
                } else {
                    (low - q, high - p)
                };
                (range.0 >= i32::MIN as i64 && range.1 <= i32::MAX as i64).then_some(range)
            }
            _ => prepared(x, self.slots).map(|e| (e, e)),
        }
    }

    // The span of possible induction values is needed by deeper loops,
    // but only the visits in one slice determine the cost of this loop.
    fn extent(&mut self, seq: &Sequence, vars: &Values) -> Option<(Bounds, usize)> {
        let (from, to) = seq.bounds()?;
        self.checked(from, vars)?;
        self.checked(to, vars)?;
        let start = self.bounds(from, vars)?;
        let end = self.bounds(to, vars)?;
        let range = union(start, end);
        if matches!(seq, Sequence::Count(_)) {
            return Some((range, end.1.max(0) as usize));
        }
        let stride = if let Sequence::Seq { by: Some(step), .. } = seq {
            self.checked(step, vars)?;
            let (a, b) = self.bounds(step, vars)?;
            if a <= 0 && b >= 0 {
                return None;
            }
            a.unsigned_abs().min(b.unsigned_abs())
        } else {
            1
        };
        // Shared moving endpoints cancel in the distance only. Keep
        // their full interval for checking subsequent bounds.
        let (left, a) = split_shift(from);
        let (right, b) = split_shift(to);
        let distance = if same_index(left, right) {
            a.abs_diff(b)
        } else {
            start.0.abs_diff(end.1).max(start.1.abs_diff(end.0))
        };
        let trips = usize::try_from(distance.div_ceil(stride))
            .ok()?
            .checked_add(1)?;
        Some((range, trips))
    }

    // Count a branch only when its predicate can hold anywhere in
    // the current invocation. Unknown comparisons keep both bounds.
    fn possible(&self, test: &Expr, vars: &Values) -> Option<bool> {
        if let Expr::Unary(Op::Not, arg) = test {
            return Some(!self.possible(arg, vars)?);
        }
        if let Expr::Binary(op, a, b) = test {
            let (lo, hi) = self.bounds(a, vars)?;
            let (p, q) = self.bounds(b, vars)?;
            let (yes, no) = match op {
                Op::Lt => (hi < p, lo >= q),
                Op::Le => (hi <= p, lo > q),
                Op::Gt => (lo > q, hi <= p),
                Op::Ge => (lo >= q, hi < p),
                Op::Ne => (hi < p || lo > q, lo == hi && p == q && lo == p),
                Op::Eq => (lo == hi && p == q && lo == p, hi < p || lo > q),
                _ => return None,
            };
            return (yes || no).then_some(yes);
        }
        let (lo, hi) = self.bounds(test, vars)?;
        (lo == hi || lo > 0 || hi < 0).then_some(lo != 0)
    }

    fn work(&mut self, stmt: &Stmt, vars: &mut Values) -> Option<usize> {
        match stmt {
            Stmt::Block(body) => body
                .iter()
                .try_fold(0usize, |sum, s| sum.checked_add(self.work(s, vars)?)),
            Stmt::Set(id, at, x) => {
                self.checked(x, vars)?;
                if at.is_empty() {
                    vars.bounds[*id] = self.bounds(x, vars);
                    vars.defined |= 1 << *id;
                } else {
                    self.cell(*id, at, vars)?;
                }
                Some(1)
            }
            Stmt::If(test, yes, no) => {
                self.checked(test, vars)?;
                let taken = self.possible(test, vars);
                let mut other = vars.clone();
                let left = self.work(yes, vars)?;
                let right = if let Some(arm) = no {
                    self.work(arm, &mut other)?
                } else {
                    0
                };
                vars.defined &= other.defined;
                for (bound, b) in vars.bounds.iter_mut().zip(other.bounds) {
                    *bound = bound.zip(b).map(|(p, q)| union(p, q));
                }
                let work = match taken {
                    Some(true) => left,
                    Some(false) => right,
                    None => left.max(right),
                };
                work.checked_add(1)
            }
            Stmt::For(id, seq, inner) if *id != self.outer => {
                let (bounds, trips) = self.extent(seq, vars)?;
                // A scalar evolving across inner iterations has no fixed
                // range unless assigned again before the next bound.
                let changed = Effects::inspect(statements(inner)).with_counter(*id);
                for (i, value) in vars.bounds.iter_mut().enumerate() {
                    if changed.writes(i) {
                        *value = None;
                    }
                }
                let mut local = vars.clone();
                local.defined |= 1 << *id;
                local.bounds[*id] = Some(bounds);
                let work = self.work(inner, &mut local)?.checked_add(1)?;
                // An empty sequence still binds its counter. Its body,
                // including any deeper traversal, does no work.
                if trips == 0 {
                    Some(1)
                } else {
                    work.checked_mul(trips)
                }
            }
            _ => None,
        }
    }
}

pub(super) fn weight(root: &Stmt, slots: &[Slot]) -> Option<usize> {
    let Stmt::For(id, seq, body) = root else {
        return None;
    };
    let mut proof = Proof {
        outer: *id,
        writes: Effects::inspect(statements(body)).with_counter(*id),
        slots,
        axes: [None; 64],
    };
    let mut vars = Values {
        defined: 0,
        bounds: [None; 64],
    };
    vars.bounds[*id] = Some(proof.extent(seq, &vars)?.0);
    vars.defined = 1 << *id;
    let work = proof.work(body, &mut vars)?;
    (work > 0 && work <= BATCH / 2 && proof.axes.iter().any(Option::is_some)).then_some(work)
}

impl Run {
    pub(in crate::jit) fn slices(
        &mut self,
        entry: Entry,
        counter: usize,
        slots: &mut [Slot],
        weight: usize,
    ) {
        let address = slots.as_ptr() as usize;
        let nil = self.condition as usize;
        let slots_len = slots.len();
        let mut result = slots.to_vec();
        // Bound the complete batch so the caller can process every
        // undispatched slice within one poll interval if spawning fails.
        let step = BATCH / weight;
        let mut start = 0;
        let mut serial = false;
        while start < self.map_len {
            // Only the caller may execute a range beyond the batch limit.
            // Its loop headers poll R directly, as in an unsplit run.
            let end = if serial {
                self.map_len
            } else {
                (start + step).min(self.map_len)
            };
            let cost = if serial { 0 } else { (end - start) * weight };
            let size = (end - start).div_ceil(jobs(end - start, self.threads, cost));
            // Keep the workers for the invocation. Conditional bodies
            // can be much shorter than their interrupt budget.
            let reports = Arc::new([const { OnceLock::new() }; 32]);
            let pending = reports.clone();
            let (ok, workers) = self
                .panels
                .run(start..end, self.threads, cost, move |_, range| {
                    let index = (range.start - start) / size;
                    // SAFETY: every job has private scalar bindings. Shared
                    // storage is read-only or partitioned by the outer counter.
                    let mut local =
                        unsafe { std::slice::from_raw_parts(address as *const Slot, slots_len) }
                            .to_vec();
                    local[counter].start = range.start as i32;
                    let mut part = Run {
                        slots: local.as_mut_ptr(),
                        map_start: range.start,
                        map_len: range.end,
                        threads: usize::from(serial),
                        condition: nil as _,
                        completed: 0,
                        visits: 0,
                        counts: Default::default(),
                        panels: Default::default(),
                    };
                    unsafe {
                        entry((&raw mut part).cast());
                    }
                    if part.completed == 0 && !serial {
                        return None;
                    }
                    let values: Vec<_> = local
                        .iter()
                        .map(|s| (s.read, s.dirty, s.kind, s.scalar))
                        .collect();
                    pending[index]
                        .set((values, part.counts, part.completed, part.condition as usize))
                        .ok()
                        .map(|()| u64::from(part.visits))
                });
            self.counts.workers += workers as u64;
            let Some(visits) = ok else { return };
            if !serial && !self.poll() {
                return;
            }
            // Merge in source order. A missing write in the last job
            // preserves the most recent assignment from an earlier job.
            for (values, counts, completed, condition) in reports.iter().filter_map(OnceLock::get) {
                if *completed == 0 {
                    self.condition = *condition as _;
                    return;
                }
                for (s, (read, dirty, kind, value)) in result.iter_mut().zip(values.iter().copied())
                {
                    s.read |= read;
                    if dirty != 0 {
                        s.dirty = dirty;
                        s.kind = kind;
                        s.scalar = value;
                    }
                }
                self.counts.simd_elements += counts.simd_elements;
                self.counts.blocked_panels += counts.blocked_panels;
                self.counts.register_columns += counts.register_columns;
                self.counts.fixed_updates += counts.fixed_updates;
                self.counts.reduction_tiles += counts.reduction_tiles;
                self.counts.jammed_by_2 += counts.jammed_by_2;
                self.counts.jammed_by_4 += counts.jammed_by_4;
                self.counts.jammed_by_8 += counts.jammed_by_8;
            }
            // Branches may skip nearly all the estimated work. When a
            // full batch did less than one poll interval of actual work,
            // avoid paying for repeated dispatch of tiny ranges.
            start = end;
            serial = visits < 1 << 16;
        }
        slots.copy_from_slice(&result);
        self.completed = 1;
    }
}
