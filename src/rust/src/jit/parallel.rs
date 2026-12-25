//! Bounded, synchronous jobs on already validated numerical storage.
//! Only R's calling thread checks options, handles conditions or polls R.
use super::{Entry, Expr, Run, Slot, Stmt};
use crate::syntax::Sequence;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{ops::Range, sync::LazyLock, thread};

static CORES: LazyLock<usize> =
    LazyLock::new(|| thread::available_parallelism().map_or(1, usize::from));

pub(super) fn threads() -> usize {
    let n = crate::runtime::option(c"accelerate.threads");
    let n = n
        .as_real()
        .or_else(|| n.as_integer().map(f64::from))
        .unwrap_or(2.);
    (n as usize).clamp(1, (*CORES).min(32))
}

// The caller owns the last chunk. If the OS declines a worker, process
// its range here. Every worker has joined before a failed guard escapes.
pub(super) fn split(
    range: Range<usize>,
    threads: usize,
    cost: usize,
    job: impl Fn(Range<usize>) -> bool + Sync,
) -> (bool, usize) {
    let n = threads.min(range.len()).min(cost / (1 << 19));
    if n < 2 {
        return (job(range), 0);
    }
    let size = range.len().div_ceil(n);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut ok = true;
        let mut first = range.start;
        let work = &job;
        while first + size < range.end {
            let end = first + size;
            match thread::Builder::new().spawn_scoped(scope, move || work(first..end)) {
                Ok(handle) => handles.push(handle),
                Err(_) => ok &= work(first..end),
            }
            first = end;
        }
        ok &= job(first..range.end);
        let workers = handles.len();
        for handle in handles {
            ok &= handle.join().unwrap_or(false);
        }
        (ok, workers)
    })
}

fn pure(x: &Expr) -> bool {
    match x {
        Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..) => true,
        Expr::Unary(_, x) => pure(x),
        Expr::Binary(op, a, b) => !matches!(op.as_str(), "&&" | "||") && pure(a) && pure(b),
        _ => false,
    }
}

// Only arithmetic and dimension reads can run in a worker. A scalar tail
// may call R even when a packed version of the expression exists.
pub(super) fn independent(body: &Stmt) -> bool {
    match body {
        Stmt::Output(x) => pure(x),
        Stmt::Set(_, at, x) => at.is_empty() && pure(x),
        Stmt::Block(body) => body.iter().all(independent),
        _ => false,
    }
}

// Each iteration must own the same physical index on every access.
// Check this stronger property separately from adjacent-pair legality.
pub(super) struct Indexed {
    counter: usize,
    sequence: Sequence,
}

impl Indexed {
    pub(super) fn inspect(stmt: &Stmt) -> Option<Self> {
        let Stmt::For(counter, sequence, body) = stmt else {
            return None;
        };
        if matches!(sequence, Sequence::Elements(_)) {
            return None;
        }
        // Different axes of a matrix may intersect. Require all accesses
        // to an individual binding to use one partition.
        let mut axes = [None; 64];
        let mut access = |id: usize, at: &[Expr]| {
            let axis = match at {
                [Expr::Scalar(i)] if i == counter => 0,
                [Expr::Scalar(i), col] if i == counter && pure(col) => 1,
                [row, Expr::Scalar(j)] if j == counter && pure(row) => 2,
                _ => return false,
            };
            axes[id].replace(axis).is_none_or(|old| old == axis)
        };
        let mut work = 0;
        for stmt in super::updates::statements(body) {
            let Stmt::Set(id, at, rhs) = stmt else {
                return None;
            };
            if !access(*id, at) {
                return None;
            }
            work += super::simd::arithmetic(rhs, Some(&mut 0), &mut |src, at| {
                at.is_empty() || access(src, at)
            })?;
            // The packed square can have an R provider on its scalar tail.
            if !call_free(rhs) {
                return None;
            }
        }
        (work > 0).then(|| Self {
            counter: *counter,
            sequence: sequence.clone(),
        })
    }

    pub(super) fn length(&self, slots: &[Slot]) -> Option<usize> {
        if slots[self.counter].start != 0 {
            return None;
        }
        // Split by sequence position. Positive integral endpoints and an
        // integral stride give distinct subscripts in either direction.
        // prepared only reads literals, signs, slots and dimensions.
        let value = |x| super::range::prepared(x, slots);
        let n = match &self.sequence {
            Sequence::Count(x) => value(x)?,
            Sequence::Range(from, to) | Sequence::Seq { from, to, .. } => {
                let (a, b) = (value(from)?, value(to)?);
                if a.min(b) < 1 {
                    return None;
                }
                if let Sequence::Seq { by: Some(by), .. } = &self.sequence {
                    let step = value(by)?;
                    if step == 0 || step.signum() != (b - a).signum() {
                        return None;
                    }
                    (b - a) / step + 1
                } else {
                    (b - a).abs() + 1
                }
            }
            Sequence::Elements(_) => return None,
        };
        (1..=i32::MAX as i64).contains(&n).then_some(n as usize)
    }
}

fn call_free(x: &Expr) -> bool {
    match x {
        Expr::Unary(_, x) => call_free(x),
        Expr::Binary(_, a, b) => call_free(a) && call_free(b),
        Expr::Element(..) | Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..) => true,
        _ => false,
    }
}

impl Run {
    pub(super) fn poll(&mut self) -> bool {
        // SAFETY: called on the R thread, with no workers alive. The C
        // bridge catches non-local jumps before returning a condition.
        unsafe {
            self.condition = super::interrupt::accelerate_check_interrupt();
            self.condition == extendr_ffi::R_NilValue
        }
    }

    pub(super) fn chunks(&mut self, entry: Entry, indexed: Option<&Indexed>, slots_len: usize) {
        let counter = indexed.map(|plan| plan.counter);
        let slots = self.slots as usize;
        let nil = self.condition as usize;
        // For an indexed loop, leave the final one or two iterations
        // on the caller to publish the actual flags and final counter.
        let len = if indexed.is_some() {
            (self.map_len - 1) & !1
        } else {
            self.map_len
        };
        let simd = AtomicU64::new(0);
        let step = self.threads * (1 << 20);
        for start in (0..len).step_by(step) {
            let end = (start + step).min(len);
            let (ok, workers) = split(
                start / 2..end.div_ceil(2),
                self.threads,
                end - start,
                |pairs| {
                    let first = 2 * pairs.start;
                    let mut part = Run {
                        slots: slots as *mut _,
                        map_start: first,
                        map_len: (2 * pairs.end).min(end) - first,
                        threads: 0,
                        condition: nil as _,
                        completed: 0,
                        counts: Default::default(),
                    };
                    // SAFETY: the original slots are immutable until all
                    // jobs join. An explicit loop writes its own copy.
                    let mut private;
                    if let Some(id) = counter {
                        private =
                            unsafe { std::slice::from_raw_parts(part.slots, slots_len) }.to_vec();
                        private[id].start = first as i32;
                        part.slots = private.as_mut_ptr();
                        part.map_len += first;
                    }
                    // SAFETY: the compiled job accesses only its partition
                    // of each output. threads=0 suppresses R polling.
                    unsafe {
                        entry((&raw mut part).cast());
                    }
                    simd.fetch_add(part.counts.simd_elements, Ordering::Relaxed);
                    part.completed != 0
                },
            );
            self.counts.workers += workers as u64;
            if !ok || !self.poll() {
                return;
            }
        }
        if let Some(id) = counter {
            // SAFETY: all workers have joined and only the last part of
            // the original sequence remains. Restore the caller's cursor.
            unsafe {
                let cursor = &raw mut (*self.slots.add(id)).start;
                cursor.write(len as i32);
                entry((self as *mut Run).cast());
                cursor.write(0);
            }
        } else {
            self.completed = 1;
        }
        self.counts.simd_elements += simd.into_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_cover_disjoint_ranges_and_join_after_guard_failure() {
        let visits = [const { AtomicU64::new(0) }; 11];
        let (ok, workers) = split(0..visits.len(), 2, 1 << 20, |range| {
            let accepted = !range.contains(&1);
            for i in range {
                visits[i].fetch_add(1, Ordering::Relaxed);
            }
            accepted
        });
        assert!(!ok);
        assert_eq!(workers, 1);
        assert!(visits.into_iter().all(|n| n.into_inner() == 1));
        assert_eq!(split(0..11, 2, 100, |_| true), (true, 0));
    }
}
