//! Bounded, synchronous jobs on already validated numerical storage.
//! Only R's calling thread checks options, handles conditions or polls R.
mod slices;
use super::updates::Workspace;
use super::{Arithmetic, DOUBLE, Entry, Expr, Run, Slot, Stmt};
use crate::ir::{Effects, Sequence};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    ops::Range,
    sync::{Arc, Condvar, LazyLock, Mutex},
    thread,
};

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

// Matrix panels arrive from successive calls by the same compiled loop.
// Reuse threads for this invocation only. Each job owns its descriptor,
// and the caller waits for every result before accessing the next panel.
type Job = Box<dyn FnOnce(&mut Workspace) -> Option<u64> + Send>;

enum Panel {
    Ready(Job),
    Done(Option<u64>),
    Stop,
}

struct Worker {
    panel: Arc<(Mutex<Panel>, Condvar)>,
    handle: thread::JoinHandle<bool>,
}

impl Worker {
    fn start() -> Option<Self> {
        let panel = Arc::new((Mutex::new(Panel::Done(None)), Condvar::new()));
        let shared = panel.clone();
        let handle = thread::Builder::new()
            .spawn(move || {
                let (lock, signal) = &*shared;
                let mut buffers = Workspace::default();
                let Ok(mut state) = lock.lock() else {
                    return false;
                };
                loop {
                    let Ok(ready) = signal.wait_while(state, |s| matches!(s, Panel::Done(_)))
                    else {
                        return false;
                    };
                    state = ready;
                    let Panel::Ready(job) = std::mem::replace(&mut *state, Panel::Stop) else {
                        return true;
                    };
                    // This mutex belongs to one worker. A waiter can only
                    // observe completion after the last matrix access.
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        job(&mut buffers)
                    }));
                    *state = Panel::Done(result.unwrap_or(None));
                    signal.notify_one();
                }
            })
            .ok()?;
        Some(Self { panel, handle })
    }

    fn send(&self, panel: Panel) -> bool {
        let (lock, signal) = &*self.panel;
        let Ok(mut state) = lock.lock() else {
            return false;
        };
        *state = panel;
        signal.notify_one();
        true
    }

    fn finish(&self) -> Option<u64> {
        let (lock, signal) = &*self.panel;
        let state = signal
            .wait_while(lock.lock().ok()?, |s| matches!(s, Panel::Ready(_)))
            .ok()?;
        match *state {
            Panel::Done(tiles) => tiles,
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Workers {
    helpers: Vec<Worker>,
    local: Workspace,
}

impl Drop for Workers {
    fn drop(&mut self) {
        for worker in self.helpers.drain(..) {
            worker.send(Panel::Stop);
            let _ = worker.handle.join();
        }
    }
}

// Charge a streaming loop for reading and writing a chunk of elements.
// Matrix jobs supply the equivalent cost from their own tile shape.
const STREAM_GRAIN: usize = 1 << 19;

pub(super) fn stream_weight(ops: usize) -> usize {
    // Four cheap operations can share the cost of streaming one element.
    // Cap the weight so small, expensive expressions still run locally.
    ops.div_ceil(4).clamp(1, 4)
}

pub(super) fn partitions(len: usize, threads: usize) -> usize {
    threads.min(len / STREAM_GRAIN).max(1)
}

fn jobs(len: usize, threads: usize, cost: usize) -> usize {
    partitions(cost, threads).min(len).max(1)
}

pub(super) fn panel_cost(cells: usize, depth: usize, dependent: bool, output: bool) -> usize {
    // A band reuses the workers for successive pivots. An independent
    // dense product needs enough work to cover startup. Shallow products
    // spend most of their time on the destination and final arithmetic.
    if dependent {
        cells * depth
    } else {
        (cells * depth / 4).max(if output { cells * 4 } else { cells * 2 })
    }
}

impl Workers {
    pub(super) fn run(
        &mut self,
        range: Range<usize>,
        threads: usize,
        cost: usize,
        job: impl Fn(&mut Workspace, Range<usize>) -> Option<u64> + Clone + Send + 'static,
    ) -> (Option<u64>, usize) {
        let n = jobs(range.len(), threads, cost);
        if n == 1 {
            return (job(&mut self.local, range), 0);
        }
        let size = range.len().div_ceil(n);
        let before = self.helpers.len();
        let mut first = range.start;
        let mut sent = 0;
        while first + size < range.end {
            if sent == self.helpers.len() {
                let Some(worker) = Worker::start() else { break };
                self.helpers.push(worker);
            }
            let cols = first..first + size;
            let job = job.clone();
            if !self.helpers[sent].send(Panel::Ready(Box::new(move |buf| job(buf, cols)))) {
                break;
            }
            sent += 1;
            first += size;
        }
        let mut tiles = job(&mut self.local, first..range.end);
        // Always wait for every worker, even after a failed numerical guard.
        for worker in &self.helpers[..sent] {
            let result = worker.finish();
            tiles = tiles.zip(result).map(|(a, b)| a + b);
        }
        (tiles, self.helpers.len() - before)
    }
}

// Fix the numerical partitions before assigning them to participants.
// Sharing an input can change the worker count on a cached invocation,
// but the sum must combine the same ranges in the same order.
fn split(
    range: Range<usize>,
    threads: usize,
    cost: usize,
    bandwidth_bound: bool,
    job: impl Fn(usize, Range<usize>) -> bool + Sync,
) -> (bool, usize) {
    let parts = jobs(range.len(), threads, cost);
    if parts == 1 {
        return (job(0, range), 0);
    }
    let participants = if bandwidth_bound {
        partitions(cost / 2, parts)
    } else {
        parts
    };
    let size = range.len().div_ceil(parts);
    let work = |worker: usize| {
        let mut ok = true;
        for index in worker * parts / participants..(worker + 1) * parts / participants {
            let first = range.start + index * size;
            if first < range.end {
                ok &= job(index, first..(first + size).min(range.end));
            }
        }
        ok
    };
    if participants == 1 {
        return (work(0), 0);
    }
    // The caller handles the final group and any failed thread starts.
    // Always join all helpers before reporting a failed guard.
    thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut ok = true;
        let run = &work;
        for worker in 0..participants - 1 {
            match thread::Builder::new().spawn_scoped(scope, move || run(worker)) {
                Ok(handle) => handles.push(handle),
                Err(_) => ok &= work(worker),
            }
        }
        ok &= work(participants - 1);
        let workers = handles.len();
        for handle in handles {
            ok &= handle.join().unwrap_or(false);
        }
        (ok, workers)
    })
}

use crate::ir::{pure, worker_expr};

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
    pub counter: usize,
    sequence: Sequence,
    sum: Option<usize>,
    weight: usize,
    pub sliced: bool,
}

impl Indexed {
    // A cheap sum over several large buffers is limited by read bandwidth.
    // Require twice the work before starting a worker. Check the current
    // buffers because two arguments can share storage on a cached call.
    pub(super) fn bandwidth_bound(&self, slots: &[Slot]) -> bool {
        if self.weight != 1 || self.sum.is_none() {
            return false;
        }
        let mut inputs = slots
            .iter()
            .filter(|s| !s.data.is_null() && s.len >= STREAM_GRAIN as i32);
        inputs
            .next()
            .is_some_and(|first| inputs.any(|s| s.data != first.data))
    }

    pub(super) fn inspect(stmt: &Stmt, mode: Arithmetic, slots: &[Slot]) -> Option<Self> {
        let Stmt::For(counter, sequence, body) = stmt else {
            return None;
        };
        let statements = crate::ir::statements(body);
        // Only relaxed sums can be partitioned. Each job reads the accumulator
        // as the running sum, including in all bounds and subscripts.
        if mode == Arithmetic::Relaxed
            && let [Stmt::Set(id, at, rhs)] = statements
            && at.is_empty()
            && slots[*id].kind == DOUBLE
            && id != counter
        {
            let effects = Effects::inspect(statements);
            let (op, term) = crate::ir::recurrence(rhs, *id, at)?;
            op.additive()?;
            let work = crate::ir::invariant_cost(term, effects)?;
            if !crate::ir::fixed_sequence(sequence, effects) || !worker_expr(term, true) {
                return None;
            }
            return Some(Self {
                counter: *counter,
                sequence: sequence.clone(),
                sum: Some(*id),
                sliced: false,
                weight: stream_weight(work + 1),
            });
        }
        if matches!(sequence, Sequence::Elements(_)) {
            return None;
        }
        if Effects::inspect(statements).nested {
            return Some(Self {
                counter: *counter,
                sequence: sequence.clone(),
                sum: None,
                weight: 0,
                sliced: true,
            });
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
        for stmt in statements {
            let Stmt::Set(id, at, rhs) = stmt else {
                return None;
            };
            if !access(*id, at) {
                return None;
            }
            work += crate::ir::arithmetic(rhs, Some(&mut 0), &mut |src, at| {
                at.is_empty() || access(src, at)
            })?;
            if !worker_expr(rhs, true) {
                return None;
            }
        }
        (work > 0).then(|| Self {
            counter: *counter,
            sequence: sequence.clone(),
            sum: None,
            weight: stream_weight(work),
            sliced: false,
        })
    }

    pub(super) fn range(&self, slots: &[Slot], root: &Stmt) -> Option<(usize, usize)> {
        let length = self.length(slots)?;
        let weight = if self.sliced {
            if length < 2 {
                return None;
            }
            slices::weight(root, slots)?
        } else {
            self.weight
        };
        Some((length, weight))
    }

    fn length(&self, slots: &[Slot]) -> Option<usize> {
        if slots[self.counter].start != 0 {
            return None;
        }
        // Split by sequence position. Positive integral endpoints and an
        // integral stride give distinct subscripts in either direction.
        // prepared only reads literals, signs, slots and dimensions.
        let value = |x| crate::ir::cost::prepared(x, slots);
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
            Sequence::Elements(src) => i64::from(slots[*src].len),
        };
        (1..=i32::MAX as i64).contains(&n).then_some(n as usize)
    }
}

impl Run {
    pub(super) fn poll(&mut self) -> bool {
        // SAFETY: called on the R thread, after all jobs have finished. The C
        // bridge catches non-local jumps before returning a condition.
        unsafe {
            self.condition = super::interrupt::accelerate_check_interrupt();
            self.condition == extendr_ffi::R_NilValue
        }
    }

    pub(super) fn chunks(
        &mut self,
        entry: Entry,
        indexed: Option<&Indexed>,
        slots_len: usize,
        weight: usize,
        bandwidth_bound: bool,
    ) {
        let counter = indexed.map(|plan| plan.counter);
        let sum = indexed.and_then(|plan| plan.sum);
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
            // At most 32 chunks, in sequence order regardless of the OS
            // scheduling order. Negative zero is the additive identity
            // even for a sequence consisting entirely of negative zeros.
            let partial = [const { AtomicU64::new((-0f64).to_bits()) }; 32];
            // Price the complete logical stream. The scalar publishing
            // tail still executes on the calling thread after the join.
            let charged_end = if end == len { self.map_len } else { end };
            let (ok, workers) = split(
                start / 2..end.div_ceil(2),
                self.threads,
                (charged_end - start) * weight,
                bandwidth_bound,
                |index, pairs| {
                    let first = 2 * pairs.start;
                    let mut part = Run {
                        slots: slots as *mut _,
                        map_start: first,
                        map_len: (2 * pairs.end).min(end) - first,
                        threads: 0,
                        condition: nil as _,
                        completed: 0,
                        visits: 0,
                        counts: Default::default(),
                        panels: Default::default(),
                    };
                    // SAFETY: the original slots are immutable until all
                    // jobs join. An explicit loop writes its own copy.
                    let mut private = Vec::new();
                    if let Some(id) = counter {
                        private =
                            unsafe { std::slice::from_raw_parts(part.slots, slots_len) }.to_vec();
                        private[id].start = first as i32;
                        if let Some(acc) = sum {
                            private[acc].scalar = -0.;
                        }
                        part.slots = private.as_mut_ptr();
                        part.map_len += first;
                    }
                    // SAFETY: the compiled job accesses only its partition
                    // of each output. threads=0 suppresses R polling.
                    unsafe {
                        entry((&raw mut part).cast());
                    }
                    if let Some(acc) = sum {
                        partial[index].store(private[acc].scalar.to_bits(), Ordering::Relaxed);
                    }
                    simd.fetch_add(part.counts.simd_elements, Ordering::Relaxed);
                    part.completed != 0
                },
            );
            self.counts.workers += workers as u64;
            if !ok || !self.poll() {
                return;
            }
            if let Some(acc) = sum {
                // SAFETY: workers have joined. The original seed is used
                // once and the scalar tail publishes the final bindings.
                let total = unsafe { &mut (*self.slots.add(acc)).scalar };
                for part in partial {
                    *total += f64::from_bits(part.into_inner());
                }
                if total.is_nan() {
                    return;
                }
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
    fn partitions_account_for_compute_and_store_work() {
        let threads = |cells, k, output| partitions(panel_cost(cells, k, false, output), 8);
        assert_eq!(threads(128 * 128, 128, false), 1);
        assert_eq!(threads(512 * 512, 3, true), 2);
        assert_eq!(threads(512 * 512, 512, false), 8);
        assert_eq!(partitions(STREAM_GRAIN * stream_weight(1), 4), 1);
        assert_eq!(partitions(STREAM_GRAIN * stream_weight(6), 4), 2);
        assert_eq!(partitions(STREAM_GRAIN * stream_weight(20), 2), 2);
    }

    #[test]
    fn panels_reuse_workers_and_drain_failures() {
        let mut workers = Workers::default();
        let count = |_: &mut Workspace, r: Range<usize>| Some(r.len() as u64);
        assert_eq!(workers.run(1..14, 3, 10, count), (Some(13), 0));
        assert_eq!(workers.run(1..14, 3, 1 << 22, count), (Some(13), 2));
        for bad in [1, 7, 13] {
            let failed = workers.run(1..14, 3, 1 << 22, move |_, r| {
                (!r.contains(&bad)).then_some(100)
            });
            assert_eq!(failed, (None, 0));
            assert_eq!(workers.run(0..7, 3, 1 << 22, count), (Some(7), 0));
        }
    }

    #[test]
    fn worker_budget_preserves_reduction_ranges() {
        for parts in 2..=7 {
            for limited in [false, true] {
                let seen = [const { AtomicU64::new(0) }; 101];
                let (ok, helpers) = split(
                    5..106,
                    parts,
                    parts * STREAM_GRAIN,
                    limited,
                    |index, range| {
                        for i in range {
                            seen[i - 5].fetch_add(index as u64 + 1, Ordering::Relaxed);
                        }
                        index != 0
                    },
                );
                assert!(!ok);
                assert_eq!(helpers, if limited { parts / 2 } else { parts } - 1);
                for (i, value) in seen.into_iter().enumerate() {
                    assert_eq!(
                        value.into_inner(),
                        (i / 101usize.div_ceil(parts) + 1) as u64
                    );
                }
            }
        }
    }

    #[test]
    fn jobs_cover_disjoint_ranges_and_join_after_guard_failure() {
        let visits = [const { AtomicU64::new(0) }; 11];
        let (ok, workers) = split(0..visits.len(), 2, 1 << 20, false, |_, range| {
            let accepted = !range.contains(&1);
            for i in range {
                visits[i].fetch_add(1, Ordering::Relaxed);
            }
            accepted
        });
        assert!(!ok);
        assert_eq!(workers, 1);
        assert!(visits.into_iter().all(|n| n.into_inner() == 1));
        assert_eq!(split(0..11, 2, 100, false, |_, _| true), (true, 0));
    }
}
