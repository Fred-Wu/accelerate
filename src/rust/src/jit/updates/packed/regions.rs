//! Execute a checked IR schedule. Only the caller resolves matrix
//! storage. Workers see the validated views for this invocation.
mod contraction;
mod sweep;
use super::{Matrix, Run};
use crate::ir::{
    MatrixInput, Op,
    region::{Candidate, Schedule},
};
use crate::jit::Arithmetic;
use crate::{Slot, syntax::Program};
use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

// The suffix search has no side effects. Spend at most one native
// polling interval proving that the last writes occur in the suffix.
// Longer inactive tails resume the interruptible Cranelift traversal.
const SEARCH_LIMIT: usize = 1 << 16;

struct Buffers(Vec<Matrix>);
impl Buffers {
    fn bind(&self, view: MatrixInput) -> Matrix {
        let mut m = self.0[view.slot];
        // The logical origin may precede storage for a negative offset.
        // All dereferenced coordinates are inside both checked axes.
        let bytes = if m.narrow { 4 } else { 8 };
        m.base = m.base.wrapping_add_signed(view.offset.wrapping_mul(bytes));
        if view.transposed {
            std::mem::swap(&mut m.row, &mut m.col)
        }
        m
    }
}

impl Schedule {
    fn run(
        &self,
        inputs: &Buffers,
        rows: Range<usize>,
        cols: Range<usize>,
        stop: usize,
        panel: Option<&[[f64; super::ROWS]]>,
    ) -> Option<(u64, u64)> {
        match self {
            Self::Product(p) => p.run(inputs, rows, cols, panel),
            Self::Sweep(p) => p.run(inputs, cols),
            Self::Columns(p) => p.run(inputs, cols, stop),
        }
    }
}

// An unprofitable or unproved plan takes the complete native loop.
// A failed job must discard the whole invocation.
pub(in crate::jit) fn execute(
    candidate: &Candidate,
    program: &Program,
    arithmetic: Arithmetic,
    slots: &mut [Slot],
    run: &mut Run,
) -> Option<bool> {
    let crate::ir::region::Plan {
        outer,
        induction_step,
        columns: cols,
        reverse_columns,
        schedule,
        completed,
    } = candidate.plan(program, slots, arithmetic.fuse())?;
    let work = schedule.work();
    if !crate::ir::cost::region(cols - 1, work) {
        return None;
    }
    let inputs = Buffers(
        slots
            .iter()
            .map(|s| Matrix {
                base: s.data as usize,
                narrow: s.kind != crate::DOUBLE,
                row: 1,
                col: s.rows as usize,
            })
            .collect(),
    );
    let resume = if let Schedule::Columns(p) = &schedule {
        Some(p.suffix(&inputs)?)
    } else {
        completed
    };
    if let (Schedule::Columns(p), Some(n)) = (&schedule, resume) {
        // On an ascending lower or descending upper traversal the first
        // pivots have the longest dependence ranges.
        let length = if p.before == p.reverse {
            2 * p.pivots - n - 1
        } else {
            n.saturating_sub(1)
        };
        if !crate::ir::cost::region(cols, n * length / 2) {
            return None;
        }
    }
    let stop = if resume.is_some() {
        cols
    } else {
        match &schedule {
            Schedule::Product(p) => p.suffix(&inputs)?,
            Schedule::Sweep(s) => s.suffix(&inputs, cols, reverse_columns.is_some())?,
            Schedule::Columns(_) => unreachable!(),
        }
    };
    if !crate::ir::cost::region(stop, work) {
        return None;
    }
    // Keep the interval between main-thread polls bounded, including
    // the single-worker case. Avoid splitting a dependent column.
    const POLL: usize = 1 << 24;
    let (rows, height, batch) = if let Schedule::Product(p) = &schedule {
        let (height, batch) = crate::ir::cost::region_block(
            p.rows.len,
            p.passes.len.checked_mul(p.terms.len())?,
            POLL,
            super::ROWS,
            super::COLS,
        )?;
        (p.rows.len, height, batch)
    } else {
        (1, 1, POLL.checked_div(work)?)
    };
    if batch == 0 {
        return None;
    }
    struct Job {
        inputs: Buffers,
        schedule: Schedule,
        elements: AtomicU64,
    }
    let shared = Arc::new(Job {
        inputs,
        schedule,
        elements: AtomicU64::new(0),
    });
    let width = batch.saturating_mul(run.threads);
    for row in (0..rows).step_by(height) {
        let last = (row + height).min(rows);
        let left = match &shared.schedule {
            Schedule::Product(p)
                if stop > batch.min(crate::ir::cost::PANEL_GROUPS * super::COLS) =>
            {
                p.shared_left(&shared.inputs, row..last, stop > width)
            }
            _ => None,
        };
        run.counts.shared_panels += u64::from(left.is_some());
        for first in (0..stop).step_by(width) {
            let end = (first + width).min(stop);
            let cost = (end - first) * (work / rows) * (last - row);
            let job = Arc::clone(&shared);
            let panel = left.clone();
            let range = match reverse_columns {
                Some(n) => n - end..n - first,
                None => first..end,
            };
            let (tiles, workers) = run.panels.run(range, run.threads, cost / 2, move |cols| {
                let (n, simd) = job.schedule.run(
                    &job.inputs,
                    row..last,
                    cols,
                    resume.unwrap_or(stop),
                    panel.as_deref().map(Vec::as_slice),
                )?;
                job.elements.fetch_add(simd, Ordering::Relaxed);
                Some(n)
            });
            let Some(tiles) = tiles else {
                return Some(false);
            };
            run.counts.workers += workers as u64;
            run.counts.packed_panels += 1 + workers as u64;
            run.counts.packed_tiles += tiles;
            if !run.poll() {
                return Some(false);
            }
        }
    }
    run.counts.simd_elements += shared.elements.load(Ordering::Relaxed);
    let completed = resume.unwrap_or(stop);
    if let Some(step) = induction_step {
        slots[outer].scalar += (step * completed as i64) as f64;
    } else {
        slots[outer].start = completed as i32;
    }
    Some(true)
}
