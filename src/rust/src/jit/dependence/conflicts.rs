//! Multiple stores to one binding can cover a conflicting read or
//! supersede a write at just one crossing. Solve these together at loop
//! entry, keeping the generated code linear in the number of streams.
use super::{Access, Emitter, I64, InstBuilder, Span, Value};
use cranelift_codegen::ir::{StackSlotData, StackSlotKind};
use std::mem::{offset_of, size_of};

#[repr(C)]
struct Line {
    first: i64,
    step: i64,
    read: i64,
    write: i64,
    last: i64,
}

impl Line {
    fn at(&self, position: i64) -> i64 {
        self.first + self.step * position
    }

    // For a conflict A[2k] = B[2k+1], a read must already have a
    // definition in the second lane. That lane must also retain its
    // final store when the registers commit in last-assignment order.
    fn covered(&self, a: &Line, lines: &[Line], pair: Option<i64>) -> bool {
        let mut read = self.read == 0;
        let mut order = self.write == 0 || self.last >= a.last;
        for w in lines {
            let matches = match pair {
                Some(k) => w.at(2 * k + 1) == self.at(2 * k + 1),
                None => w.first == self.first && w.step == self.step,
            };
            if w.write != 0 && matches {
                read |= w.write < self.read;
                order |= w.last >= a.last;
                if read && order {
                    return true;
                }
            }
        }
        read && order
    }

    fn safe_after(&self, a: &Line, lines: &[Line], pairs: i64) -> bool {
        if self.read == 0 && (self.write == 0 || self.last >= a.last) {
            return true;
        }
        let gap = self.first + self.step - a.first;
        let stride = 2 * (a.step - self.step);
        if stride != 0 {
            let k = gap / stride;
            return k < 0 || k >= pairs || k * stride != gap || self.covered(a, lines, Some(k));
        }
        if gap != 0 {
            return true;
        }
        // Parallel streams conflict in every pair. Each non-parallel
        // writer covers at most one pair. For longer loops the required
        // definitions must therefore be available from parallel writers.
        if pairs > lines.len() as i64 {
            return self.covered(a, lines, None);
        }
        (0..pairs).all(|k| self.covered(a, lines, Some(k)))
    }
}

fn legal(lines: &[Line], pairs: i64) -> bool {
    lines
        .iter()
        .filter(|a| a.write != 0)
        .all(|a| lines.iter().all(|b| b.safe_after(a, lines, pairs)))
}

// SAFETY: the sole caller is emitted by check_writers below. Each entry
// is fully initialized in an eight-byte-aligned slot in the current JIT
// frame. The pointer and the static length never escape this call.
unsafe extern "C" fn check(ptr: *const Line, len: i64, pairs: i64) -> i64 {
    let lines = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    i64::from(legal(lines, pairs))
}

impl Emitter<'_, '_> {
    pub(super) fn check_writers(
        &mut self,
        indices: &[usize],
        addresses: &[Access],
        spans: &[Span],
        pairs: Value,
    ) -> Option<Value> {
        let bytes = u32::try_from(indices.len() * size_of::<Line>()).ok()?;
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes,
            3,
        ));
        for (k, &i) in indices.iter().enumerate() {
            let usage = &addresses[i].usage;
            let read = usage.first_read.filter(|_| usage.input).unwrap_or(0);
            let write = usage.first_write.unwrap_or(0);
            let first_read = self.b.ins().iconst(I64, read as i64);
            let first_write = self.b.ins().iconst(I64, write as i64);
            let last = self.b.ins().iconst(I64, usage.last_write as i64);
            for (offset, v) in [
                (offset_of!(Line, first), spans[i].first),
                (offset_of!(Line, step), spans[i].step),
                (offset_of!(Line, read), first_read),
                (offset_of!(Line, write), first_write),
                (offset_of!(Line, last), last),
            ] {
                let offset = i32::try_from(k * size_of::<Line>() + offset).ok()?;
                self.b.ins().stack_store(I64, v, slot, offset);
            }
        }
        let ptr = self.b.ins().stack_addr(I64, slot, 0);
        let len = self.b.ins().iconst(I64, indices.len() as i64);
        self.r_api(check as *const (), &[ptr, len, pairs], Some(I64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Assign a unique value for each store. Compare a pair run in
    // scalar order with one using per-lane forwarding and ordered commits.
    fn simulate(lines: &[Line; 3], pairs: i64) -> bool {
        for k in 0..pairs {
            let mut scalar = [0; 64];
            let mut packed = [0; 64];
            let cell = |i: usize, lane| lines[i].at(2 * k + lane) as usize;
            for lane in [0, 1] {
                let mut local = [0; 64];
                for i in [0, 1] {
                    let v = 1 + i * 2 + lane as usize;
                    local[cell(i, lane)] = v;
                    scalar[cell(i, lane)] = v;
                }
                let read = cell(2, lane);
                if scalar[read] != local[read] {
                    return false;
                }
                let v = 5 + lane as usize;
                scalar[read] = v;
            }
            for i in 0..3 {
                for lane in [0, 1] {
                    packed[cell(i, lane)] = 1 + i * 2 + lane as usize;
                }
            }
            if scalar != packed {
                return false;
            }
        }
        true
    }

    #[test]
    fn all_crossings_agree_with_the_pair_schedule() {
        let line = |n: i64, pos| Line {
            first: 20 + n / 5,
            step: n % 5 - 2,
            read: if pos == 4 { 3 } else { 0 },
            write: pos,
            last: pos,
        };
        for i in 0..20 {
            for j in 0..20 {
                for k in 0..20 {
                    let lines = [line(i, 1), line(j, 2), line(k, 4)];
                    for pairs in [1, 2, 5] {
                        assert_eq!(legal(&lines, pairs), simulate(&lines, pairs));
                    }
                }
            }
        }
    }
}
