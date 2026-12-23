//! Dependences for a pair of consecutive iterations. Writable R bindings
//! have private buffers. Within a binding, track each distinct address in
//! source order and check dynamic distances once per loop invocation.
mod affine;
mod effects;

use super::simd::{Input, Output, Plan, Stream};
use super::{
    Block, DOUBLE, Emitter, Expr, I, I64, InstBuilder, Slot, Stmt, UNBOUND, Value, variable,
};
use affine::{Location, Span};
pub(super) use effects::Effects;

#[derive(Default)]
struct Usage {
    input: bool,
    first_write: Option<usize>,
    last_read: Option<usize>,
}

impl Usage {
    fn record(&mut self, pos: usize, write: bool) {
        if write {
            self.first_write.get_or_insert(pos);
        } else {
            self.input |= self.first_write.is_none();
            self.last_read = Some(pos);
        }
    }
}

struct Access {
    id: usize,
    location: Location,
    usage: Usage,
}

pub(super) struct Loop<'a> {
    plan: Plan<'a>,
    addresses: Vec<Access>,
}

impl Emitter<'_, '_> {
    pub(super) fn independent<'a>(&self, counter: usize, body: &'a [Stmt]) -> Option<Loop<'a>> {
        if self.checked_path || self.counts.is_some() {
            return None;
        }
        let effects = Effects::inspect(body);
        let slots = self.locals.len();
        let mut scalars: Vec<_> = (0..slots).map(|_| Usage::default()).collect();
        let mut addresses = Vec::<Access>::new();
        let mut pos = 0;
        let mut plan = Plan::analyze(slots, body, None, |id, at, write| {
            pos += 1;
            let local = self.locals[id];
            if id == counter || local.index.is_some() {
                return None;
            }
            if at.is_empty() {
                let usage = &mut scalars[id];
                usage.record(pos, write);
                if local.buffer.is_some()
                    || (usage.input && effects.writes(id))
                    || !(local.kind == DOUBLE || (local.kind == UNBOUND && !usage.input))
                {
                    return None;
                }
                return Some(id);
            }
            if local.kind != DOUBLE || local.buffer.is_none() {
                return None;
            }
            let location = Location::parse(self, &effects, counter, at)?;
            if write && location.fixed() {
                return None;
            }
            let register = addresses
                .iter()
                .position(|a| a.id == id && a.location == location)
                .unwrap_or_else(|| {
                    addresses.push(Access {
                        id,
                        location,
                        usage: Usage::default(),
                    });
                    addresses.len() - 1
                });
            addresses[register].usage.record(pos, write);
            Some(slots + register)
        })?;
        if !addresses.iter().any(|a| a.usage.first_write.is_some()) {
            return None;
        }
        plan.inputs.resize(slots + addresses.len(), Input::Fresh);
        for (id, usage) in scalars.iter().enumerate() {
            if usage.input {
                plan.inputs[id] = Input::Scalar;
            } else if usage.first_write.is_some() {
                plan.outputs.push((id, id, Output::Last));
            }
        }
        Some(Loop { plan, addresses })
    }

    // Solve a + k * step == 0 for integral 0 <= k < count. A constant
    // distance is common. Avoid division by zero even for an empty prefix.
    fn disjoint(&mut self, a: Value, step: Value, count: Value) -> Value {
        let fixed = self.b.ins().icmp_imm_s(I::Equal, step, 0);
        let one = self.b.ins().iconst(I64, 1);
        let divisor = self.b.ins().select(fixed, one, step);
        let neg = self.b.ins().ineg(a);
        let k = self.b.ins().sdiv(neg, divisor);
        let distance = self.b.ins().imul(k, step);
        let misses = self.b.ins().icmp(I::NotEqual, neg, distance);
        let outside = self.b.ins().icmp(I::UnsignedGreaterThanOrEqual, k, count);
        self.b.ins().bor(misses, outside)
    }

    fn legal_pairs(&mut self, addresses: &[Access], spans: &[Span], count: Value) -> Value {
        let pairs = self.b.ins().ushr_imm_s(count, 1);
        let elements = self.b.ins().ishl_imm_s(pairs, 1);
        let mut safe = self.b.ins().icmp_imm_s(I::NotEqual, pairs, 0);
        for (i, a) in addresses.iter().enumerate() {
            let Some(write) = a.usage.first_write else {
                continue;
            };
            let x = spans[i];
            let distinct = self.b.ins().icmp_imm_s(I::NotEqual, x.step, 0);
            safe = self.b.ins().band(safe, distinct);
            for (j, b) in addresses.iter().enumerate() {
                if i == j || a.id != b.id {
                    continue;
                }
                let y = spans[j];
                // All loads precede all stores within a pair. A write in
                // lane zero must not feed a read or write in lane one.
                // Testing every writer covers both directions for WAW.
                if let Some(distance) = a.location.distance(&b.location) {
                    // Different literal shifts in one column cannot coincide
                    // in the same iteration, even when the direction varies.
                    let clear = self.b.ins().icmp_imm_s(I::NotEqual, y.step, distance);
                    safe = self.b.ins().band(safe, clear);
                    continue;
                }
                let delta = self.b.ins().isub(x.first, y.first);
                let step = self.b.ins().isub(x.step, y.step);
                let parallel = a.location.unit() && b.location.unit();
                let clear = if parallel {
                    self.b.ins().icmp(I::NotEqual, delta, y.step)
                } else {
                    let gap = self.b.ins().isub(delta, y.step);
                    let stride = self.b.ins().ishl_imm_s(step, 1);
                    self.disjoint(gap, stride, pairs)
                };
                safe = self.b.ins().band(safe, clear);
                // Identical expressions already share a register. Distinct
                // expressions may coincide at runtime. A same-lane read
                // is then valid only if it precedes the first write.
                if b.usage.first_write.is_some() || b.usage.last_read.is_some_and(|r| r > write) {
                    let clear = if parallel {
                        self.b.ins().icmp_imm_s(I::NotEqual, delta, 0)
                    } else {
                        self.disjoint(delta, step, elements)
                    };
                    safe = self.b.ins().band(safe, clear);
                }
            }
        }
        safe
    }

    pub(super) fn indexed_prefix(
        &mut self,
        Loop {
            mut plan,
            addresses,
        }: Loop,
        first: Value,
        stride: Value,
        count: Value,
        unit: bool,
    ) -> Option<Value> {
        for (id, input) in plan.inputs.iter().enumerate() {
            if matches!(input, Input::Scalar) {
                self.read(id);
            }
        }
        let k = self.b.ins().iadd_imm_s(count, -1);
        let delta = self.b.ins().imul(k, stride);
        let last = self.b.ins().iadd(first, delta);
        let index = Span {
            first,
            last,
            step: stride,
        };
        // Until the first packed store, a failed proof can leave the whole
        // loop to the checked scalar tail. Execution guards still bail to R.
        let tail = self.b.create_block();
        let zero = self.b.ins().iconst(I64, 0);
        let processed = variable(self.b, zero);
        let spans: Vec<_> = addresses
            .iter()
            .map(|a| {
                self.read(a.id);
                a.location.span(self, index, a.id, tail)
            })
            .collect();
        let safe = self.legal_pairs(&addresses, &spans, count);
        self.loop_test(safe, tail);
        // For descending unit strides, use the lower physical address and
        // reverse both lanes together, even in a mixed-layout expression.
        let direction = if unit {
            stride
        } else {
            self.b.ins().iconst(I64, 1)
        };
        let lower = self.b.ins().smin(direction, zero);
        for (r, (a, span)) in addresses.iter().zip(spans).enumerate() {
            let reg = self.locals.len() + r;
            let id = a.id;
            if a.location.fixed()
                && !addresses
                    .iter()
                    .any(|b| b.id == id && b.usage.first_write.is_some())
            {
                let base = self.element_address(id, span.first);
                let x = self.load_element(id, base);
                plan.inputs[reg] = Input::Packed(self.splat_pair(x.0));
                continue;
            }
            let stream = if unit && a.location.unit() {
                let start = self.b.ins().iadd(span.first, lower);
                Stream {
                    base: self.element_address(id, start),
                    pitch: None,
                }
            } else {
                let step = self.b.ins().imul(span.step, direction);
                let adjustment = self.b.ins().imul(step, lower);
                let start = self.b.ins().iadd(span.first, adjustment);
                let base = self.element_address(id, start);
                let pitch = self.b.ins().imul_imm_s(step, 8);
                Stream {
                    base,
                    pitch: Some(pitch),
                }
            };
            if a.usage.input {
                plan.inputs[reg] = Input::Buffer(stream);
            }
            if a.usage.first_write.is_some() {
                plan.outputs.push((reg, id, Output::Buffer(stream)));
            }
        }
        let elements = self.simd_prefix(plan, count, direction)?;
        self.b.def_var(processed, elements);
        self.b.ins().jump(tail, &[]);
        self.b.switch_to_block(tail);
        Some(self.b.use_var(processed))
    }
}
