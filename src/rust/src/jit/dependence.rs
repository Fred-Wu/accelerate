//! Dependences for a pair of consecutive iterations. Writable R bindings
//! have private buffers. Within a binding, track each distinct address in
//! source order and check dynamic distances once per loop invocation.
mod affine;
mod dyadic;
mod effects;
mod fixed;

use super::simd::{Alias, Input, Output, Plan, Stream};
use super::{
    Block, DOUBLE, Emitter, Expr, F64, I, I64, INTEGER, InstBuilder, Number, Slot, Stmt, UNBOUND,
    Value, variable,
};
use crate::LOGICAL;
use affine::{Location, Span, Terms};
pub(super) use effects::{Effects, Region, Selectors};
use fixed::Fixed;

#[derive(Default)]
struct Usage {
    input: bool,
    first_write: Option<usize>,
    last_write: usize,
    first_read: Option<usize>,
    last_read: Option<usize>,
}

impl Usage {
    fn record(&mut self, pos: usize, write: bool) {
        if write {
            self.first_write.get_or_insert(pos);
            self.last_write = pos;
        } else {
            self.input |= self.first_write.is_none();
            self.first_read.get_or_insert(pos);
            self.last_read = Some(pos);
        }
    }
}

struct Access {
    id: usize,
    location: Location,
    usage: Usage,
}

// A direct element is arbitrary data. Its position is affine, but its
// value cannot participate in an affine subscript proof.
#[derive(Clone, Copy)]
pub(super) enum Induction {
    Integer,
    Double,
    Elements(usize),
}

impl Induction {
    pub(super) fn numeric(kind: i32) -> Self {
        if kind == DOUBLE {
            Self::Double
        } else {
            Self::Integer
        }
    }
}

pub(super) struct Loop<'a> {
    plan: Plan<'a>,
    addresses: Vec<Access>,
    terms: Terms<'a>,
    counter: usize,
}

impl Emitter<'_, '_> {
    pub(super) fn independent<'a>(
        &self,
        counter: usize,
        induction: Induction,
        body: &'a [Stmt],
    ) -> Option<Loop<'a>> {
        if self.checked_path || self.counts.is_some() {
            return None;
        }
        let effects = Effects::inspect(body);
        let slots = self.locals.len();
        let mut scalars: Vec<_> = (0..slots).map(|_| Usage::default()).collect();
        let mut kinds: Vec<_> = self
            .locals
            .iter()
            .map(|l| if l.index.is_some() { INTEGER } else { l.kind })
            .collect();
        kinds[counter] = match induction {
            Induction::Integer => INTEGER,
            Induction::Double => DOUBLE,
            Induction::Elements(src) => self.locals[src].kind,
        };
        let fixed = Fixed::new(body, effects.with_counter(counter), slots);
        let expressions = fixed.expressions();
        let mut terms = Terms::new(counter, effects, slots, fixed, induction);
        let mut addresses = Vec::<Access>::new();
        let mut pos = 0;
        let mut plan = Plan::build(
            slots,
            body,
            None,
            Some(&expressions),
            |id, at, assignment| {
                pos += 1;
                let write = assignment.is_some();
                if let Some((rhs, _)) = assignment {
                    terms.capture(self, rhs)?;
                }
                let local = self.locals[id];
                if at.is_empty() {
                    let usage = &mut scalars[id];
                    usage.record(pos, write);
                    if local.buffer.is_some() || (usage.input && effects.writes(id)) {
                        return None;
                    }
                    if let Some((rhs, kind)) = assignment {
                        if id == counter
                            || local.index.is_some()
                            || (kinds[id] != UNBOUND && kinds[id] != kind)
                        {
                            return None;
                        }
                        terms.define(self, id, rhs);
                        kinds[id] = kind;
                    }
                    let numeric = matches!(kinds[id], DOUBLE | INTEGER);
                    let logical =
                        kinds[id] == LOGICAL && (id == counter || usage.first_write.is_some());
                    return (numeric || logical).then_some((id, kinds[id]));
                }
                let location = terms.location(self, at)?;
                if local.buffer.is_none()
                    || !(local.kind == DOUBLE
                        || (local.kind == INTEGER && location.fixed() && !effects.writes(id)))
                {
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
                Some((slots + register, local.kind))
            },
        )?;
        if !addresses.iter().any(|a| a.usage.first_write.is_some())
            && !scalars.iter().any(|s| s.first_write.is_some())
        {
            return None;
        }
        plan.inputs.resize(slots + addresses.len(), Input::Fresh);
        for (id, usage) in scalars.iter().enumerate() {
            if usage.input {
                plan.inputs[id] = Input::Scalar;
            } else if usage.first_write.is_some() {
                plan.outputs.push((id, id, Output::Last(kinds[id])));
            }
        }
        Some(Loop {
            plan,
            addresses,
            terms,
            counter,
        })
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

    // A read before the first syntactically identical store can still
    // be supplied by a preceding store through another expression. Equal
    // starts and strides establish this for every iteration of the loop.
    fn forwarded_inputs(&mut self, addresses: &[Access], spans: &[Span]) -> Vec<Option<Value>> {
        let mut supplied = vec![None; addresses.len()];
        for (j, b) in addresses.iter().enumerate() {
            let Some(read) = b.usage.first_read.filter(|_| b.usage.input) else {
                continue;
            };
            for (i, a) in addresses.iter().enumerate() {
                if a.id != b.id
                    || !a.usage.first_write.is_some_and(|w| w < read)
                    || a.location.distance(&b.location).is_some()
                {
                    continue;
                }
                let same_start = self.b.ins().icmp(I::Equal, spans[i].first, spans[j].first);
                let same_step = self.b.ins().icmp(I::Equal, spans[i].step, spans[j].step);
                let same = self.b.ins().band(same_start, same_step);
                supplied[j] = Some(match supplied[j] {
                    Some(any) => self.b.ins().bor(any, same),
                    None => same,
                });
            }
        }
        supplied
    }

    fn legal_pairs(
        &mut self,
        plan: &mut Plan,
        addresses: &[Access],
        spans: &[Span],
        count: Value,
        direction: Value,
        lower: Value,
    ) -> Value {
        let supplied = self.forwarded_inputs(addresses, spans);
        let pairs = self.b.ins().ushr_imm_s(count, 1);
        let mut safe = self.b.ins().icmp_imm_s(I::NotEqual, pairs, 0);
        for (i, a) in addresses.iter().enumerate() {
            let Some(write) = a.usage.first_write else {
                continue;
            };
            let x = spans[i];
            if a.usage.input {
                let distinct = self.b.ins().icmp_imm_s(I::NotEqual, x.step, 0);
                let clear = if let Some(defined) = supplied[i] {
                    self.b.ins().bor(distinct, defined)
                } else {
                    distinct
                };
                safe = self.b.ins().band(safe, clear);
            }
            for (j, b) in addresses.iter().enumerate() {
                if i == j || a.id != b.id {
                    continue;
                }
                let y = spans[j];
                // The first lane cannot supply an input to the second.
                // A blind write in the second lane is safe when it commits
                // later than the first lane's last write to that cell.
                let waw = b.usage.first_write.is_some() && b.usage.last_write < a.usage.last_write;
                let hazard = b.usage.input || waw;
                if let Some(distance) = a.location.distance(&b.location) {
                    // Different literal shifts in one column cannot coincide
                    // in the same iteration, even when the direction varies.
                    if hazard {
                        let mut clear = self.b.ins().icmp_imm_s(I::NotEqual, y.step, distance);
                        if !waw && let Some(defined) = supplied[j] {
                            clear = self.b.ins().bor(clear, defined);
                        }
                        safe = self.b.ins().band(safe, clear);
                    }
                    continue;
                }
                let delta = self.b.ins().isub(x.first, y.first);
                let step = self.b.ins().isub(x.step, y.step);
                let parallel = a.location.unit() && b.location.unit();
                if hazard {
                    let clear = if parallel {
                        self.b.ins().icmp(I::NotEqual, delta, y.step)
                    } else {
                        let gap = self.b.ins().isub(delta, y.step);
                        let stride = self.b.ins().ishl_imm_s(step, 1);
                        self.disjoint(gap, stride, pairs)
                    };
                    // If A is fixed, A(0) == B(1) implies A(1) == B(1).
                    // A store before B's first read therefore supplies it
                    // in both lanes, and the last store still wins.
                    let mut clear = clear;
                    if !b.usage.input || b.usage.first_read.is_some_and(|r| write < r) {
                        let fixed = self.b.ins().icmp_imm_s(I::Equal, x.step, 0);
                        clear = self.b.ins().bor(clear, fixed);
                    }
                    if let Some(mut defined) = supplied[j] {
                        if waw {
                            let fixed = self.b.ins().icmp_imm_s(I::Equal, x.step, 0);
                            defined = self.b.ins().band(defined, fixed);
                        }
                        clear = self.b.ins().bor(clear, defined);
                    }
                    safe = self.b.ins().band(safe, clear);
                }
                // Different expressions may address the same cell within
                // an iteration. Forward only to subsequent reads. Ordering
                // the final stores by their last definition resolves WAW.
                if b.usage.last_read.is_some_and(|r| r > write) {
                    let alias = if parallel {
                        Alias::Parallel(self.b.ins().icmp_imm_s(I::Equal, delta, 0))
                    } else {
                        let step = self.b.ins().imul(step, direction);
                        let adjustment = self.b.ins().imul(step, lower);
                        let gap = self.b.ins().iadd(delta, adjustment);
                        Alias::Crossing { gap, step }
                    };
                    let slots = self.locals.len();
                    plan.forwards.push((slots + i, slots + j, alias));
                }
            }
        }
        safe
    }

    fn check_selectors(
        &mut self,
        selectors: &[(usize, Value)],
        addresses: &[Access],
        spans: &[Span],
        count: Value,
        fallback: Block,
    ) {
        for &(id, pos) in selectors {
            for (a, span) in addresses.iter().zip(spans) {
                if a.id == id && a.usage.first_write.is_some() {
                    let distance = self.b.ins().isub(span.first, pos);
                    let clear = self.disjoint(distance, span.step, count);
                    self.loop_test(clear, fallback);
                }
            }
        }
    }

    // A bound read from a writable buffer can be used for the trip count
    // only if it and every selector used by the writes remain untouched.
    pub(super) fn check_counted_selectors(
        &mut self,
        selectors: &Selectors,
        mut pairs: Loop,
        range: (Value, Value, Value),
        count: Value,
        general: Block,
    ) -> Option<()> {
        let (first, last, step) = range;
        let index = Span { first, last, step };
        let real_pair = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, count, 1);
        self.loop_test(real_pair, general);
        let spans: Vec<_> = pairs
            .addresses
            .iter()
            .map(|a| pairs.terms.span(a.location, self, index, a.id, general))
            .collect::<Option<_>>()?;
        for &(id, at) in &selectors.0 {
            pairs
                .terms
                .selectors
                .push((id, self.element_index(id, at)?));
        }
        self.check_selectors(
            &pairs.terms.selectors,
            &pairs.addresses,
            &spans,
            count,
            general,
        );
        Some(())
    }

    pub(super) fn indexed_prefix(
        &mut self,
        Loop {
            mut plan,
            addresses,
            mut terms,
            counter,
        }: Loop,
        first: Value,
        stride: Value,
        count: Value,
        unit: bool,
        origin: Option<Value>,
    ) -> Option<Value> {
        for (id, input) in plan.inputs.iter_mut().enumerate() {
            if matches!(input, Input::Scalar) && id != counter {
                if let Some(i) = self.locals[id].index {
                    let x = self.b.ins().fcvt_from_sint(F64, i.one_based);
                    *input = Input::Packed(self.splat_pair(x));
                } else {
                    self.read(id);
                    if self.locals[id].may_be_missing() {
                        let x = self.scalar_value(self.locals[id]);
                        self.require_value(Number(x, self.locals[id].kind));
                    }
                }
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
        // A single point gives no bound on intermediate differences.
        // Establish a real pair before computing or dividing any strides.
        let pair = self.b.ins().icmp_imm_s(I::UnsignedGreaterThan, count, 1);
        self.loop_test(pair, tail);
        let spans: Vec<_> = addresses
            .iter()
            .map(|a| {
                self.read(a.id);
                terms.span(a.location, self, index, a.id, tail)
            })
            .collect::<Option<_>>()?;
        // For descending unit strides, use the lower physical address and
        // reverse both lanes together, even in a mixed-layout expression.
        let direction = if unit {
            stride
        } else {
            self.b.ins().iconst(I64, 1)
        };
        let lower = self.b.ins().smin(direction, zero);
        plan.prepare_scalars(self, |e, expr, kind| {
            if let Some(id) = terms.fixed.lookup(expr) {
                let value = terms.fixed.evaluate(id, e, &mut terms.selectors)?;
                if value.1 != kind {
                    return None;
                }
                Some(Input::Packed(e.splat_pair(value.0)))
            } else {
                let (span, ticks) = terms.prepared(e, expr, index, tail)?;
                let step = e.b.ins().imul(span.step, direction);
                let adjustment = e.b.ins().imul(step, lower);
                let first = e.b.ins().iadd(span.first, adjustment);
                Some(Input::Counter {
                    first,
                    step,
                    origin: None,
                    ticks,
                })
            }
        })?;
        self.check_selectors(&terms.selectors, &addresses, &spans, count, tail);
        let safe = self.legal_pairs(&mut plan, &addresses, &spans, count, direction, lower);
        self.loop_test(safe, tail);
        if let Induction::Elements(source) = terms.induction {
            let kind = self.locals[source].kind;
            let base = self.element_address(source, first);
            plan.inputs[counter] = if kind == DOUBLE {
                Input::Buffer(Stream { base, pitch: None })
            } else {
                Input::Elements {
                    base,
                    source,
                    used: matches!(plan.inputs[counter], Input::Scalar),
                }
            };
            plan.outputs.push((counter, counter, Output::Last(kind)));
        } else if matches!(plan.inputs[counter], Input::Scalar) {
            let step = self.b.ins().imul(stride, direction);
            let adjustment = self.b.ins().imul(step, lower);
            let first = self.b.ins().iadd(first, adjustment);
            plan.inputs[counter] = Input::Counter {
                first,
                step,
                origin,
                ticks: matches!(terms.induction, Induction::Double),
            };
        }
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
                if x.1 == INTEGER {
                    self.require_value(x);
                }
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
        // A later write must win even when different streams overlap in
        // only one lane. Each stream holds its final value for that lane.
        let slots = self.locals.len();
        plan.outputs.sort_by_key(|&(reg, _, _)| {
            if reg < slots {
                0
            } else {
                addresses[reg - slots].usage.last_write
            }
        });
        let elements = self.simd_prefix(plan, count, direction)?;
        self.b.def_var(processed, elements);
        self.b.ins().jump(tail, &[]);
        self.b.switch_to_block(tail);
        Some(self.b.use_var(processed))
    }
}
