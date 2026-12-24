//! Dependences for a pair of consecutive iterations. Writable R bindings
//! have private buffers. Within a binding, track each distinct address in
//! source order and check dynamic distances once per loop invocation.
mod affine;
mod effects;

use super::simd::{Alias, Input, Output, Plan, Stream};
use super::{
    Block, DOUBLE, Emitter, Expr, I, I64, InstBuilder, Slot, Stmt, UNBOUND, Value, variable,
};
use affine::{Location, Span, Terms};
pub(super) use effects::{Effects, Selectors};

#[derive(Default)]
struct Usage {
    input: bool,
    first_write: Option<usize>,
    last_read: Option<usize>,
    last_write: usize,
}

impl Usage {
    fn record(&mut self, pos: usize, write: bool) {
        if write {
            self.first_write.get_or_insert(pos);
            self.last_write = pos;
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
    terms: Terms,
    counter: usize,
    selectors: Vec<&'a Stmt>,
}

impl Loop<'_> {
    pub(super) fn cheap_contiguous(&self) -> bool {
        self.plan.operations <= 2 && self.addresses.iter().all(|a| a.location.unit())
    }

    pub(super) fn observe(&mut self, id: usize, position: Value) {
        self.terms.selectors.push((id, position));
    }
}

fn assignments<'a>(body: &'a [Stmt], statements: &mut Vec<&'a Stmt>) -> Option<()> {
    for stmt in body {
        match stmt {
            Stmt::Block(list) => assignments(list, statements)?,
            Stmt::Set(..) => statements.push(stmt),
            _ => return None,
        }
    }
    Some(())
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
        let mut plan = Plan::new(slots)?;
        let mut statements = Vec::new();
        assignments(body, &mut statements)?;
        let mut terms = Terms::new(counter, effects, slots);
        let mut setup = Vec::new();
        let mut index_only = 0u64;
        let mut replay = false;
        for stmt in statements {
            if let Stmt::Set(id, at, rhs) = stmt
                && at.is_empty()
            {
                // Track the definition reaching each subscript. A double
                // temporary may also be used as ordinary packed data.
                let packed = super::simd::arithmetic_cost(rhs, &mut |i, _| {
                    i != counter
                        && self.locals[i].index.is_none()
                        && index_only & (1 << i) == 0
                        && (self.locals[i].kind == DOUBLE || scalars[i].first_write.is_some())
                })
                .is_some();
                if terms.define(self, *id, rhs, packed)? {
                    setup.push(stmt);
                }
                if !packed {
                    index_only |= 1 << id;
                    replay = true;
                    continue;
                }
            }
            plan.scan(std::slice::from_ref(stmt), None, &mut |id, at, write| {
                pos += 1;
                let local = self.locals[id];
                if id == counter || local.index.is_some() || (!write && index_only & (1 << id) != 0)
                {
                    return None;
                }
                if at.is_empty() {
                    if write {
                        index_only &= !(1 << id);
                    }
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
                let location = terms.location(self, at)?;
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
        }
        if !addresses.iter().any(|a| a.usage.first_write.is_some()) {
            return None;
        }
        plan.inputs.resize(slots + addresses.len(), Input::Fresh);
        for (id, usage) in scalars.iter().enumerate() {
            if usage.input {
                plan.inputs[id] = Input::Scalar;
            } else if usage.first_write.is_some() && index_only & (1 << id) == 0 {
                plan.outputs.push((id, id, Output::Last));
            }
        }
        if !replay {
            setup.clear();
        }
        Some(Loop {
            plan,
            addresses,
            terms,
            counter,
            selectors: setup,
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

    fn legal_pairs(
        &mut self,
        plan: &mut Plan,
        addresses: &[Access],
        spans: &[Span],
        count: Value,
        direction: Value,
        lower: Value,
    ) -> Value {
        let pairs = self.b.ins().ushr_imm_s(count, 1);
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
                // The first lane cannot supply an input to the second.
                // A blind write in the second lane is safe when it commits
                // later than the first lane's last write to that cell.
                let hazard = b.usage.input || b.usage.last_write < a.usage.last_write;
                if let Some(distance) = a.location.distance(&b.location) {
                    // Different literal shifts in one column cannot coincide
                    // in the same iteration, even when the direction varies.
                    if hazard {
                        let clear = self.b.ins().icmp_imm_s(I::NotEqual, y.step, distance);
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

    pub(super) fn indexed_prefix(
        &mut self,
        Loop {
            mut plan,
            addresses,
            mut terms,
            counter,
            selectors,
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
        terms.check_definitions(self, index, tail);
        let spans: Vec<_> = addresses
            .iter()
            .map(|a| {
                self.read(a.id);
                terms.span(a.location, self, index, a.id, tail)
            })
            .collect();
        // A selector must survive the entire traversal, including the
        // scalar tail. It can alias a write through either indexing form.
        for (id, position) in terms.selectors {
            for (a, span) in addresses.iter().zip(&spans) {
                if a.id == id && a.usage.first_write.is_some() {
                    let delta = self.b.ins().isub(span.first, position);
                    let clear = self.disjoint(delta, span.step, count);
                    self.loop_test(clear, tail);
                }
            }
        }
        // For descending unit strides, use the lower physical address and
        // reverse both lanes together, even in a mixed-layout expression.
        let direction = if unit {
            stride
        } else {
            self.b.ins().iconst(I64, 1)
        };
        let lower = self.b.ins().smin(direction, zero);
        let safe = self.legal_pairs(&mut plan, &addresses, &spans, count, direction, lower);
        self.loop_test(safe, tail);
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
        // Restore index temporaries with R's scalar types. Every selector
        // reads stable inputs or a preceding definition. The last packed
        // data assignment to the same name must win over an earlier index.
        if !selectors.is_empty() {
            if self.locals[counter].kind == DOUBLE {
                let value = self.b.ins().fcvt_from_sint(super::F64, last);
                self.assign(counter, &[], super::Number(value, DOUBLE))?;
            } else {
                self.locals[counter].index = Some(super::LoopIndex {
                    one_based: last,
                    bound: None,
                });
            }
            for stmt in selectors {
                self.statement(stmt, None)?;
            }
            self.locals[counter].index = None;
        }
        let elements = self.simd_prefix(plan, count, direction)?;
        self.b.def_var(processed, elements);
        self.b.ins().jump(tail, &[]);
        self.b.switch_to_block(tail);
        Some(self.b.use_var(processed))
    }
}
