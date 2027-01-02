//! Dependences for a pair of consecutive iterations. Writable R bindings
//! have private buffers. Within a binding, track each distinct address in
//! source order and check dynamic distances once per loop invocation.
mod affine;
mod selectors;
mod uniform;
use super::sequence::Items;
use super::simd::{Alias, Indirect, Input, Output, Plan, Selector, Stream};
use super::{
    Block, DOUBLE, Emitter, Expr, I, I64, InstBuilder, Slot, Stmt, UNBOUND, Value, variable,
};
use crate::ir::{Effects, Fold, Op};
use crate::{INTEGER, LOGICAL};
use affine::{Location, Span, Terms};

#[derive(Default)]
struct Usage {
    input: bool,
    read_outside_fold: bool,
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
    partition: Option<(usize, super::jam::Slice)>,
    usage: Usage,
    indices: affine::Indices,
}

impl Access {
    fn indirect(&self) -> bool {
        self.indices != [None; 2]
    }

    fn separate(&self, other: &Self) -> bool {
        self.id != other.id
            || matches!((&self.partition, &other.partition),
            (Some((axis, p)), Some((other, q))) if axis == other && p != q)
    }
}

enum Choice<'a> {
    Condition(&'a Expr),
    ScanStep(i64),
}

pub(super) struct Loop<'a> {
    uniform: Option<uniform::Version<'a>>,
    plan: Plan<'a>,
    alternatives: Vec<(Choice<'a>, Loop<'a>)>,
    addresses: Vec<Access>,
    cells: Vec<(usize, Location)>,
    terms: Terms,
    counter: usize,
    pub(super) values: Option<(Items, Value)>,
    selectors: Vec<&'a Stmt>,
    scan: Option<(usize, Location, &'a Op, bool)>,
}

impl Loop<'_> {
    pub(super) fn cheap_contiguous(&self) -> bool {
        self.alternatives.is_empty()
            && self.plan.folds.is_empty()
            && self.plan.operations <= 2
            && self
                .addresses
                .iter()
                .all(|a| !a.indirect() && a.location.unit())
    }

    pub(super) fn observe(&mut self, id: usize, position: Value) {
        self.terms.selectors.push((id, position));
        if let Some(other) = self.uniform.as_mut().and_then(|v| v.other.as_mut()) {
            other.observe(id, position);
        }
        for (_, other) in &mut self.alternatives {
            other.observe(id, position);
        }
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
        // Both branches must be eligible on their own. Test only after
        // the loop has entered, before inspecting either branch's data.
        let mut single = body;
        while let [Stmt::Block(stmts)] = single {
            single = stmts;
        }
        if let [Stmt::If(test, yes, Some(no))] = single
            && Effects::inspect(body).with_counter(counter).invariant(test)
            && let [Stmt::Set(a, at, _)] = crate::ir::statements(yes)
            && let [Stmt::Set(b, bt, _)] = crate::ir::statements(no)
            && a == b
            && !at.is_empty()
            && !bt.is_empty()
        {
            let mut left = self.paired_body(counter, std::slice::from_ref(yes), None)?;
            let right = self.paired_body(counter, std::slice::from_ref(no), None)?;
            left.alternatives.push((Choice::Condition(test), right));
            return Some(left);
        }
        self.paired_body(counter, body, None)
    }

    pub(super) fn paired_body<'a>(
        &self,
        counter: usize,
        body: &'a [Stmt],
        values: Option<(Items, Value)>,
    ) -> Option<Loop<'a>> {
        let mut single = body;
        while let [Stmt::Block(stmts)] = single {
            single = stmts;
        }
        let mut fallback = None;
        for mut version in uniform::Version::eligible(self, counter, single, values) {
            if let Some(mut plan) =
                self.analyze_pairs(counter, body, values, 0, Some(&version.guard))
            {
                version.other = fallback.map(Box::new);
                plan.uniform = Some(version);
                fallback = Some(plan);
            }
        }
        fallback.or_else(|| self.analyze_pairs(counter, body, values, 0, None))
    }

    fn analyze_pairs<'a>(
        &self,
        counter: usize,
        body: &'a [Stmt],
        values: Option<(Items, Value)>,
        skip: usize,
        uniform: Option<&crate::ir::uniform::Guard<'a>>,
    ) -> Option<Loop<'a>> {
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
        // Both branches can reuse the value already loaded by the test.
        // A skipped store must not evaluate an extra subscript or argument.
        let mut single = body;
        while let [Stmt::Block(stmts)] = single {
            single = stmts;
        }
        // For the whole body, a next that skips one store is the
        // complement of a conditional store. Counted loops rule out a
        // transfer that could skip a step or an exit test.
        let skips_store = |stmt: &Stmt| matches!(crate::ir::statements(stmt), [Stmt::Next]);
        let selection = match single {
            [Stmt::If(test, yes, None), store] if skips_store(yes) => {
                Some((test, store, None, true))
            }
            [Stmt::If(test, yes, Some(no))] if skips_store(yes) => {
                Some((test, no.as_ref(), None, true))
            }
            [Stmt::If(test, yes, no)] => Some((
                test,
                yes.as_ref(),
                no.as_deref().filter(|s| !skips_store(s)),
                false,
            )),
            _ => None,
        };
        let mut condition = None;
        if let Some(guard) = &uniform {
            statements.extend_from_slice(&guard.body);
        } else if let Some((test, yes, no, invert)) = selection {
            let [yes @ Stmt::Set(dst, out, rhs)] = crate::ir::statements(yes) else {
                return None;
            };
            let mut already_indexed = false;
            crate::ir::arithmetic(test, Some(&mut 0), &mut |_, at| {
                already_indexed |= crate::ir::same_cell(out, at);
                true
            })?;
            if out.is_empty() || !(already_indexed || out.iter().all(|x| {
                matches!(x, Expr::Literal(..)) ||
                matches!(x, Expr::Scalar(i) if *i == counter || self.locals[*i].index.is_some())
            })) {
                return None;
            }
            let other = match no {
                Some(stmt) => {
                    let [Stmt::Set(id, indices, x)] = crate::ir::statements(stmt) else {
                        return None;
                    };
                    if id != dst || !crate::ir::same_cell(out, indices) {
                        return None;
                    }
                    Some(x)
                }
                None if self.locals[*dst].role & crate::FILLS == 0 => None,
                None => return None,
            };
            plan.selection = Some((rhs, other));
            plan.invert = invert;
            condition = Some(test);
            statements.push(yes);
        } else {
            assignments(body, &mut statements)?;
        }
        // An element value is data, never an affine index.
        let mut terms = Terms::new(
            values.is_none().then_some(counter),
            effects.with_counter(counter),
            slots,
        );
        let mut cells = Vec::new();
        // Keep one statement per independent chain. Other reads of
        // the accumulator or a saved intermediate require scalar order.
        let mut assigned = 0u64;
        let mut folds = 0u64;
        let mut saved = 0u64;
        let mut updates = vec![None; statements.len()];
        let mut consumed = vec![false; statements.len()];
        for (i, &stmt) in statements.iter().enumerate() {
            if consumed[i] {
                continue;
            }
            let Stmt::Set(id, _, _) = stmt else {
                return None;
            };
            let candidate = Fold::chain(&statements[i..]).filter(|f| {
                condition.is_none()
                    && f.id != counter
                    && matches!(self.locals[f.id].kind, DOUBLE | INTEGER | LOGICAL)
                    && if f.at.is_empty() {
                        assigned & (1 << f.id) == 0
                    } else {
                        terms
                            .location(self, f.at)
                            .is_some_and(|location| location.fixed())
                    }
            });
            let Some(mut fold) = candidate else {
                assigned |= 1 << id;
                updates[i] = Some((*id, stmt));
                continue;
            };
            let mut private = 0u64;
            for &(id, _) in &fold.saves {
                let bit = 1 << id;
                if id == counter
                    || id == fold.id
                    || (assigned | private) & bit != 0
                    || self.locals[id].buffer.is_some()
                    || self.locals[id].index.is_some()
                {
                    return None;
                }
                private |= bit;
                plan.outputs.push((id, id, Output::Last));
            }
            if !fold.at.is_empty() {
                // Distinct fixed cells use private registers. Guard their
                // physical addresses before the first packed iteration.
                cells.push((fold.id, terms.location(self, fold.at)?));
                fold.id = slots + cells.len() - 1;
                if fold.id >= 64 {
                    return None;
                }
            }
            for &offset in &fold.members {
                if std::mem::replace(&mut consumed[i + offset], true) {
                    return None;
                }
            }
            let last = i + fold.members.last()?;
            saved |= private;
            folds |= 1 << fold.id;
            assigned |= private | (1 << fold.id);
            updates[last] = Some((fold.id, statements[last]));
            plan.folds.push(fold);
        }
        let ordered = folds != 0;
        if values.is_some() && !ordered {
            return None;
        }
        let mut setup = Vec::new();
        let mut index_only = 0u64;
        let mut replay = false;
        let registers = slots + cells.len();
        let mut scan = None;
        let mut alternatives = Vec::new();
        let mut completed = 0u64;
        for (id, stmt) in updates.into_iter().flatten() {
            let Stmt::Set(_, indices, rhs) = stmt else {
                return None;
            };
            let reduction = folds & (1 << id) != 0;
            if saved & (1 << id) != 0
                || (reduction && id < slots && scalars[id].first_write.is_some())
            {
                return None;
            }
            if indices.is_empty() && !reduction {
                // Track the definition reaching each subscript. A numeric
                // temporary may also be used as ordinary packed data.
                let packed = ordered
                    || crate::ir::arithmetic(rhs, Some(&mut 0), &mut |i, _| {
                        i != counter
                            && self.locals[i].index.is_none()
                            && index_only & (1 << i) == 0
                            && (matches!(self.locals[i].kind, DOUBLE | INTEGER | LOGICAL)
                                || scalars[i].first_write.is_some())
                    })
                    .is_some();
                if terms.define(self, id, rhs, packed)? {
                    setup.push(stmt);
                }
                if !packed {
                    index_only |= 1 << id;
                    replay = true;
                    continue;
                }
            }
            // In a cumulative update, the old value comes from exactly
            // one preceding cell. Check the physical relation at run time.
            let mut rhs = condition.unwrap_or(rhs);
            if !reduction
                && condition.is_none()
                && statements.len() == 1
                && !indices.is_empty()
                && self.locals[id].kind == DOUBLE
                && let Expr::Binary(op, a, b) = rhs
                && op.arithmetic()
                && let Some(output) = terms.location(self, indices)
            {
                for (n, (previous, term)) in [(a, b), (b, a)].into_iter().enumerate().skip(skip) {
                    if let Expr::Element(src, at) = previous.as_ref()
                        && *src == id
                        && let Some(input) = terms.location(self, at)
                        && let Some(step) = output.scan_step(&input)
                    {
                        // At most two neighbours can be candidates. Keep the
                        // independent plan for lookahead and non-unit steps.
                        let other = self.analyze_pairs(counter, body, values, n + 1, None)?;
                        alternatives.push((Choice::ScanStep(step), other));
                        scan = Some((id, input, op, n == 1));
                        rhs = term;
                        break;
                    }
                }
            }
            let mut uses_prefix = false;
            plan.scan_value(id, indices, rhs, true, &mut |id, at, write| {
                // Only completed recurrences expose an ordered value per
                // lane. Other terms and all subscripts keep the usual checks.
                if !write && at.is_empty() && completed & (1 << id) != 0 {
                    uses_prefix = true;
                    return Some(id);
                }
                if id >= slots {
                    return write.then_some(id);
                }
                pos += 1;
                let local = self.locals[id];
                if (id == counter || local.index.is_some()) && ordered && !write && at.is_empty() {
                    scalars[id].input = true;
                    return Some(id);
                }
                if id == counter
                    || local.index.is_some()
                    || (!write && (index_only | folds | saved) & (1 << id) != 0)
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
                        || !(local.kind == DOUBLE
                            || (local.kind == UNBOUND && !usage.input)
                            || matches!(local.kind, INTEGER | LOGICAL))
                    {
                        return None;
                    }
                    return Some(id);
                }
                if !matches!(local.kind, DOUBLE | INTEGER | LOGICAL) || local.buffer.is_none() {
                    return None;
                }
                let (location, indices) = terms.indexed(self, at)?;
                if write && location.fixed() && indices == [None; 2] {
                    return None;
                }
                let register = addresses
                    .iter()
                    .position(|a| a.id == id && a.location == location && a.indices == indices)
                    .unwrap_or_else(|| {
                        addresses.push(Access {
                            indices,
                            partition: self.panel.partition(at),
                            id,
                            location,
                            usage: Usage::default(),
                        });
                        addresses.len() - 1
                    });
                addresses[register].usage.record(pos, write);
                addresses[register].usage.read_outside_fold |= !write && !reduction;
                Some(registers + register)
            })?;
            plan.uses_prefix |= uses_prefix;
            if matches!(plan.selection, Some((_, None))) {
                addresses
                    .iter_mut()
                    .find(|a| a.usage.first_write.is_some())?
                    .usage
                    .input = true;
            }
            if reduction && id < slots {
                completed |= 1 << id;
            }
        }
        // Within an indirect destination, only identical views may share
        // a register. Distinct bindings have separate private storage.
        for a in addresses
            .iter()
            .filter(|a| a.indirect() && effects.writes(a.id))
        {
            if a.usage.first_write.is_none()
                || plan.selection.is_some()
                || addresses.iter().filter(|b| b.id == a.id).count() != 1
                || cells.iter().any(|&(id, _)| id == a.id)
            {
                return None;
            }
        }
        // In "for (v in x)" a read of v also consumes one input stream.
        // Computed sequence values and unused counters have no such load.
        let elements = matches!(values, Some((Items::Elements(_), _))) && scalars[counter].input;
        let streams = addresses.len() + usize::from(elements);
        if !crate::ir::cost::worth_packing(self.single_span, plan.operations, streams)
            || (!ordered && !addresses.iter().any(|a| a.usage.first_write.is_some()))
        {
            return None;
        }
        plan.inputs
            .resize(registers + addresses.len(), Input::Fresh);
        for (id, usage) in scalars.iter().enumerate() {
            if usage.input {
                plan.inputs[id] = Input::Scalar;
            } else if usage.first_write.is_some()
                && index_only & (1 << id) == 0
                && !plan.folds.iter().any(|f| f.id == id)
            {
                plan.outputs.push((id, id, Output::Last));
            }
        }
        if !replay {
            setup.clear();
        }
        if uniform.is_some() && (!ordered || !alternatives.is_empty()) {
            return None;
        }
        Some(Loop {
            uniform: None,
            alternatives,
            plan,
            addresses,
            cells,
            terms,
            counter,
            values,
            selectors: setup,
            scan,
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
            if a.indirect() {
                // Check the actual pair just before its first access.
                continue;
            }
            let x = spans[i];
            let distinct = self.b.ins().icmp_imm_s(I::NotEqual, x.step, 0);
            safe = self.b.ins().band(safe, distinct);
            for (j, b) in addresses.iter().enumerate() {
                if i == j || a.separate(b) {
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
        mut traversal: Loop,
        first: Value,
        stride: Value,
        count: Value,
        unit: bool,
    ) -> Option<Value> {
        if let Some(guard) = traversal.uniform.take() {
            return guard.prefix(self, traversal, first, stride, count, unit);
        }
        if let Some((choice, mut other)) = traversal.alternatives.pop() {
            other.values = traversal.values;
            let condition = match choice {
                Choice::Condition(test) => self.condition(test)?,
                Choice::ScanStep(step) => self.b.ins().icmp_imm_s(I::Equal, stride, step),
            };
            let left = self.b.create_block();
            let right = self.b.create_block();
            let done = self.b.create_block();
            self.b.append_block_param(done, I64);
            self.b.ins().brif(condition, left, &[], right, &[]);
            for (block, arm) in [(left, traversal), (right, other)] {
                self.b.switch_to_block(block);
                let n = self.indexed_prefix(arm, first, stride, count, unit)?;
                self.b.ins().jump(done, &[n.into()]);
            }
            self.b.switch_to_block(done);
            return Some(self.b.block_params(done)[0]);
        }
        let Loop {
            mut plan,
            addresses,
            cells,
            mut terms,
            counter,
            values,
            selectors,
            scan,
            ..
        } = traversal;
        for (id, input) in plan.inputs.iter().take(self.locals.len()).enumerate() {
            let local = self.locals[id];
            if plan.sizes & (1 << id) != 0 {
                local.buffer?;
                self.read(id);
            }
            if matches!(input, Input::Scalar) && id != counter && local.index.is_none() {
                self.read(id);
                if local.may_be_missing() {
                    let value = self.scalar_value(local);
                    self.require_value(super::Number::fixed(value, local.kind));
                }
            }
        }
        for fold in &plan.folds {
            if fold.id < self.locals.len() {
                self.read(fold.id);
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
                // Reading a private copy to preserve a skipped cell must
                // not force or replace the destination promise.
                if a.usage.last_read.is_some() || !matches!(plan.selection, Some((_, None))) {
                    self.read(a.id);
                }
                terms.span(a.location, self, index, a.id, tail)
            })
            .collect();
        if let Some((id, from, op, reversed)) = scan {
            let dest = addresses
                .iter()
                .position(|a| a.id == id && a.usage.first_write.is_some())?;
            let output = spans[dest];
            let input = terms.span(from, self, index, id, tail);
            let next = self.b.ins().iadd(input.first, input.step);
            for (a, b) in [(output.first, next), (output.step, input.step)] {
                let equal = self.b.ins().icmp(I::Equal, a, b);
                self.loop_test(equal, tail);
            }
            let addr = self.element_address(id, input.first);
            let seed = self.load_element(id, addr);
            plan.scan = Some((variable(self.b, seed.0), op, reversed));
        }
        let real = self.locals.len();
        let mut fixed = Vec::new();
        for (id, location) in cells {
            self.read(id);
            let pos = terms.span(location, self, index, id, tail).first;
            for &(other, prior, _) in &fixed {
                if id == other {
                    let distinct = self.b.ins().icmp(I::NotEqual, pos, prior);
                    self.loop_test(distinct, tail);
                }
            }
            // A running total may share its vector with the input,
            // provided no row reads or writes the accumulator cell.
            for (a, span) in addresses.iter().zip(&spans) {
                if a.id == id {
                    let delta = self.b.ins().isub(span.first, pos);
                    let clear = self.disjoint(delta, span.step, count);
                    self.loop_test(clear, tail);
                }
            }
            let address = self.element_address(id, pos);
            fixed.push((id, pos, address));
        }
        // Set up each independent index stream once. Validate the
        // matrix row and column separately before forming a flat offset.
        let direction = if unit {
            stride
        } else {
            self.b.ins().iconst(I64, 1)
        };
        let lower = self.b.ins().smin(direction, zero);
        let stream = |e: &mut Self, id, span: Span| {
            let step = e.b.ins().imul(span.step, direction);
            let adjustment = e.b.ins().imul(step, lower);
            let start = e.b.ins().iadd(span.first, adjustment);
            let base = e.element_address(id, start);
            let width = if e.locals[id].kind == DOUBLE { 8 } else { 4 };
            let pitch = Some(e.b.ins().imul_imm_s(step, width));
            Stream { base, pitch }
        };
        for (r, (a, &span)) in addresses
            .iter()
            .zip(&spans)
            .enumerate()
            .filter(|(_, (a, _))| a.indirect())
        {
            let mut axes = Vec::new();
            for (d, &axis) in a.indices.iter().enumerate() {
                let Some((id, location)) = axis else { continue };
                self.read(id);
                let indices = terms.span(location, self, index, id, tail);
                let limit = self.dim(a.id, a.location.dimension(d));
                let width = if self.locals[a.id].kind == DOUBLE {
                    8
                } else {
                    4
                };
                let scale = if d == 0 {
                    self.b.ins().iconst(I64, width)
                } else {
                    let rows = self.dim(a.id, a.location.dimension(0));
                    self.b.ins().imul_imm_s(rows, width)
                };
                axes.push(Selector {
                    stream: stream(self, id, indices),
                    double: self.locals[id].kind == DOUBLE,
                    limit,
                    scale,
                });
            }
            let pos = plan.indirect.len();
            let reg = real + fixed.len() + r;
            plan.indirect.push(Indirect {
                id: a.id,
                base: stream(self, a.id, span),
                axes,
                destination: None,
            });
            if a.usage.input {
                plan.inputs[reg] = Input::Gather(pos);
            }
            if a.usage.first_write.is_some() {
                plan.outputs.push((reg, a.id, Output::Scatter(pos)));
            }
        }
        // A selector must survive the entire traversal, including the
        // scalar tail. It can alias a write through either indexing form.
        for (id, position) in terms.selectors {
            for &(other, pos, _) in &fixed {
                if id == other {
                    let distinct = self.b.ins().icmp(I::NotEqual, pos, position);
                    self.loop_test(distinct, tail);
                }
            }
            for (a, span) in addresses.iter().zip(&spans) {
                if a.id == id && a.usage.first_write.is_some() {
                    if a.indirect() {
                        self.b.ins().jump(tail, &[]);
                        self.b.switch_to_block(tail);
                        return Some(self.b.use_var(processed));
                    }
                    let delta = self.b.ins().isub(span.first, position);
                    let clear = self.disjoint(delta, span.step, count);
                    self.loop_test(clear, tail);
                }
            }
        }
        let clean = self.b.ins().iconst(super::I32, 0);
        for &(id, _, address) in &fixed {
            let seed = self.load_element(id, address);
            self.require_value(seed);
            self.locals.push(super::Local::new(self.b, 0, seed, clean));
        }
        let safe = self.legal_pairs(&mut plan, &addresses, &spans, count, direction, lower);
        self.loop_test(safe, tail);
        if matches!(plan.inputs[counter], Input::Scalar) {
            plan.inputs[counter] = if let Some((Items::Elements(source), _)) = values {
                let kind = self.locals[source].kind;
                let base = self.element_address(source, first);
                if kind == DOUBLE {
                    Input::Buffer(Stream { base, pitch: None })
                } else {
                    Input::Narrow(
                        Stream {
                            base,
                            pitch: Some(self.b.ins().iconst(I64, 4)),
                        },
                        kind,
                    )
                }
            } else if let Some((steps, start)) = values {
                Input::Steps(steps, start)
            } else {
                let step = self.b.ins().imul(stride, direction);
                let adjustment = self.b.ins().imul(step, lower);
                let first = self.b.ins().iadd(first, adjustment);
                let kind = if self.locals[counter].kind == DOUBLE {
                    DOUBLE
                } else {
                    INTEGER
                };
                Input::Row { first, step, kind }
            };
        }
        for (r, (a, span)) in addresses.iter().zip(spans).enumerate() {
            let reg = self.locals.len() + r;
            let id = a.id;
            if a.indirect() {
                continue;
            }
            if self.locals[id].kind != DOUBLE {
                let stream = stream(self, id, span);
                if a.usage.input {
                    plan.inputs[reg] = Input::Narrow(stream, self.locals[id].kind);
                }
                if a.usage.first_write.is_some() {
                    plan.outputs.push((reg, id, Output::Buffer(stream)));
                }
                continue;
            }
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
                stream(self, id, span)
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
                self.assign(counter, &[], super::Number::fixed(value, DOUBLE))?;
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
        // Pair independence alone cannot justify changing the order of
        // whole blocks. Require a distinct contiguous stream per output,
        // with no other access to its partition and no ordered fold.
        // Apple silicon benefits from reusing the hot end of a panel.
        // Keep a single forward stream on other hosts, including x86-64.
        let revisit = cfg!(all(target_arch = "aarch64", target_vendor = "apple"))
            && self.panel.revisit
            && plan.indirect.is_empty()
            && unit
            && plan.folds.is_empty()
            && plan.scan.is_none()
            && addresses.iter().enumerate().all(|(i, a)| {
                a.usage.first_write.is_none()
                    || (a.location.unit()
                        && a.partition.is_some()
                        && addresses
                            .iter()
                            .enumerate()
                            .all(|(j, b)| i == j || a.separate(b)))
            });
        let elements = self.simd_prefix(plan, count, direction, revisit)?;
        for (i, (id, _, address)) in fixed.into_iter().enumerate() {
            let value = self.scalar_value(self.locals[real + i]);
            self.store(address, self.locals[id].kind, value);
            self.write(id);
        }
        self.locals.truncate(real);
        self.b.def_var(processed, elements);
        self.b.ins().jump(tail, &[]);
        self.b.switch_to_block(tail);
        Some(self.b.use_var(processed))
    }
}
