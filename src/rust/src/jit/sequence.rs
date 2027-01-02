use super::bounds::Limits;
use super::{
    Emitter, Expr, F, F64, I, I32, I64, InstBuilder, LoopIndex, MEM, Number, Slot, Stmt, Value,
};
use crate::ir::Effects;
use crate::{DOUBLE, INTEGER, ir::Sequence};
use std::mem::offset_of;

// The counter always counts positions. These values are computed once at
// loop entry, before the body can change a bound or step.
#[derive(Clone, Copy)]
pub(super) enum Items {
    Indices {
        first: Value,
        stride: Value,
        unit: bool,
        last: Option<Value>,
        bound: Option<(usize, usize)>,
    },
    Elements(usize),
    Steps {
        from: Value,
        to: Value,
        by: Value,
        ascending: Value,
        equal: Value,
        tag: Option<Value>,
    },
}

impl Emitter<'_, '_> {
    pub(super) fn for_loop(&mut self, id: usize, sequence: &Sequence, body: &Stmt) -> Option<()> {
        // Worker partitions and tiled updates may resume within a sequence.
        let start = self.dim(id, offset_of!(Slot, start));
        self.for_from(id, sequence, body, start)
    }

    pub(super) fn for_from(
        &mut self,
        id: usize,
        sequence: &Sequence,
        body: &Stmt,
        start: Value,
    ) -> Option<()> {
        // Direct iteration reads a snapshot taken on entry. Only writes
        // during this traversal could change that snapshot.
        if let Sequence::Elements(source) = sequence
            && Effects::inspect(std::slice::from_ref(body)).writes(*source)
        {
            return None;
        }
        let (len, items) = self.sequence(sequence)?;
        let len = if self.split_range {
            let stop = self.b.ins().load(
                I64,
                super::LAYOUT,
                self.run,
                offset_of!(super::Run, map_len) as i32,
            );
            self.b.ins().umin(len, stop)
        } else {
            len
        };
        // R binds the counter even when there is no first iteration.
        // Branch before body bounds, speculative reads or any stores.
        let mut done = if sequence.can_be_empty() {
            let done = self.b.create_block();
            let empty = self.b.create_block();
            let enter = self.b.create_block();
            self.b.ins().brif(len, enter, &[], empty, &[]);
            self.b.switch_to_block(empty);
            self.empty_index(id);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(enter);
            Some(done)
        } else {
            None
        };
        let valid = self.b.ins().icmp(I::UnsignedLessThan, start, len);
        self.guard(valid);
        if self.tagged {
            // Type changes can be loop-carried dependencies even when
            // addresses are disjoint. Preserve the original execution order.
            self.emit_iterations(id, body, start, len, items)?;
            if let Some(done) = done {
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(done);
            }
            return Some(());
        }
        let start = if let Some(plan) = self.dot_prefix(id, sequence, body) {
            let consumed = self.run_dot_prefix(plan, start, len, items)?;
            let more = self.b.ins().icmp(I::UnsignedLessThan, consumed, len);
            let end = *done.get_or_insert_with(|| self.b.create_block());
            self.loop_test(more, end);
            consumed
        } else {
            start
        };
        let emit = |this: &mut Self| this.emit_for(id, sequence, body, start, len, items);
        let block = std::slice::from_ref(body);
        match items {
            Items::Indices {
                first, last, bound, ..
            } => {
                let limits = last.map_or(Limits::Count(len), |end| Limits::Range(first, end));
                // The triangular sweep checks only active coefficient spans.
                // A whole-loop bound would also require the unused column
                // of a final pivot whose row update is empty.
                if let Some(plan) = self.triangle(id, sequence, body) {
                    self.emit_triangle(plan, start, (len, items), |this| {
                        this.bounded_loop(id, block, bound, limits, |this| {
                            this.emit_iterations(id, body, start, len, items)
                        })
                    })
                } else {
                    self.bounded_loop(id, block, bound, limits, emit)
                }
            }
            // Fractional values can be paired as data. Only address
            // calculations require the integral step proof below.
            Items::Steps { .. } if self.paired_body(id, block, Some((items, start))).is_some() => {
                emit(self)
            }
            Items::Steps { from, to, by, .. } => {
                self.bounded_loop(id, block, None, Limits::Steps { from, to, by, len }, emit)
            }
            Items::Elements(_) => emit(self),
        }?;
        if let Some(done) = done {
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
        }
        Some(())
    }

    // A transformed count loop can end at an empty triangular boundary.
    pub(super) fn finish_count(&mut self, id: usize, n: Value) -> Option<()> {
        self.assign_integer(id, n)?;
        let null = self.b.ins().iconst(I32, crate::NULL_INDEX as i64);
        let number = self.b.ins().iconst(I32, 1);
        let tag = self.b.ins().select(n, number, null);
        self.b.def_var(self.locals[id].dirty, tag);
        Some(())
    }

    fn empty_index(&mut self, id: usize) {
        self.offsets.invalidate(id);
        let null = self.b.ins().iconst(I32, crate::NULL_INDEX as i64);
        self.b.def_var(self.locals[id].dirty, null);
    }

    fn emit_for(
        &mut self,
        id: usize,
        sequence: &Sequence,
        body: &Stmt,
        start: Value,
        len: Value,
        items: Items,
    ) -> Option<()> {
        let plan = match items {
            Items::Indices { .. } => self.update_plan(id, sequence, body),
            _ => None,
        };
        // Delegate a product only when the update planner proved its
        // actual accesses. Shifted axes can require the contraction path.
        let packed = plan.as_ref().is_some_and(super::updates::Update::can_pack);
        let ordinary = |this: &mut Self| {
            let traversal =
                |this: &mut Self| this.emit_traversal(id, sequence, body, start, len, items);
            let Some(plan) = plan else {
                return traversal(this);
            };
            // A window may be descending or overlap on a later call.
            let window = plan.has_window();
            this.emit_updates(plan, start, len, items, |this| {
                if window {
                    traversal(this)
                } else {
                    this.emit_iterations(id, body, start, len, items)
                }
            })
        };
        // Record the outer loop's packing decision before emitting any
        // nested fallbacks. The versioned schedule uses it on each call.
        if !packed && let Some(nest) = self.product_nest(id, sequence, body) {
            self.packed_root |= !self.nested;
            self.run_product(nest, start, ordinary)
        } else {
            self.packed_root |= packed && !self.nested;
            ordinary(self)
        }
    }

    fn emit_traversal(
        &mut self,
        id: usize,
        sequence: &Sequence,
        body: &Stmt,
        start: Value,
        len: Value,
        items: Items,
    ) -> Option<()> {
        let ordinary = |this: &mut Self| this.emit_iterations(id, body, start, len, items);
        let sweep = self.locality_plan(id, std::slice::from_ref(body));
        let exchange = if sweep.is_none() && matches!(items, Items::Indices { .. }) {
            self.exchange_outer(id, sequence, body)
        } else {
            None
        };
        if sweep.is_none() && exchange.is_none() {
            return ordinary(self);
        }
        let fallback = self.b.create_block();
        let done = self.b.create_block();
        if let Some(plan) = sweep {
            self.emit_locality(plan, items, start, len, fallback)?;
        } else if let Some((k, seq, swapped)) = exchange {
            let zero = self.b.ins().iconst(I64, 0);
            let full = self.b.ins().icmp(I::Equal, start, zero);
            self.loop_test(full, fallback);
            let (n, passes) = self.sequence(seq)?;
            self.loop_test(n, fallback);
            self.emit_iterations(k, &swapped, zero, n, passes)?;
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(fallback);
        ordinary(self)?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(())
    }

    pub(super) fn emit_iterations(
        &mut self,
        id: usize,
        body: &Stmt,
        start: Value,
        len: Value,
        items: Items,
    ) -> Option<()> {
        let counted = matches!(items, Items::Indices { last: None, .. });
        let counter = super::variable(self.b, start);
        let end = self.b.create_block();
        let tiles = if !self.tagged
            && counted
            && let Some(plan) = self.tile_plan(id, body)
        {
            Some(self.emit_tiles(plan, start, len)?)
        } else {
            None
        };
        let elements = match items {
            Items::Elements(source) => Some(source),
            _ => None,
        };
        let prefix = if self.tagged {
            None
        } else if matches!(items, Items::Indices { .. })
            && let Some(plan) = self.reduction(id, body, None)
            && plan.use_prefix(counted)
        {
            Some(self.reduction_prefix(plan, items, start, len)?)
        } else if let Some(plan) = self.extremum(id, crate::ir::statements(body), elements) {
            let tail = self.extremum_prefix(plan, items, start, len)?;
            if !matches!(items, Items::Indices { .. }) {
                let last = self.b.ins().iadd_imm_s(len, -1);
                self.bind_item(id, items, last)?;
            }
            Some(tail)
        } else if !matches!(items, Items::Indices { .. })
            && let Some(pairs) =
                self.paired_body(id, std::slice::from_ref(body), Some((items, start)))
        {
            let count = self.b.ins().isub(len, start);
            let unit = self.b.ins().iconst(I64, 1);
            let processed = self.indexed_prefix(pairs, start, unit, count, true)?;
            let last = self.b.ins().iadd_imm_s(len, -1);
            self.bind_item(id, items, last)?;
            Some(self.b.ins().iadd(start, processed))
        } else if !matches!(items, Items::Elements(_))
            && let Some(mut pairs) = self.independent(id, std::slice::from_ref(body))
        {
            let (first, stride, unit) = match items {
                Items::Indices {
                    first,
                    stride,
                    unit,
                    ..
                } => (first, stride, unit),
                Items::Steps { from, by, .. } => {
                    // The fast branch of bounded_loop proves integral inputs.
                    let a = self.b.ins().fcvt_to_sint_sat(I64, from);
                    let step = self.b.ins().fcvt_to_sint_sat(I64, by);
                    (a, step, false)
                }
                Items::Elements(_) => unreachable!(),
            };
            let initial = self.index_at(first, stride, start);
            let count = self.b.ins().isub(len, start);
            if matches!(items, Items::Steps { .. }) {
                pairs.values = Some((items, start));
                let k = self.b.ins().iadd_imm_s(len, -1);
                self.bind_item(id, items, k)?;
            }
            let processed = self.indexed_prefix(pairs, initial, stride, count, unit)?;
            Some(self.b.ins().iadd(start, processed))
        } else if tiles.is_none()
            && let Some(plan) = self.jam_plan(id, std::slice::from_ref(body))
        {
            Some(self.jam_prefix(plan, items, start, len)?)
        } else {
            None
        };
        if let Some(tail) = prefix {
            self.b.def_var(counter, tail);
            let more = self.b.ins().icmp(I::UnsignedLessThan, tail, len);
            self.loop_test(more, end);
        }
        let top = self.loop_header();
        let advance = self.b.create_block();
        let k = self.b.use_var(counter);
        let next = self.b.ins().iadd_imm_s(k, 1);
        self.b.def_var(counter, next);

        self.bind_item(id, items, k)?;
        // Both fallthrough and next test the advanced counter. Break
        // goes straight to the end with the current one-based index.
        if let Some(tiles) = tiles {
            self.finish_column(tiles, k, next)?;
            self.b.ins().jump(advance, &[]);
        } else {
            self.loop_body(body, advance, end)?;
        }
        self.b.switch_to_block(advance);
        let more = self.b.ins().icmp(I::UnsignedLessThan, next, len);
        self.b.ins().brif(more, top, &[], end, &[]);
        self.b.switch_to_block(end);
        if let Items::Indices { first, stride, .. } = items {
            self.locals[id].index = None;
            // The counter advances before the body, including on break/next.
            let next = self.b.use_var(counter);
            let last = self.b.ins().iadd_imm_s(next, -1);
            let value = self.index_at(first, stride, last);
            self.assign_integer(id, value)?;
        }
        Some(())
    }

    pub(super) fn bind_item(&mut self, id: usize, items: Items, k: Value) -> Option<()> {
        match items {
            Items::Indices {
                first,
                stride,
                bound,
                ..
            } => {
                let value = self.index_at(first, stride, k);
                self.locals[id].index = Some(LoopIndex {
                    one_based: value,
                    bound,
                });
            }
            Items::Elements(source) => {
                let address = self.element_address(source, k);
                let mut value = self.load_element(source, address);
                // Keep missing counters usable by predicates, including
                // when the same counter visits a wider sequence later.
                if self.locals[id].kind == DOUBLE && value.1 != DOUBLE {
                    let missing = self.missing(value);
                    let na = self.b.ins().f64const(unsafe { extendr_ffi::R_NaReal });
                    value.0 = self.b.ins().select(missing, na, value.0);
                }
                self.assign(id, &[], value)?;
            }
            Items::Steps { tag, .. } => {
                let value = self.step_value(items, k);
                self.assign(id, &[], Number(value, DOUBLE, tag))?;
            }
        }
        Some(())
    }

    pub(super) fn step_value(&mut self, items: Items, k: Value) -> Value {
        let Items::Steps {
            from,
            to,
            by,
            ascending,
            equal,
            ..
        } = items
        else {
            unreachable!()
        };
        // R uses from + k * by, avoiding cumulative rounding error.
        let position = self.b.ins().fcvt_from_sint(F64, k);
        let delta = self.b.ins().fmul(position, by);
        let value = self.b.ins().fadd(from, delta);
        // R clips only an overshoot. On a tie fmin/fmax can change
        // the sign of zero. If both endpoints are zero R returns to.
        let above = self.b.ins().fcmp(F::GreaterThan, value, to);
        let below = self.b.ins().fcmp(F::LessThan, value, to);
        let overshot = self.b.ins().select(ascending, above, below);
        let use_end = self.b.ins().bor(equal, overshot);
        self.b.ins().select(use_end, to, value)
    }

    pub(super) fn index_at(&mut self, first: Value, stride: Value, k: Value) -> Value {
        let delta = self.b.ins().imul(k, stride);
        self.b.ins().iadd(first, delta)
    }

    pub(super) fn sequence_len(&mut self, sequence: &Sequence) -> Option<Value> {
        Some(self.sequence(sequence)?.0)
    }

    // A fused operation can change a bound or select a different cell.
    // Its dependency check must see the same subscript as the bound itself.
    fn with_sequence_arithmetic<T>(&mut self, emit: impl FnOnce(&mut Self) -> T) -> T {
        let mode = std::mem::replace(&mut self.arithmetic, super::Arithmetic::Strict);
        let result = emit(self);
        self.arithmetic = mode;
        result
    }

    pub(super) fn sequence_value(&mut self, expr: &Expr) -> Option<Number> {
        self.with_sequence_arithmetic(|this| this.expr(expr))
    }

    pub(super) fn sequence_index(&mut self, id: usize, at: &[Expr]) -> Option<Value> {
        self.with_sequence_arithmetic(|this| this.element_index(id, at))
    }

    pub(super) fn sequence(&mut self, sequence: &Sequence) -> Option<(Value, Items)> {
        let (n, items) = match sequence {
            Sequence::Count(limit) => {
                let (n, bound) = if let Expr::Size(op, source) = limit {
                    self.read(*source);
                    let offset = op.offset();
                    (self.size(*source, offset), Some((*source, offset)))
                } else {
                    let count = self.sequence_value(limit)?;
                    (self.exact_integer(count)?, None)
                };
                let one = self.b.ins().iconst(I64, 1);
                (
                    n,
                    Items::Indices {
                        first: one,
                        stride: one,
                        unit: true,
                        last: None,
                        bound,
                    },
                )
            }
            Sequence::Elements(source) => {
                self.read(*source);
                (
                    self.dim(*source, offset_of!(Slot, len)),
                    Items::Elements(*source),
                )
            }
            Sequence::Range(from, to) => {
                let from = self.sequence_value(from)?;
                let to = self.sequence_value(to)?;
                self.range(from, to)?
            }
            Sequence::Seq {
                from,
                to,
                by,
                seq_int,
                order,
            } => {
                let mut values = [None; 3];
                for &i in order {
                    values[i] = match i {
                        0 => Some(self.sequence_value(from)?),
                        1 => Some(self.sequence_value(to)?),
                        _ => match by {
                            None => None,
                            Some(arg) if !*seq_int && order[0] != 2 => {
                                Some(self.lazy_step(values[0]?, values[1]?, arg)?)
                            }
                            Some(arg) => Some(self.sequence_value(arg)?),
                        },
                    };
                }
                let (from, to) = (values[0]?, values[1]?);
                // With a literal unit step, seq.int returns integers on
                // distinct integral endpoints. A tie returns one of the
                // operands, so two integer endpoints are safe as well.
                let unit = match by.as_ref().and_then(crate::ir::step_value) {
                    Some(1) => Some(I::SignedLessThan),
                    Some(-1) => Some(I::SignedGreaterThan),
                    _ => None,
                };
                if by.is_none() {
                    self.range(from, to)?
                } else if *seq_int
                    && let Some(cc) = unit
                    && (from.1 == DOUBLE || to.1 == DOUBLE || values[2]?.1 == DOUBLE)
                {
                    let a = self.endpoint(from)?;
                    let b = self.endpoint(to)?;
                    let valid = self.b.ins().icmp(cc, a, b);
                    let valid = if from.1 == INTEGER && to.1 == INTEGER {
                        let equal = self.b.ins().icmp(I::Equal, a, b);
                        self.b.ins().bor(valid, equal)
                    } else {
                        valid
                    };
                    self.guard(valid);
                    self.integer_range(a, b)
                } else {
                    self.stepped(from, to, values[2]?, *seq_int)?
                }
            }
        };
        // The unsigned comparison also rejects negative counts.
        let fits = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, n, i32::MAX as i64);
        self.guard(fits);
        Some((n, items))
    }

    // seq.default returns 'to' when both endpoints are zero, without
    // forcing 'by'. A unit stride gives the same singleton on that path.
    fn lazy_step(&mut self, from: Number, to: Number, by: &Expr) -> Option<Number> {
        if matches!(by, Expr::Literal(..)) {
            return self.sequence_value(by);
        }
        let zero = self.b.ins().f64const(0.);
        let a = self.b.ins().fcmp(F::Equal, from.0, zero);
        let b = self.b.ins().fcmp(F::Equal, to.0, zero);
        let skip = self.b.ins().band(a, b);
        let evaluate = self.b.create_block();
        let done = self.b.create_block();
        let step = self.b.declare_var(F64);
        let one = self.b.ins().f64const(1.);
        self.b.def_var(step, one);
        self.b.ins().brif(skip, done, &[], evaluate, &[]);
        self.b.switch_to_block(evaluate);
        let Number(value, kind, tag) = self.sequence_value(by)?;
        let tag = tag.map(|tag| super::variable(self.b, tag));
        self.b.def_var(step, value);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        let tag = tag.map(|var| {
            let evaluated = self.b.use_var(var);
            let skipped = self.kind(to);
            self.b.ins().select(skip, skipped, evaluated)
        });
        Some(Number(self.b.use_var(step), kind, tag))
    }

    pub(super) fn endpoint(&mut self, n: Number) -> Option<Value> {
        self.require_numeric(n)?;
        let Number(x, kind, _) = n;
        let i = self.b.ins().fcvt_to_sint_sat(I32, x);
        if kind == DOUBLE {
            let back = self.b.ins().fcvt_from_sint(F64, i);
            let exact = self.b.ins().fcmp(F::Equal, back, x);
            self.guard(exact);
            let valid = self.b.ins().icmp_imm_s(I::NotEqual, i, i32::MIN as i64);
            self.guard(valid);
        }
        Some(self.b.ins().sextend(I64, i))
    }

    fn range(&mut self, from: Number, to: Number) -> Option<(Value, Items)> {
        let first = self.endpoint(from)?;
        let last = self.endpoint(to)?;
        Some(self.integer_range(first, last))
    }

    fn integer_range(&mut self, first: Value, last: Value) -> (Value, Items) {
        let distance = self.b.ins().isub(last, first);
        let ascending = self
            .b
            .ins()
            .icmp_imm_s(I::SignedGreaterThanOrEqual, distance, 0);
        let up = self.b.ins().iconst(I64, 1);
        let down = self.b.ins().iconst(I64, -1);
        let stride = self.b.ins().select(ascending, up, down);
        let distance = self.b.ins().iabs(distance);
        let len = self.b.ins().iadd_imm_s(distance, 1);
        (
            len,
            Items::Indices {
                first,
                stride,
                unit: true,
                last: Some(last),
                bound: None,
            },
        )
    }

    fn stepped(
        &mut self,
        from: Number,
        to: Number,
        by: Number,
        seq_int: bool,
    ) -> Option<(Value, Items)> {
        for n in [from, to, by] {
            self.require_numeric(n)?;
        }
        let kind = from.1.max(to.1).max(by.1);
        let tagged = from.2.is_some() || to.2.is_some() || by.2.is_some();
        let (a, b, step) = (from.0, to.0, by.0);
        let zero = self.b.ins().f64const(0.);
        let distance = self.b.ins().fsub(b, a);
        let steps = self.b.ins().fdiv(distance, step);
        let valid = self.b.ins().fcmp(F::GreaterThanOrEqual, steps, zero);
        self.guard(valid);
        let limit = self.b.ins().f64const(i32::MAX as f64);
        let fits = self.b.ins().fcmp(F::LessThan, steps, limit);
        self.guard(fits);
        let mut count = steps;
        let equal = self.b.ins().fcmp(F::Equal, a, b);
        if kind == DOUBLE {
            // R has special storage and endpoint rules for nearly coincident
            // bounds, and seq.int can return integers for unit double strides.
            let abs_step = self.b.ins().fabs(step);
            let max = self.b.ins().f64const(f64::MAX);
            let finite = self.b.ins().fcmp(F::LessThanOrEqual, abs_step, max);
            self.guard(finite);
            if seq_int {
                let one = self.b.ins().f64const(1.);
                let nonunit = self.b.ins().fcmp(F::NotEqual, abs_step, one);
                self.guard(nonunit);
            }
            let aa = self.b.ins().fabs(a);
            let bb = self.b.ins().fabs(b);
            let scale = self.b.ins().fmax(aa, bb);
            let epsilon = self.b.ins().f64const(100. * f64::EPSILON);
            let threshold = self.b.ins().fmul(scale, epsilon);
            let gap = self.b.ins().fabs(distance);
            let mut valid = self.b.ins().fcmp(F::GreaterThan, gap, threshold);
            if tagged || (from.1 == DOUBLE && to.1 == DOUBLE) {
                valid = self.b.ins().bor(valid, equal);
            }
            self.guard(valid);
            // seq.default and seq.int allow roundoff at the last position.
            let fuzz = self.b.ins().f64const(1e-10);
            count = self.b.ins().fadd(count, fuzz);
        }
        let count = self.b.ins().fcvt_to_sint_sat(I64, count);
        if seq_int && kind == DOUBLE {
            // Depending on the R build, seq.int may fuse k * by + from.
            // Both evaluations agree when every k * by is exact. Each low
            // zero in the binary significand leaves room for one bit of k.
            let bits = self.b.ins().bitcast(I64, MEM, step);
            let spare = self.b.ins().ctz(bits);
            let leading = self.b.ins().clz(count);
            let width = self.b.ins().iconst(I64, 64);
            let needed = self.b.ins().isub(width, leading);
            let exact = self
                .b
                .ins()
                .icmp(I::UnsignedGreaterThanOrEqual, spare, needed);
            self.guard(exact);
        }
        let len = self.b.ins().iadd_imm_s(count, 1);
        if kind == INTEGER {
            let first = self.b.ins().fcvt_to_sint_sat(I64, a);
            let stride = self.b.ins().fcvt_to_sint_sat(I64, step);
            let last = self.index_at(first, stride, count);
            return Some((
                len,
                Items::Indices {
                    first,
                    stride,
                    unit: false,
                    last: Some(last),
                    bound: None,
                },
            ));
        }
        let ascending = self.b.ins().fcmp(F::GreaterThan, step, zero);
        let tag = tagged.then(|| {
            let first = self.kind(from);
            let last = self.kind(to);
            let stride = self.kind(by);
            let endpoints = self.b.ins().umax(first, last);
            let regular = self.b.ins().umax(endpoints, stride);
            // Both seq and seq.int return 'to' at zero and 'from' for
            // any other exact tie, before computing the sequence.
            let at_zero = self.b.ins().fcmp(F::Equal, a, zero);
            let singleton = self.b.ins().select(at_zero, last, first);
            self.b.ins().select(equal, singleton, regular)
        });
        Some((
            len,
            Items::Steps {
                from: a,
                to: b,
                by: step,
                tag,
                ascending,
                equal,
            },
        ))
    }
}
