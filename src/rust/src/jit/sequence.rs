use super::bounds::Limits;
use super::dependence::Induction;
use super::{
    Emitter, Expr, F, F64, I, I32, I64, InstBuilder, LoopIndex, MEM, Number, Slot, Stmt, Value,
    size_offset,
};
use crate::{DOUBLE, INTEGER, LOGICAL, WRITE, syntax::Sequence};
use std::mem::offset_of;

// The counter always counts positions. These values are computed once at
// loop entry, before the body can change a bound or step.
#[derive(Clone, Copy)]
enum Items {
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
    },
}

impl Emitter<'_, '_> {
    pub(super) fn for_loop(&mut self, id: usize, sequence: &Sequence, body: &Stmt) -> Option<()> {
        // A guard search can resume partway through a sequence.
        let start = self.dim(id, offset_of!(Slot, start));
        self.for_from(id, sequence, body, start, None)
    }

    pub(super) fn for_from(
        &mut self,
        id: usize,
        sequence: &Sequence,
        body: &Stmt,
        start: Value,
        captured: Option<(Value, Value)>,
    ) -> Option<()> {
        let (len, items) = if let Some((covered, count)) = captured {
            // A tile can overwrite the count after the column starts.
            // Its residual rows use the same sequence as the tiled rows.
            // Untiled columns still evaluate their own sequence in order.
            debug_assert!(matches!(sequence, Sequence::Count(_)));
            let length = super::variable(self.b, count);
            let evaluate = self.b.create_block();
            let ready = self.b.create_block();
            self.b.ins().brif(covered, ready, &[], evaluate, &[]);
            self.b.switch_to_block(evaluate);
            let n = self.sequence_len(sequence)?;
            self.b.def_var(length, n);
            self.b.ins().jump(ready, &[]);
            self.b.switch_to_block(ready);
            (self.b.use_var(length), self.count_items(None))
        } else {
            self.sequence(sequence)?
        };
        // Empty sequences already use R. Checking the initial position
        // once lets the body dominate normal exits, including its writes.
        let valid = self.b.ins().icmp(I::UnsignedLessThan, start, len);
        self.guard(valid);
        let emit = |this: &mut Self| this.emit_for(id, body, start, len, items);
        let body = std::slice::from_ref(body);
        match items {
            Items::Indices {
                first, last, bound, ..
            } => {
                let limits = last.map_or(Limits::Count(len), |end| Limits::Range(first, end));
                self.bounded_loop(id, body, bound, limits, emit)
            }
            Items::Steps { from, to, by, .. } => {
                self.bounded_loop(id, body, None, Limits::Steps { from, to, by, len }, emit)
            }
            Items::Elements(_) => emit(self),
        }
    }

    fn emit_for(
        &mut self,
        id: usize,
        body: &Stmt,
        start: Value,
        len: Value,
        items: Items,
    ) -> Option<()> {
        let ordinary = |this: &mut Self| this.emit_iterations(id, body, start, len, items);
        if matches!(items, Items::Indices { last: None, .. })
            && let Some(plan) = self.update_plan(id, body)
        {
            return self.emit_updates(plan, start, len, ordinary);
        }
        ordinary(self)
    }

    fn emit_iterations(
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
        let tiles = if counted && let Some(plan) = self.tile_plan(id, body) {
            Some(self.emit_tiles(plan, start, len)?)
        } else {
            None
        };
        let prefix = if counted && let Some(plan) = self.reduction(id, body, None) {
            Some(self.reduction_prefix(plan, start, len)?)
        } else if let Some(mut pairs) = self.independent(
            id,
            match items {
                Items::Indices { .. } => Induction::Integer,
                Items::Steps { .. } => Induction::Double,
                Items::Elements(src) => Induction::Elements(src),
            },
            std::slice::from_ref(body),
            false,
        ) {
            let mut checked = None;
            let (first, stride, unit, origin) = match items {
                Items::Indices {
                    first,
                    stride,
                    unit,
                    ..
                } => (first, stride, unit, None),
                Items::Steps { from, to, by, .. } => {
                    // Verify the complete progression, including the last
                    // endpoint that seq may otherwise round or clip.
                    let scalar = self.b.create_block();
                    let zero = self.b.ins().iconst(I64, 0);
                    let scale = self.counter_scale(from, to);
                    pairs.counter_scale(scale);
                    checked = Some((scalar, super::variable(self.b, zero), scale));
                    let (a, ok) = self.counter_ticks(from, None, scale);
                    self.loop_test(ok, scalar);
                    let (step, ok) = self.counter_ticks(by, None, scale);
                    self.loop_test(ok, scalar);
                    self.loop_test(step, scalar);
                    let k = self.b.ins().iadd_imm_s(len, -1);
                    let (total, overflow) = self.b.ins().smul_overflow(k, step);
                    let fits = self.b.ins().icmp_imm_s(I::Equal, overflow, 0);
                    self.loop_test(fits, scalar);
                    self.exact_progression(zero, total, step, scalar);
                    let last = self.b.ins().iadd(a, total);
                    self.exact_progression(a, last, step, scalar);
                    let value = self.tick_value(last, scale);
                    let unclipped = self.within_endpoint(value, to, step);
                    self.loop_test(unclipped, scalar);
                    let position = self.b.ins().fcvt_from_sint(F64, start);
                    let offset = self.b.ins().fmul(position, by);
                    let origin = self.b.ins().fadd(from, offset);
                    (a, step, false, Some(origin))
                }
                Items::Elements(_) => (
                    self.b.ins().iconst(I64, 0),
                    self.b.ins().iconst(I64, 1),
                    true,
                    None,
                ),
            };
            let initial = self.index_at(first, stride, start);
            let count = self.b.ins().isub(len, start);
            let processed = self.indexed_prefix(pairs, initial, stride, count, unit, origin)?;
            let processed = if let Some((scalar, pos, scale)) = checked {
                // A scalar tail will overwrite this value, including for a
                // singleton where the sign of zero may be significant.
                let k = self.b.ins().iadd_imm_s(len, -1);
                let last = self.index_at(first, stride, k);
                let value = self.tick_value(last, scale);
                self.assign(id, &[], Number(value, DOUBLE))?;
                self.b.def_var(pos, processed);
                self.b.ins().jump(scalar, &[]);
                self.b.switch_to_block(scalar);
                self.b.use_var(pos)
            } else {
                processed
            };
            Some(self.b.ins().iadd(start, processed))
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
                let value = self.load_element(source, address);
                self.assign(id, &[], value)?;
            }
            Items::Steps {
                from,
                to,
                by,
                ascending,
                equal,
            } => {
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
                let value = self.b.ins().select(use_end, to, value);
                self.assign(id, &[], Number(value, DOUBLE))?;
            }
        }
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

    fn index_at(&mut self, first: Value, stride: Value, k: Value) -> Value {
        let delta = self.b.ins().imul(k, stride);
        self.b.ins().iadd(first, delta)
    }

    pub(super) fn sequence_len(&mut self, sequence: &Sequence) -> Option<Value> {
        Some(self.sequence(sequence)?.0)
    }

    fn count_items(&mut self, bound: Option<(usize, usize)>) -> Items {
        let one = self.b.ins().iconst(I64, 1);
        Items::Indices {
            first: one,
            stride: one,
            unit: true,
            last: None,
            bound,
        }
    }

    fn sequence(&mut self, sequence: &Sequence) -> Option<(Value, Items)> {
        let (n, items) = match sequence {
            Sequence::Count(limit) => {
                let (n, bound) = if let Expr::Size(op, source) = limit {
                    self.read(*source);
                    let offset = size_offset(op)?;
                    (self.dim(*source, offset), Some((*source, offset)))
                } else {
                    let count = self.expr(limit)?;
                    (self.exact_integer(count)?, None)
                };
                (n, self.count_items(bound))
            }
            Sequence::Elements(source) => {
                // R retains the sequence as it was at loop entry.
                if self.locals[*source].role & WRITE != 0 {
                    return None;
                }
                self.read(*source);
                (
                    self.dim(*source, offset_of!(Slot, len)),
                    Items::Elements(*source),
                )
            }
            Sequence::Range(from, to) => {
                let from = self.expr(from)?;
                let to = self.expr(to)?;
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
                        0 => Some(self.expr(from)?),
                        1 => Some(self.expr(to)?),
                        _ => match by {
                            None => None,
                            Some(arg) if !*seq_int && order[0] != 2 => {
                                Some(self.lazy_step(values[0]?, values[1]?, arg)?)
                            }
                            Some(arg) => Some(self.expr(arg)?),
                        },
                    };
                }
                let (from, to) = (values[0]?, values[1]?);
                // seq.int with a literal unit step and distinct, integral
                // endpoints returns integers even for double arguments.
                let unit = match by {
                    Some(Expr::Literal(1.0, INTEGER | DOUBLE)) => Some(I::SignedLessThan),
                    Some(Expr::Unary(op, n))
                        if op == "-" && matches!(**n, Expr::Literal(1.0, INTEGER | DOUBLE)) =>
                    {
                        Some(I::SignedGreaterThan)
                    }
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
                    self.guard(valid);
                    self.integer_range(a, b)
                } else {
                    self.stepped(from, to, values[2]?, *seq_int)?
                }
            }
        };
        // R assigns NULL to the variable of an empty loop. Keep the original
        // loop for that case and for long sequences outside the slot layout.
        self.guard(n);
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
            return self.expr(by);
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
        let Number(value, kind) = self.expr(by)?;
        self.b.def_var(step, value);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(Number(self.b.use_var(step), kind))
    }

    fn endpoint(&mut self, Number(x, kind): Number) -> Option<Value> {
        if kind == LOGICAL {
            return None;
        }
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
        if [from.1, to.1, by.1].contains(&LOGICAL) {
            return None;
        }
        let kind = from.1.max(to.1).max(by.1);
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
            if from.1 == DOUBLE && to.1 == DOUBLE {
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
        Some((
            len,
            Items::Steps {
                from: a,
                to: b,
                by: step,
                ascending,
                equal,
            },
        ))
    }
}
