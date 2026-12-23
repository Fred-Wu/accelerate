//! One packed loop for shape-checked maps and independent indexed loops.
//! A register identifies a value within an iteration. Several distinct
//! addresses in one R binding can therefore have separate registers.
use super::{DOUBLE, Emitter, Expr, F, F64, I, I64, InstBuilder, Number, Stmt, Value, size_offset};
use crate::jit::{lanes::Cells, range::LoopCost};
use crate::{INTEGER, functions::Target};

#[derive(Clone, Copy)]
pub(super) enum Input {
    Fresh,
    Scalar,
    Counter {
        first: Value,
        step: Value,
        origin: Option<(Value, bool)>,
    },
    Buffer(Stream),
    Shared(usize),
    Packed(Value),
}

#[derive(Clone, Copy)]
pub(super) struct Stream {
    pub base: Value,
    // Bytes between consecutive cells. None denotes contiguous doubles.
    pub pitch: Option<Value>,
}

impl Stream {
    fn cells(self, e: &mut Emitter, delta: Value) -> Cells {
        match self.pitch {
            None => {
                let bytes = e.b.ins().imul_imm_s(delta, 8);
                Cells::Pair(e.b.ins().iadd(self.base, bytes), 0)
            }
            Some(step) => {
                let bytes = e.b.ins().imul(delta, step);
                Cells::Strided(e.b.ins().iadd(self.base, bytes), step)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Output {
    Buffer(Stream),
    Last(i32),
}

// A write can feed a later read through a different subscript. Both
// expressions have already passed all of their own dimension checks.
pub(super) enum Alias {
    Parallel(Value),
    Crossing { gap: Value, step: Value },
}

impl Alias {
    fn forward(&self, e: &mut Emitter, delta: Value, new: Value, old: Value) -> Value {
        match *self {
            Self::Parallel(same) => e.b.ins().select(same, new, old),
            Self::Crossing { gap, step } => {
                let offset = e.b.ins().imul(delta, step);
                let lo = e.b.ins().iadd(gap, offset);
                let hi = e.b.ins().iadd(lo, step);
                let [a, b] = e.unpack_pair(new);
                let [x, y] = e.unpack_pair(old);
                let a = e.b.ins().select(lo, x, a);
                let b = e.b.ins().select(hi, y, b);
                e.pair(a, b)
            }
        }
    }
}

pub(super) struct Plan<'a> {
    pub inputs: Vec<Input>,
    pub forwards: Vec<(usize, usize, Alias)>,
    // Register, original R slot, destination.
    pub outputs: Vec<(usize, usize, Output)>,
    statements: Vec<(usize, Operand<'a>)>,
    operations: usize,
}

pub(super) fn square<'a>(target: &Target, args: &'a [Expr]) -> Option<&'a Expr> {
    match args {
        [base, Expr::Literal(2., DOUBLE | INTEGER)] if target.power => Some(base),
        _ => None,
    }
}

// Bind addresses once, in evaluation order. Only arithmetic that propagates
// NaN through to the assignment can use the shared validity mask.
enum Operand<'a> {
    Constant(f64),
    Broadcast(&'a Expr, i32),
    Register(usize),
    Size(usize, usize),
    Integer(Box<Self>),
    Negate(Box<Self>),
    Square(Box<Self>),
    Binary(&'a str, Box<Self>, Box<Self>),
}

impl<'a> Operand<'a> {
    fn bind(
        expr: &'a Expr,
        cost: &mut usize,
        indexed: Option<&[&Expr]>,
        access: &mut impl FnMut(usize, &'a [Expr]) -> Option<(usize, i32)>,
    ) -> Option<(Self, i32)> {
        let register = |(id, kind)| (Self::Register(id), kind);
        let fixed = || indexed.is_some_and(|list| list.iter().any(|x| std::ptr::eq(*x, expr)));
        let (value, kind) = match expr {
            Expr::Literal(x, DOUBLE) => return Some((Self::Constant(*x), DOUBLE)),
            Expr::Literal(x, INTEGER) if indexed.is_some() => {
                return Some((Self::Constant(*x), INTEGER));
            }
            Expr::Size(op, id) if indexed.is_some() => {
                return Some((Self::Size(*id, size_offset(op)?), INTEGER));
            }
            Expr::Scalar(id) => return access(*id, &[]).map(register),
            Expr::Element(id, at) => return access(*id, at).map(register),
            Expr::Call(target, args) if fixed() => {
                let mut kind = DOUBLE;
                if target.preserve_integer {
                    kind = INTEGER;
                    for arg in args {
                        kind = kind.max(Self::bind(arg, cost, indexed, access)?.1);
                    }
                }
                return Some((Self::Broadcast(expr, kind), kind));
            }
            Expr::Call(target, args) => {
                *cost += 1;
                let (base, _) = Self::bind(square(target, args)?, cost, indexed, access)?;
                (Self::Square(Box::new(base)), DOUBLE)
            }
            Expr::Unary(op, x) if matches!(op.as_str(), "+" | "-") => {
                *cost += 1;
                let (arg, kind) = Self::bind(x, cost, indexed, access)?;
                if op == "+" {
                    return Some((arg, kind));
                }
                (Self::Negate(Box::new(arg)), kind)
            }
            Expr::Binary(op, x, y) if matches!(op.as_str(), "min" | "max") && fixed() => {
                let left = Self::bind(x, cost, indexed, access)?.1;
                let right = Self::bind(y, cost, indexed, access)?.1;
                let kind = left.max(right);
                return Some((Self::Broadcast(expr, kind), kind));
            }
            Expr::Binary(op, x, y) if matches!(op.as_str(), "+" | "-" | "*" | "/") => {
                *cost += if op == "/" { 4 } else { 1 };
                let (a, left) = Self::bind(x, cost, indexed, access)?;
                let (b, right) = Self::bind(y, cost, indexed, access)?;
                let kind = if op == "/" { DOUBLE } else { left.max(right) };
                (Self::Binary(op, Box::new(a), Box::new(b)), kind)
            }
            _ => return None,
        };
        if kind == INTEGER {
            *cost += 3;
            Some((Self::Integer(Box::new(value)), kind))
        } else {
            Some((value, kind))
        }
    }

    // Fixed scalar operands are evaluated once after the dependence
    // guards. No external calls run inside a packed arithmetic expression.
    fn prepare(
        &mut self,
        e: &mut Emitter,
        inputs: &mut Vec<Input>,
        fixed: &mut impl FnMut(&mut Emitter, &Expr) -> Option<Number>,
    ) -> Option<()> {
        match self {
            Self::Broadcast(expr, kind) => {
                let value = fixed(e, expr)?;
                if value.1 != *kind {
                    return None;
                }
                *self = Self::Register(inputs.len());
                inputs.push(Input::Packed(e.splat_pair(value.0)));
            }
            Self::Integer(a) | Self::Negate(a) | Self::Square(a) => a.prepare(e, inputs, fixed)?,
            Self::Binary(_, a, b) => {
                a.prepare(e, inputs, fixed)?;
                b.prepare(e, inputs, fixed)?;
            }
            _ => {}
        }
        Some(())
    }

    fn emit(&self, e: &mut Emitter, values: &[Value]) -> Option<Value> {
        Some(match self {
            Self::Constant(x) => {
                let x = e.b.ins().f64const(*x);
                e.splat_pair(x)
            }
            Self::Broadcast(..) => return None,
            Self::Register(id) => values[*id],
            Self::Size(id, dim) => {
                e.read(*id);
                let n = e.dim(*id, *dim);
                if *dim != std::mem::offset_of!(super::Slot, len) {
                    e.guard(n);
                }
                let size = e.b.ins().fcvt_from_sint(F64, n);
                e.splat_pair(size)
            }
            Self::Integer(x) => {
                // Every in-range integer result is exact in binary64. Check
                // each operation before promotion, and canonicalise -0.
                let value = x.emit(e, values)?;
                let limit = e.b.ins().f64const(i32::MAX as f64);
                let limit = e.splat_pair(limit);
                let abs = e.b.ins().fabs(value);
                let fits = e.b.ins().fcmp(F::LessThanOrEqual, abs, limit);
                e.require_lanes(fits);
                let zero = e.b.ins().f64const(0.);
                let zero = e.splat_pair(zero);
                e.b.ins().fadd(value, zero)
            }
            Self::Negate(x) => {
                let x = x.emit(e, values)?;
                e.b.ins().fneg(x)
            }
            Self::Square(x) => {
                let x = x.emit(e, values)?;
                e.b.ins().fmul(x, x)
            }
            Self::Binary(op, x, y) => {
                let lhs = Number(x.emit(e, values)?, DOUBLE);
                let rhs = Number(y.emit(e, values)?, DOUBLE);
                e.binary(op, lhs, rhs)?.0
            }
        })
    }
}

pub(super) fn arithmetic_cost(
    expr: &Expr,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    let mut cost = 0;
    Operand::bind(expr, &mut cost, None, &mut |id, at| {
        access(id, at).then_some((id, DOUBLE))
    })?;
    Some(cost)
}

impl<'a> Plan<'a> {
    pub(super) fn analyze(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        mut access: impl FnMut(usize, &'a [Expr], bool) -> Option<usize>,
    ) -> Option<Self> {
        Self::build(slots, body, output, None, |id, at, assignment| {
            Some((access(id, at, assignment.is_some())?, DOUBLE))
        })
    }

    pub(super) fn build(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        indexed: Option<&[&Expr]>,
        mut access: impl FnMut(usize, &'a [Expr], Option<(&'a Expr, i32)>) -> Option<(usize, i32)>,
    ) -> Option<Self> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let mut plan = Self {
            inputs: vec![Input::Fresh; slots],
            forwards: Vec::new(),
            outputs: Vec::new(),
            statements: Vec::new(),
            operations: 0,
        };
        plan.scan(body, output, indexed, &mut access)?;
        Some(plan)
    }

    pub(super) fn prepare_scalars(
        &mut self,
        e: &mut Emitter,
        mut fixed: impl FnMut(&mut Emitter, &Expr) -> Option<Number>,
    ) -> Option<()> {
        for (_, rhs) in &mut self.statements {
            rhs.prepare(e, &mut self.inputs, &mut fixed)?;
        }
        Some(())
    }

    fn cost(&self) -> LoopCost {
        LoopCost {
            operations: self.operations + self.outputs.len() + 2 * self.statements.len(),
            loads: self
                .inputs
                .iter()
                .map(|i| match i {
                    Input::Buffer(Stream { pitch: Some(_), .. }) => 2,
                    Input::Buffer(_) => 1,
                    _ => 0,
                })
                .sum(),
            live: 1 + self
                .inputs
                .iter()
                .filter(|i| matches!(i, Input::Scalar | Input::Packed(_)))
                .count(),
        }
    }

    fn scan(
        &mut self,
        body: &'a [Stmt],
        output: Option<usize>,
        indexed: Option<&[&Expr]>,
        access: &mut impl FnMut(usize, &'a [Expr], Option<(&'a Expr, i32)>) -> Option<(usize, i32)>,
    ) -> Option<()> {
        for stmt in body {
            let (id, indices, rhs) = match stmt {
                Stmt::Block(stmts) => {
                    self.scan(stmts, output, indexed, access)?;
                    continue;
                }
                Stmt::Set(id, at, rhs) => (*id, at.as_slice(), rhs),
                Stmt::Output(rhs) => (output?, &[][..], rhs),
                _ => return None,
            };
            let (value, kind) =
                Operand::bind(rhs, &mut self.operations, indexed, &mut |id, at| {
                    access(id, at, None)
                })?;
            let (dest, _) = access(id, indices, Some((rhs, kind)))?;
            self.statements.push((dest, value));
        }
        Some(())
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packed_values(&mut self, plan: &Plan, delta: Value) -> Option<Vec<Value>> {
        let empty = self.b.ins().f64const(0.);
        let empty = self.splat_pair(empty);
        let mut values = Vec::with_capacity(plan.inputs.len());
        for (id, input) in plan.inputs.iter().copied().enumerate() {
            let value = match input {
                Input::Fresh => empty,
                Input::Scalar => {
                    let scalar = self.scalar_value(self.locals[id]);
                    self.splat_pair(scalar)
                }
                Input::Counter {
                    first,
                    step,
                    origin,
                } => {
                    let offset = self.b.ins().imul(delta, step);
                    let lo = self.b.ins().iadd(first, offset);
                    let hi = self.b.ins().iadd(lo, step);
                    let mut a = self.b.ins().fcvt_from_sint(F64, lo);
                    let mut b = self.b.ins().fcvt_from_sint(F64, hi);
                    // Only the initial double counter can carry -0. A
                    // descending unit traversal puts it in the high lane.
                    if let Some((value, high)) = origin {
                        let initial = self.b.ins().icmp_imm_s(I::Equal, delta, 0);
                        let lane = if high { &mut b } else { &mut a };
                        *lane = self.b.ins().select(initial, value, *lane);
                    }
                    self.pair(a, b)
                }
                Input::Packed(value) => value,
                Input::Shared(owner) => values[owner],
                Input::Buffer(stream) => {
                    let cells = stream.cells(self, delta);
                    self.load_cells(cells)
                }
            };
            values.push(value);
        }
        for (id, rhs) in &plan.statements {
            let result = rhs.emit(self, &values)?;
            self.check_lanes(result);
            values[*id] = result;
            for (writer, reader, alias) in &plan.forwards {
                if writer == id {
                    values[*reader] = alias.forward(self, delta, result, values[*reader]);
                }
            }
        }
        Some(values)
    }

    // Each pair commits its stores before the next pair starts, including
    // inside an unrolled group. The original loop handles a zero or odd tail.
    pub(super) fn simd_prefix(
        &mut self,
        plan: Plan,
        count: Value,
        direction: Value,
    ) -> Option<Value> {
        let zero = self.b.ins().iconst(I64, 0);
        let limit = self.b.ins().band_imm_s(count, -2);
        let descending = self.b.ins().icmp_imm_s(I::SignedLessThan, direction, 0);
        self.pair_range(zero, limit, plan.cost().factor(), |this, k| {
            let delta = this.b.ins().imul(k, direction);
            let packed = this.packed_values(&plan, delta)?;
            for &(register, id, output) in &plan.outputs {
                let value = packed[register];
                match output {
                    Output::Buffer(stream) => {
                        let cells = stream.cells(this, delta);
                        // A blind write with zero stride keeps the last
                        // logical lane, including when lanes are reversed.
                        let value = if let Some(pitch) = stream.pitch {
                            let fixed = this.b.ins().icmp_imm_s(I::Equal, pitch, 0);
                            let reverse = this.b.ins().band(fixed, descending);
                            let [lo, hi] = this.unpack_pair(value);
                            let last = this.b.ins().select(reverse, lo, hi);
                            this.pair(lo, last)
                        } else {
                            value
                        };
                        this.store_cells(cells, value);
                    }
                    Output::Last(kind) => {
                        let [lo, hi] = this.unpack_pair(value);
                        let last = this.b.ins().select(descending, lo, hi);
                        this.assign(id, &[], Number(last, kind))?;
                        continue;
                    }
                }
                this.write(id);
            }
            Some(())
        })?;
        self.add_count(self.simd_elements, limit);
        Some(limit)
    }
}
