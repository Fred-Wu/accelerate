//! One packed loop for shape-checked maps and independent indexed loops.
//! A register identifies a value within an iteration. Several distinct
//! addresses in one R binding can therefore have separate registers.
use super::{DOUBLE, Emitter, Expr, I, I64, InstBuilder, Number, Stmt, Value};
use crate::jit::{lanes::Cells, range::LoopCost};
use crate::{INTEGER, functions::Target};

#[derive(Clone, Copy)]
pub(super) enum Input {
    Fresh,
    Scalar,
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
    Last,
}

pub(super) struct Plan<'a> {
    pub inputs: Vec<Input>,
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
    Register(usize),
    Negate(Box<Self>),
    Square(Box<Self>),
    Binary(&'a str, Box<Self>, Box<Self>),
}

impl<'a> Operand<'a> {
    fn bind(
        expr: &'a Expr,
        cost: &mut usize,
        access: &mut impl FnMut(usize, &'a [Expr]) -> Option<usize>,
    ) -> Option<Self> {
        Some(match expr {
            Expr::Literal(x, DOUBLE) => Self::Constant(*x),
            Expr::Scalar(id) => Self::Register(access(*id, &[])?),
            Expr::Element(id, at) => Self::Register(access(*id, at)?),
            Expr::Call(target, args) => {
                *cost += 1;
                Self::Square(Box::new(Self::bind(square(target, args)?, cost, access)?))
            }
            Expr::Unary(op, x) if matches!(op.as_str(), "+" | "-") => {
                *cost += 1;
                let arg = Self::bind(x, cost, access)?;
                if op == "+" {
                    arg
                } else {
                    Self::Negate(Box::new(arg))
                }
            }
            Expr::Binary(op, x, y) if matches!(op.as_str(), "+" | "-" | "*" | "/") => {
                *cost += if op == "/" { 4 } else { 1 };
                Self::Binary(
                    op,
                    Box::new(Self::bind(x, cost, access)?),
                    Box::new(Self::bind(y, cost, access)?),
                )
            }
            _ => return None,
        })
    }

    fn emit(&self, e: &mut Emitter, values: &[Value]) -> Option<Value> {
        Some(match self {
            Self::Constant(x) => {
                let x = e.b.ins().f64const(*x);
                e.splat_pair(x)
            }
            Self::Register(id) => values[*id],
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
    Operand::bind(expr, &mut cost, &mut |id, at| access(id, at).then_some(id))?;
    Some(cost)
}

impl<'a> Plan<'a> {
    pub(super) fn analyze(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        mut access: impl FnMut(usize, &'a [Expr], bool) -> Option<usize>,
    ) -> Option<Self> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let mut plan = Self {
            inputs: vec![Input::Fresh; slots],
            outputs: Vec::new(),
            statements: Vec::new(),
            operations: 0,
        };
        plan.scan(body, output, &mut access)?;
        Some(plan)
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
        access: &mut impl FnMut(usize, &'a [Expr], bool) -> Option<usize>,
    ) -> Option<()> {
        for stmt in body {
            let (id, indices, rhs) = match stmt {
                Stmt::Block(stmts) => {
                    self.scan(stmts, output, access)?;
                    continue;
                }
                Stmt::Set(id, at, rhs) => (*id, at.as_slice(), rhs),
                Stmt::Output(rhs) => (output?, &[][..], rhs),
                _ => return None,
            };
            let value = Operand::bind(rhs, &mut self.operations, &mut |id, at| {
                access(id, at, false)
            })?;
            self.statements.push((access(id, indices, true)?, value));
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
                        this.store_cells(cells, value);
                    }
                    Output::Last => {
                        let [lo, hi] = this.unpack_pair(value);
                        let last = this.b.ins().select(descending, lo, hi);
                        this.locals[id].kind = DOUBLE;
                        this.b.def_var(this.locals[id].scalar, last);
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
