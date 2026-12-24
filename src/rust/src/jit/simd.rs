//! One packed loop for shape-checked maps and independent indexed loops.
//! The callers supply the addresses and prove both lanes are in bounds.
use super::{DOUBLE, Emitter, Expr, I, I32, I64, InstBuilder, Local, Number, Stmt, UNBOUND, Value};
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
    pub forwards: Vec<(usize, usize, Alias)>,
    pub inputs: Vec<Input>,
    // Register, original R slot, destination.
    pub outputs: Vec<(usize, usize, Output)>,
    reads: Vec<usize>,
    statements: Vec<(usize, &'a Expr)>,
    pub(super) operations: usize,
}

pub(super) fn square<'a>(target: &Target, args: &'a [Expr]) -> Option<&'a Expr> {
    match args {
        [base, Expr::Literal(2., DOUBLE | INTEGER)] if target.power => Some(base),
        _ => None,
    }
}

// Only operations that propagate a missing double through every enclosing
// expression can defer the validity check to the next assignment.
// Count the numeric operations while proving that every access is safe.
pub(super) fn arithmetic_cost(
    expr: &Expr,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    match expr {
        Expr::Literal(_, DOUBLE) => Some(0),
        Expr::Scalar(id) => access(*id, &[]).then_some(0),
        Expr::Element(id, at) => access(*id, at).then_some(0),
        Expr::Call(target, args) => Some(1 + arithmetic_cost(square(target, args)?, access)?),
        Expr::Unary(op, x) if matches!(op.as_str(), "+" | "-") => {
            Some(1 + arithmetic_cost(x, access)?)
        }
        Expr::Binary(op, x, y) if matches!(op.as_str(), "+" | "-" | "*" | "/") => {
            // Allow less duplication for a high-latency packed divide.
            let cost = if op == "/" { 4 } else { 1 };
            Some(cost + arithmetic_cost(x, access)? + arithmetic_cost(y, access)?)
        }
        _ => None,
    }
}

impl<'a> Plan<'a> {
    pub(super) fn analyze(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        mut access: impl FnMut(usize, &[Expr], bool) -> Option<usize>,
    ) -> Option<Self> {
        let mut plan = Self::new(slots)?;
        plan.scan(body, output, &mut access)?;
        Some(plan)
    }

    pub(super) fn new(slots: usize) -> Option<Self> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        Some(Self {
            forwards: Vec::new(),
            inputs: vec![Input::Fresh; slots],
            outputs: Vec::new(),
            reads: Vec::new(),
            statements: Vec::new(),
            operations: 0,
        })
    }

    fn cost(&self) -> LoopCost {
        // Each assignment compares both lanes and combines the validity
        // bits with a shared mask. Scalar broadcasts live across copies.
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

    pub(super) fn scan(
        &mut self,
        body: &'a [Stmt],
        output: Option<usize>,
        access: &mut impl FnMut(usize, &[Expr], bool) -> Option<usize>,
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
            // Visit elements in the same order as expr(), including a
            // single read for a squared base.
            self.operations += arithmetic_cost(rhs, &mut |id, at| {
                let Some(reg) = access(id, at, false) else {
                    return false;
                };
                if !at.is_empty() {
                    self.reads.push(reg);
                }
                true
            })?;
            self.statements.push((access(id, indices, true)?, rhs));
        }
        Some(())
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packed_values(&mut self, plan: &Plan, delta: Value) -> Option<Vec<Local>> {
        let clean = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut packed = Vec::with_capacity(plan.inputs.len());
        for (id, input) in plan.inputs.iter().copied().enumerate() {
            let value = match input {
                // A complete fill may have uninitialised output storage.
                Input::Fresh => self.broadcast(empty),
                Input::Scalar => {
                    let scalar = self.scalar_value(self.locals[id]);
                    self.broadcast(scalar)
                }
                Input::Packed(value) => value,
                Input::Shared(owner) => self.scalar_value(packed[owner]),
                Input::Buffer(stream) => {
                    let cells = stream.cells(self, delta);
                    self.load_cells(cells)
                }
            };
            packed.push(Local::new(self.b, 0, Number(value, DOUBLE), clean));
        }
        let original = std::mem::replace(&mut self.locals, packed);
        self.packed_reads.extend(plan.reads.iter().rev());
        for &(id, rhs) in &plan.statements {
            let result = self.expr(rhs)?;
            self.check_lanes(result.0);
            self.b.def_var(self.locals[id].scalar, result.0);
            for (src, dst, alias) in &plan.forwards {
                if *src == id {
                    let old = self.scalar_value(self.locals[*dst]);
                    let value = alias.forward(self, delta, result.0, old);
                    self.b.def_var(self.locals[*dst].scalar, value);
                }
            }
        }
        debug_assert!(self.packed_reads.is_empty());
        let packed = std::mem::replace(&mut self.locals, original);
        Some(packed)
    }

    // The original scalar loop handles an odd tail and failed proofs.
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
                let value = this.scalar_value(packed[register]);
                match output {
                    Output::Buffer(stream) => {
                        let cells = stream.cells(this, delta);
                        this.store_cells(cells, value);
                    }
                    Output::Last => {
                        // An index assignment may have established an integer
                        // local since planning. Preserve scalar type checks.
                        if !matches!(this.locals[id].kind, UNBOUND | DOUBLE) {
                            return None;
                        }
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
