//! One packed loop for shape-checked maps and independent indexed loops.
//! The callers supply the addresses and prove both lanes are in bounds.
use super::{DOUBLE, Emitter, Expr, F64, I, I32, I64, InstBuilder, Local, Number, Stmt, Value};
use crate::jit::{lanes::Cells, range::LoopCost};
use crate::{INTEGER, functions::Target};

#[derive(Clone, Copy)]
pub(super) enum Input {
    Fresh,
    Scalar,
    Buffer(Stream),
    Narrow(Stream, i32),
    Steps(super::sequence::Items, Value),
    Row {
        first: Value,
        step: Value,
        kind: i32,
    },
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
    pub sizes: u64,
    pub folds: Vec<super::reduction::Fold<'a>>,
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
    arithmetic(expr, None, access)
}

// Only move packed terms past definitions that cannot change their
// inputs, including every subscript and the base of a square.
pub(super) fn unchanged(expr: &Expr, writes: super::dependence::Effects) -> bool {
    arithmetic(expr, Some(&mut 0), &mut |id, at| {
        !writes.writes(id) && at.iter().all(|x| writes.invariant(x))
    })
    .is_some()
}

// These operations can discard a NaN. Check inputs before using them.
pub(super) fn tests_values(op: &str) -> bool {
    matches!(
        op,
        "min" | "max" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&" | "|" | "xor"
    )
}

fn arithmetic(
    expr: &Expr,
    mut sizes: Option<&mut u64>,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    match expr {
        Expr::Literal(_, kind) if sizes.is_some() || *kind == DOUBLE => Some(0),
        Expr::Size(_, id) => {
            *sizes? |= 1 << id;
            Some(0)
        }
        Expr::Scalar(id) => access(*id, &[]).then_some(0),
        Expr::Element(id, at) => access(*id, at).then_some(0),
        Expr::Call(target, args) => Some(1 + arithmetic(square(target, args)?, sizes, access)?),
        Expr::Unary(op, x)
            if matches!(op.as_str(), "+" | "-") || (sizes.is_some() && op == "!") =>
        {
            Some(1 + arithmetic(x, sizes.as_deref_mut(), access)?)
        }
        Expr::Binary(op, x, y)
            if matches!(op.as_str(), "+" | "-" | "*" | "/")
                || (sizes.is_some() && tests_values(op)) =>
        {
            // Allow less duplication for a high-latency packed divide.
            let cost = if op == "/" { 4 } else { 1 };
            Some(
                cost + arithmetic(x, sizes.as_deref_mut(), access)? + arithmetic(y, sizes, access)?,
            )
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
            sizes: 0,
            folds: Vec::new(),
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
            operations: self.operations
                + self.outputs.len()
                + 2 * (self.statements.len() - self.folds.len()),
            loads: self
                .inputs
                .iter()
                .map(|i| match i {
                    Input::Narrow(..)
                    | Input::Row { .. }
                    | Input::Buffer(Stream { pitch: Some(_), .. }) => 2,
                    Input::Buffer(_) => 1,
                    _ => 0,
                })
                .sum(),
            live: 1
                + self.folds.len()
                + self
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
            self.scan_value(id, indices, rhs, access)?;
        }
        Some(())
    }

    pub(super) fn scan_value(
        &mut self,
        id: usize,
        indices: &[Expr],
        rhs: &'a Expr,
        access: &mut impl FnMut(usize, &[Expr], bool) -> Option<usize>,
    ) -> Option<()> {
        // Visit elements in the same order as expr(), including a
        // single read for a squared base.
        let mut read = |id: usize, at: &[Expr]| {
            let Some(reg) = access(id, at, false) else {
                return false;
            };
            if !at.is_empty() {
                self.reads.push(reg);
            }
            true
        };
        if let Some(fold) = self.folds.iter().find(|f| f.id == id) {
            for step in &fold.steps {
                self.operations += 1 + arithmetic(step.term, Some(&mut self.sizes), &mut read)?;
            }
        } else {
            self.operations += arithmetic(
                rhs,
                (!self.folds.is_empty()).then_some(&mut self.sizes),
                &mut read,
            )?;
        }
        self.statements.push((access(id, indices, true)?, rhs));
        Some(())
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packed_values(&mut self, plan: &Plan, delta: Value) -> Option<Vec<Local>> {
        self.packed_body(plan, delta, None)
    }

    fn packed_body(
        &mut self,
        plan: &Plan,
        delta: Value,
        descending: Option<Value>,
    ) -> Option<Vec<Local>> {
        let clean = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut packed = Vec::with_capacity(plan.inputs.len());
        for (id, input) in plan.inputs.iter().copied().enumerate() {
            let mut kind = DOUBLE;
            let value = match input {
                // A complete fill may have uninitialised output storage.
                Input::Fresh => self.broadcast(empty),
                Input::Scalar => {
                    let local = self.locals[id];
                    if !plan.folds.is_empty() {
                        kind = local.kind;
                    }
                    let scalar = if let Some(index) = local.index {
                        kind = INTEGER;
                        self.b.ins().fcvt_from_sint(F64, index.one_based)
                    } else {
                        self.scalar_value(local)
                    };
                    self.broadcast(scalar)
                }
                Input::Row {
                    first,
                    step,
                    kind: ty,
                } => {
                    kind = ty;
                    let offset = self.b.ins().imul(delta, step);
                    let lo = self.b.ins().iadd(first, offset);
                    let hi = self.b.ins().iadd(lo, step);
                    let lo = self.b.ins().fcvt_from_sint(F64, lo);
                    let hi = self.b.ins().fcvt_from_sint(F64, hi);
                    self.pair(lo, hi)
                }
                Input::Steps(items, start) => {
                    let lo = self.b.ins().iadd(start, delta);
                    let hi = self.b.ins().iadd_imm_s(lo, 1);
                    let a = self.step_value(items, lo);
                    let b = self.step_value(items, hi);
                    self.pair(a, b)
                }
                Input::Narrow(stream, ty) => {
                    kind = ty;
                    let Cells::Strided(lo, step) = stream.cells(self, delta) else {
                        return None;
                    };
                    let hi = self.b.ins().iadd(lo, step);
                    let mut load = |address| {
                        let x = self.b.ins().load(I32, super::MEM, address, 0);
                        let valid = self.b.ins().icmp_imm_s(I::NotEqual, x, i32::MIN as i64);
                        self.guard(valid);
                        self.b.ins().fcvt_from_sint(F64, x)
                    };
                    let a = load(lo);
                    let b = load(hi);
                    self.pair(a, b)
                }
                Input::Packed(value) => value,
                Input::Shared(owner) => self.scalar_value(packed[owner]),
                Input::Buffer(stream) => {
                    let cells = stream.cells(self, delta);
                    self.load_cells(cells)
                }
            };
            // Integer and logical inputs are widened exactly for the packed
            // arithmetic. Retain their R type for intermediate overflow checks.
            let mut local = Local::new(self.b, 0, Number(value, DOUBLE), clean);
            local.kind = kind;
            if id < self.locals.len() && plan.sizes & (1 << id) != 0 {
                local.buffer = self.locals[id].buffer;
            }
            packed.push(local);
        }
        let original = std::mem::replace(&mut self.locals, packed);
        self.packed_reads.extend(plan.reads.iter().rev());
        for &(id, rhs) in &plan.statements {
            if let Some(fold) = plan.folds.iter().find(|f| f.id == id) {
                self.fold_pair(fold, original[id], descending?)?;
                continue;
            }
            let result = self.expr(rhs)?;
            self.check_lanes(result.0);
            // A store into a double buffer promotes integer data. Only
            // temporary scalar bindings retain the expression's type.
            if id < original.len() {
                self.locals[id].kind = result.1;
            }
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
        revisit: bool,
    ) -> Option<Value> {
        let zero = self.b.ins().iconst(I64, 0);
        let limit = self.b.ins().band_imm_s(count, -2);
        let descending = self.b.ins().icmp_imm_s(I::SignedLessThan, direction, 0);
        let factor = if plan.folds.is_empty() {
            plan.cost().factor()
        } else {
            // Two pairs amortise the poll while keeping independent sums live.
            let cost = plan.cost();
            if cfg!(target_arch = "aarch64")
                && cost.live + cost.loads * 2 <= 28
                && cost.operations + cost.loads <= 24
            {
                2
            } else {
                cost.factor().min(2)
            }
        };
        let emit = |this: &mut Self, k| {
            let delta = this.b.ins().imul(k, direction);
            let packed = this.packed_body(&plan, delta, Some(descending))?;
            for &(register, id, output) in &plan.outputs {
                let value = this.scalar_value(packed[register]);
                match output {
                    Output::Buffer(stream) => {
                        let cells = stream.cells(this, delta);
                        this.store_cells(cells, value);
                    }
                    Output::Last => {
                        let [lo, hi] = this.unpack_pair(value);
                        let last = this.b.ins().select(descending, lo, hi);
                        let mask = this.lane_mask.take();
                        this.assign(id, &[], Number(last, packed[register].kind))?;
                        this.lane_mask = mask;
                        continue;
                    }
                }
                this.write(id);
            }
            Some(())
        };
        if revisit {
            // Visit the recently read end of a panel first. Each tile
            // streams forward. Keep the last tile (including the last
            // pair) in place for scalar outputs and the odd tail.
            const ROWS: i64 = 8192;
            let step = self.b.ins().iconst(I64, ROWS);
            let prev = self.b.ins().iadd_imm_s(limit, -1);
            let full = self.b.ins().band_imm_s(prev, -ROWS);
            self.block_range(zero, limit, step, |this, (a, b)| {
                this.count_one(this.blocked_panels);
                let tail = this.b.ins().icmp(I::Equal, b, limit);
                let x = this.b.ins().isub(full, b);
                let y = this.b.ins().isub(full, a);
                let start = this.b.ins().select(tail, a, x);
                let end = this.b.ins().select(tail, b, y);
                this.pair_range(start, end, factor, emit)
            })?;
        } else {
            self.pair_range(zero, limit, factor, emit)?;
        }
        for fold in &plan.folds {
            let local = self.locals[fold.id];
            if local.kind == DOUBLE {
                let sum = self.scalar_value(local);
                self.checked(sum, DOUBLE);
            }
            self.write(fold.id);
        }
        self.add_count(self.simd_elements, limit);
        Some(limit)
    }
}
