//! One packed loop for shape-checked maps and independent indexed loops.
//! The callers supply the addresses and prove both lanes are in bounds.
use super::{DOUBLE, Emitter, Expr, I, I32, I64, InstBuilder, Local, Number, Stmt, Value};
use crate::jit::lanes::Cells;
use crate::{INTEGER, functions::Target};

#[derive(Clone, Copy)]
pub(super) enum Input {
    Fresh,
    Scalar,
    Buffer(Value),
    Shared(usize),
    Packed(Value),
}

#[derive(Clone, Copy)]
pub(super) enum Output {
    Buffer(Value),
    Last,
}

pub(super) struct Plan<'a> {
    pub inputs: Vec<Input>,
    pub outputs: Vec<(usize, Output)>,
    statements: Vec<(usize, &'a Expr)>,
}

pub(super) fn square<'a>(target: &Target, args: &'a [Expr]) -> Option<&'a Expr> {
    match args {
        [base, Expr::Literal(2., DOUBLE | INTEGER)] if target.power => Some(base),
        _ => None,
    }
}

// Only operations that propagate a missing double through every enclosing
// expression can defer the validity check to the next assignment.
pub(super) fn arithmetic(expr: &Expr, access: &mut impl FnMut(usize, &[Expr]) -> bool) -> bool {
    match expr {
        Expr::Literal(_, DOUBLE) => true,
        Expr::Scalar(id) => access(*id, &[]),
        Expr::Element(id, at) => access(*id, at),
        Expr::Call(target, args) => square(target, args).is_some_and(|x| arithmetic(x, access)),
        Expr::Unary(op, x) => matches!(op.as_str(), "+" | "-") && arithmetic(x, access),
        Expr::Binary(op, x, y) => {
            matches!(op.as_str(), "+" | "-" | "*" | "/")
                && arithmetic(x, access)
                && arithmetic(y, access)
        }
        _ => false,
    }
}

impl<'a> Plan<'a> {
    pub(super) fn analyze(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        mut access: impl FnMut(usize, &[Expr], bool) -> bool,
    ) -> Option<Self> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let mut plan = Self {
            inputs: vec![Input::Fresh; slots],
            outputs: Vec::new(),
            statements: Vec::new(),
        };
        plan.scan(body, output, &mut access)?;
        Some(plan)
    }

    fn scan(
        &mut self,
        body: &'a [Stmt],
        output: Option<usize>,
        access: &mut impl FnMut(usize, &[Expr], bool) -> bool,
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
            if !arithmetic(rhs, &mut |id, at| access(id, at, false)) || !access(id, indices, true) {
                return None;
            }
            self.statements.push((id, rhs));
        }
        Some(())
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packed_values(&mut self, plan: &Plan, bytes: Value) -> Option<Vec<Local>> {
        let clean = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut packed = Vec::with_capacity(self.locals.len());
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
                Input::Buffer(base) => {
                    let addr = self.b.ins().iadd(base, bytes);
                    self.load_cells(Cells::Pair(addr, 0))
                }
            };
            packed.push(Local::new(self.b, 0, Number(value, DOUBLE), clean));
        }
        let original = std::mem::replace(&mut self.locals, packed);
        for &(id, rhs) in &plan.statements {
            let result = self.expr(rhs)?;
            self.assign(id, &[], result)?;
        }
        let packed = std::mem::replace(&mut self.locals, original);
        Some(packed)
    }

    // Return the number of logical iterations completed. The original
    // emitter handles the tail and every non-contiguous traversal.
    pub(super) fn simd_prefix(&mut self, plan: Plan, count: Value, stride: Value) -> Option<Value> {
        let zero = self.b.ins().iconst(I64, 0);
        let magnitude = self.b.ins().iabs(stride);
        let unit = self.b.ins().icmp_imm_s(I::Equal, magnitude, 1);
        let even = self.b.ins().band_imm_s(count, -2);
        let limit = self.b.ins().select(unit, even, zero);
        let descending = self.b.ins().icmp_imm_s(I::SignedLessThan, stride, 0);
        self.pair_range(zero, limit, |this, k| {
            let delta = this.b.ins().imul(k, stride);
            let bytes = this.b.ins().imul_imm_s(delta, 8);
            let packed = this.packed_values(&plan, bytes)?;
            for (id, output) in plan.outputs {
                let value = this.scalar_value(packed[id]);
                match output {
                    Output::Buffer(base) => {
                        let addr = this.b.ins().iadd(base, bytes);
                        this.store_cells(Cells::Pair(addr, 0), value);
                    }
                    Output::Last => {
                        // R retains the last logical iteration's local variables.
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
