//! Process adjacent pairs of doubles in a shape-checked map. Cranelift
//! selects the host instructions. The scalar emitter owns the arithmetic
//! for both the packed prefix and the final unpaired element.
use super::{
    Access, DOUBLE, Emitter, Expr, F, I, I32, I64, InstBuilder, Local, MEM, Number, Run, Stmt,
    Value, Variable,
};
use cranelift_codegen::ir::types::{F64X2, I64X2};
use std::mem::offset_of;

// Only these operators propagate a missing double through every enclosing
// expression. Branches, type conversions and function calls stay scalar.
fn arithmetic(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_, DOUBLE) | Expr::Scalar(_) => true,
        Expr::Unary(op, x) => matches!(op.as_str(), "+" | "-") && arithmetic(x),
        Expr::Binary(op, x, y) => {
            matches!(op.as_str(), "+" | "-" | "*" | "/") && arithmetic(x) && arithmetic(y)
        }
        _ => false,
    }
}

fn straight_line(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Output(expr) => arithmetic(expr),
        Stmt::Set(_, indices, expr) => indices.is_empty() && arithmetic(expr),
        Stmt::Block(stmts) => stmts.iter().all(straight_line),
        _ => false,
    }
}

impl Emitter<'_, '_> {
    pub(super) fn broadcast(&mut self, x: Value) -> Value {
        if self.lane_mask.is_some() {
            self.b.ins().splat(F64X2, x)
        } else {
            x
        }
    }

    // Fold both validity bits across iterations. Checking every assignment
    // also catches a NaN in a temporary overwritten before the final result.
    pub(super) fn check_lanes(&mut self, x: Value) {
        if let Some(mask) = self.lane_mask {
            let previous = self.b.use_var(mask);
            let valid = self.b.ins().fcmp(F::Equal, x, x);
            let combined = self.b.ins().band(previous, valid);
            self.b.def_var(mask, combined);
        }
    }

    pub(super) fn simd_prefix(
        &mut self,
        body: &Stmt,
        access: &[Access],
        position: Variable,
        len: Value,
        run: Value,
    ) -> Option<()> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
            || !access.contains(&Access::Linear)
            || access.iter().zip(&self.locals).any(|(mode, local)| {
                local.kind != DOUBLE
                    || !matches!(mode, Access::Linear | Access::Scalar | Access::Shared(_))
            })
            || !straight_line(body)
        {
            return Some(());
        }

        let mask = self.b.declare_var(I64X2);
        let ones = self.b.ins().iconst(I64, -1);
        let initial = self.b.ins().splat(I64X2, ones);
        self.b.def_var(mask, initial);
        self.lane_mask = Some(mask);
        let limit = self.b.ins().band_imm_s(len, -2);
        let output = self.locals.len() - 1;
        let (dest, _) = self.locals[output].buffer?;
        let clean = self.b.ins().iconst(I32, 0);
        let (top, end) = self.start_loop();
        let i = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, i, limit);
        self.loop_test(more, end);

        // Every linear input has the output length. The even limit keeps
        // both lanes in bounds. R need only provide double alignment.
        let offset = self.b.ins().imul_imm_s(i, 8);
        let mut packed = Vec::with_capacity(self.locals.len());
        for id in 0..self.locals.len() {
            let source = self.locals[id];
            let value = match access.get(id) {
                Some(Access::Linear) => {
                    let addr = self.b.ins().iadd(source.buffer?.0, offset);
                    self.b.ins().load(F64X2, MEM, addr, 0)
                }
                Some(Access::Shared(owner)) => self.scalar_value(packed[usize::from(*owner)]),
                _ => {
                    let scalar = self.scalar_value(source);
                    self.broadcast(scalar)
                }
            };
            packed.push(Local::new(
                self.b,
                source.role,
                Number(value, source.kind),
                clean,
            ));
        }
        let original = std::mem::replace(&mut self.locals, packed);
        self.statement(body, None)?;
        let result = self.scalar_value(self.locals[output]);
        let address = self.b.ins().iadd(dest, offset);
        self.b.ins().store(MEM, result, address, 0);
        let next = self.b.ins().iadd_imm_s(i, 2);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(end);
        self.locals = original;
        self.lane_mask = None;

        // Output storage is private until all packed and scalar checks pass.
        let valid = self.b.use_var(mask);
        let ok = self.b.ins().vall_true(valid);
        self.guard(ok);
        let processed = self.b.use_var(position);
        self.b.ins().store(
            MEM,
            processed,
            run,
            offset_of!(Run, counts.simd_elements) as i32,
        );
        Some(())
    }
}
