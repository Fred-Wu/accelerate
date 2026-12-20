//! Call an R closure directly from the numerical loop. No Rust frame is
//! entered for each call. The caller owns the argument cells and R catches
//! any condition outside the generated code.
use super::{
    DOUBLE, Emitter, Expr, F64, I32, I64, InstBuilder, LAYOUT, Local, Number, Program, Slot,
    UNBOUND, field,
};
use extendr_ffi::{self as ffi, SEXP};
use std::mem::offset_of;

#[allow(improper_ctypes)]
unsafe extern "C" {
    fn SETCAR(cell: SEXP, value: SEXP) -> SEXP;
    fn Rf_eval(expr: SEXP, env: SEXP) -> SEXP;
    fn Rf_asReal(x: SEXP) -> f64;
    fn Rf_ScalarReal(x: f64) -> SEXP;
}

impl Emitter<'_, '_> {
    pub(super) fn helper(
        &mut self,
        id: usize,
        args: &[Expr],
        allow_missing: bool,
    ) -> Option<Number> {
        self.increment(1);
        self.read(id);
        let slot = self.locals[id];
        if let Some(program) = self.inlined.clone() {
            return self.inline_scalar(&program, args);
        }
        let call = self
            .b
            .ins()
            .load(I64, LAYOUT, self.base, field(id, offset_of!(Slot, object)));
        let frame = self
            .b
            .ins()
            .load(I64, LAYOUT, self.base, field(id, offset_of!(Slot, data)));
        let mut cell = call;
        for arg in args {
            let Number(value, DOUBLE) = self.expr_value(arg, true)? else {
                return None;
            };
            cell = self.r_api(ffi::CDR as _, &[cell], Some(I64))?;
            let boxed = self.r_api(Rf_ScalarReal as _, &[value], Some(I64))?;
            self.r_api(SETCAR as _, &[cell, boxed], Some(I64));
        }
        let answer = self.r_api(Rf_eval as _, &[call, frame], Some(I64))?;
        let value = self.r_api(Rf_asReal as _, &[answer], Some(F64))?;
        if allow_missing && slot.kind == DOUBLE {
            Some(Number(value, DOUBLE))
        } else {
            Some(self.checked(value, slot.kind))
        }
    }

    // Evaluate arguments in the loop scope. A fresh set of SSA variables
    // separates helper assignments from caller variables with the same name.
    fn inline_scalar(&mut self, program: &Program, args: &[Expr]) -> Option<Number> {
        let zero = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut locals = Vec::with_capacity(program.roles.len());
        for (i, &role) in program.roles.iter().enumerate() {
            let value = match args.get(i) {
                Some(arg) => self.expr(arg)?,
                None => Number(empty, UNBOUND),
            };
            locals.push(Local::new(self.b, role, value, zero));
        }
        let outer = std::mem::replace(&mut self.locals, locals);
        self.statement(&program.body, None)?;
        let output = self.locals.len() - 1;
        self.read(output);
        let slot = self.locals[output];
        let value = self.scalar_value(slot);
        self.locals = outer;
        Some(Number(value, slot.kind))
    }
}
