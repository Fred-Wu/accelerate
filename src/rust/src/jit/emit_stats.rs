//! Call a stats export on scalar inputs directly from the generated loop.
//! R_tryCatch surrounds the kernel and owns unwinding on an R condition.
use super::{
    AbiParam, DOUBLE, Emitter, F64, I32, I64, INTEGER, InstBuilder, LAYOUT, LOGICAL, Number, Slot,
    Value, WRITE, field,
};
use crate::syntax::{StatArg, StatCall};
use cranelift_codegen::ir::{Signature, Type};
use extendr_api::prelude::*;
use extendr_ffi::{self as ffi, SEXP};
use std::mem::offset_of;

enum Input {
    Constant,
    Scalar(Number),
    Vector(Value),
}

#[allow(improper_ctypes)]
unsafe extern "C" {
    fn SETCAR(cell: SEXP, value: SEXP) -> SEXP;
    fn Rf_eval(expr: SEXP, env: SEXP) -> SEXP;
    fn Rf_asReal(x: SEXP) -> f64;
    fn Rf_ScalarReal(x: f64) -> SEXP;
    fn Rf_ScalarLogical(x: i32) -> SEXP;
}

impl Emitter<'_, '_> {
    pub(super) fn r_api(
        &mut self,
        addr: *const (),
        args: &[Value],
        result: Option<Type>,
    ) -> Option<Value> {
        let mut sig = Signature::new(self.b.func.signature.call_conv);
        for &arg in args {
            sig.params
                .push(AbiParam::new(self.b.func.dfg.value_type(arg)));
        }
        if let Some(ty) = result {
            sig.returns.push(AbiParam::new(ty));
        }
        let sig = self.b.import_signature(sig);
        let address = self.b.ins().iconst(I64, addr as i64);
        let call = self.b.ins().call_indirect(sig, address, args);
        self.b.inst_results(call).first().copied()
    }

    pub(super) fn stat(&mut self, stat: &StatCall) -> Option<Number> {
        // Finish every potentially failing input guard before pushing
        // anything on R's protection stack.
        let mut args = Vec::new();
        for arg in &stat.args {
            args.push(match arg {
                StatArg::Constant => Input::Constant,
                StatArg::Scalar(expr) => Input::Scalar(self.expr(expr)?),
                StatArg::Flag(expr) => {
                    Input::Scalar(self.with_strict_arithmetic(|this| this.expr(expr))?)
                }
                StatArg::Vector(id) => {
                    if self.locals[*id].role & WRITE != 0 {
                        return None;
                    }
                    self.read(*id);
                    let object = self.b.ins().load(
                        I64,
                        LAYOUT,
                        self.base,
                        field(*id, offset_of!(Slot, object)),
                    );
                    Input::Vector(object)
                }
            });
        }
        // The plan roots both the template and the namespace. Use a fresh
        // call so evaluation never edits the original R expression.
        let template = self
            .b
            .ins()
            .iconst(I64, unsafe { stat.template.get() } as i64);
        let env = self
            .b
            .ins()
            .iconst(I64, unsafe { stat.namespace.get() } as i64);
        let call = self.r_api(ffi::Rf_duplicate as _, &[template], Some(I64))?;
        self.r_api(ffi::Rf_protect as _, &[call], Some(I64));
        let mut cell = call;
        for arg in args {
            cell = self.r_api(ffi::CDR as _, &[cell], Some(I64))?;
            let boxed = match arg {
                Input::Constant => continue,
                Input::Vector(object) => object,
                Input::Scalar(Number(value, DOUBLE)) => {
                    self.r_api(Rf_ScalarReal as _, &[value], Some(I64))?
                }
                Input::Scalar(Number(value, kind)) => {
                    let f = if kind == LOGICAL {
                        Rf_ScalarLogical as _
                    } else {
                        ffi::Rf_ScalarInteger as _
                    };
                    let v = self.b.ins().fcvt_to_sint_sat(I32, value);
                    self.r_api(f, &[v], Some(I64))?
                }
            };
            self.r_api(SETCAR as _, &[cell, boxed], Some(I64));
        }
        let result = self.r_api(Rf_eval as _, &[call, env], Some(I64))?;
        self.r_api(ffi::Rf_protect as _, &[result], Some(I64));
        let value = self.r_api(Rf_asReal as _, &[result], Some(F64))?;
        let count = self.b.ins().iconst(I32, 2);
        self.r_api(ffi::Rf_unprotect as _, &[count], None);
        Some(self.checked(value, if stat.integer { INTEGER } else { DOUBLE }))
    }
}
