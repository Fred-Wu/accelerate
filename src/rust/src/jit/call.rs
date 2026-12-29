use super::{
    AbiParam, DOUBLE, Emitter, Expr, F, F64, I32, I64, INTEGER, InstBuilder, LOGICAL, Number, Value,
};
use crate::functions::{Adjustment, Target, VectorMath};
use crate::native_registry::Kind;
use cranelift_codegen::ir::Signature;

impl Emitter<'_, '_> {
    // A scalar in a mapped expression is broadcast after its own math
    // call. Only operands with array shape use R's vector math rules.
    fn array_operand(&self, arg: &Expr) -> bool {
        match arg {
            Expr::Scalar(id) => self.locals[*id].buffer.is_some(),
            Expr::Unary(_, x) => self.array_operand(x),
            Expr::Binary(_, a, b) => self.array_operand(a) || self.array_operand(b),
            Expr::Call(_, args) => args.iter().any(|x| self.array_operand(x)),
            _ => false,
        }
    }

    fn vector_math(&mut self, rule: VectorMath, x: Value, ordinary: Value) -> Value {
        let magnitude = self.b.ins().fabs(x);
        let (test, limit, small) = match rule {
            VectorMath::Identity(limit) => {
                // The vector primitive maps either sign of zero to +0.
                let zero = self.b.ins().f64const(0.);
                (F::LessThanOrEqual, limit, self.b.ins().fadd(x, zero))
            }
            VectorMath::Exp => {
                let one = self.b.ins().f64const(1.);
                (
                    F::LessThanOrEqual,
                    f64::EPSILON.sqrt(),
                    self.b.ins().fadd(one, x),
                )
            }
            VectorMath::Cos => {
                let half = self.b.ins().f64const(0.5);
                let one = self.b.ins().f64const(1.);
                let square = self.b.ins().fmul(x, x);
                let term = self.b.ins().fmul(square, half);
                (
                    F::LessThan,
                    (12. * f64::EPSILON).sqrt().sqrt(),
                    self.b.ins().fsub(one, term),
                )
            }
        };
        let bound = self.b.ins().f64const(limit);
        let use_small = self.b.ins().fcmp(test, magnitude, bound);
        self.b.ins().select(use_small, small, ordinary)
    }

    fn distribution_flag(&mut self, arg: &Expr) -> Option<Value> {
        // Includes the logical defaults of stats wrappers.
        if let Expr::Literal(x @ (0. | 1.), _) = arg {
            return Some(self.b.ins().iconst(I32, *x as i64));
        }
        if matches!(arg, Expr::Element(id, _) if self.locals[*id].kind == LOGICAL)
            || self.integer_expr(arg)
        {
            let value = self.integer_value(arg)?;
            return Some(self.b.ins().ireduce(I32, value));
        }
        let Number(value, kind) = self.expr(arg)?;
        if kind == LOGICAL {
            let test = self.truth(value);
            return Some(self.b.ins().uextend(I32, test));
        }
        // stats applies asInteger() to numeric options. Preserve truncation
        // toward zero and leave exceptional values and warnings to R.
        if kind == DOUBLE {
            let limit = self.b.ins().f64const(-(i32::MIN as f64));
            let magnitude = self.b.ins().fabs(value);
            let valid = self.b.ins().fcmp(F::LessThan, magnitude, limit);
            self.guard(valid);
        }
        Some(self.b.ins().fcvt_to_sint_sat(I32, value))
    }

    // Load on the first executed draw so skipped branches leave the seed
    // untouched. R owns the generator, the distribution and the seed format.
    pub(super) fn rng_state(&mut self, begin: bool) {
        let update = self.b.create_block();
        let done = self.b.create_block();
        let drawing = self.b.use_var(self.drawing);
        let (yes, no) = if begin {
            (done, update)
        } else {
            (update, done)
        };
        self.b.ins().brif(drawing, yes, &[], no, &[]);
        self.b.switch_to_block(update);
        let func = if begin {
            extendr_ffi::GetRNGstate as *const ()
        } else {
            extendr_ffi::PutRNGstate as *const ()
        };
        let addr = self.b.ins().iconst(I64, func as i64);
        let sig = self
            .b
            .import_signature(Signature::new(self.b.func.signature.call_conv));
        self.b.ins().call_indirect(sig, addr, &[]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        if begin {
            self.uses_rng = true;
            let one = self.b.ins().iconst(I32, 1);
            self.b.def_var(self.drawing, one);
        }
    }

    pub(super) fn call(&mut self, target: &Target, args: &[Expr]) -> Option<Number> {
        // Record only calls that actually execute. Unvisited branches leave
        // an R function argument's promise untouched.
        if let Some(slot) = target.callable {
            self.read(slot);
        }
        let native = &target.native;
        let offset = usize::from(target.draw_kind.is_some());
        if let Some((count, _)) = args.split_first().filter(|_| offset != 0) {
            let n = self.expr(count)?.0;
            let one = self.b.ins().f64const(1.);
            let single = self.b.ins().fcmp(F::Equal, n, one);
            self.guard(single);
        }
        let args = &args[offset..];
        let (args, deferred) = if let Some(finish) = native.finish_draw {
            let (arg, first) = args.split_last()?;
            (first, Some((finish, arg)))
        } else {
            (args, None)
        };
        let mut result_kind = if target.preserve_integer {
            INTEGER
        } else {
            DOUBLE
        };
        if args.len() != native.args.len() {
            return None;
        }
        let mut signature = Signature::new(self.b.func.signature.call_conv);
        let mut params = Vec::with_capacity(args.len());
        let mut evaluated = Vec::new();
        if !target.source_order.is_empty() {
            evaluated.resize(args.len(), None);
            for &i in &target.source_order {
                evaluated[i] = Some(self.expr(args.get(i)?)?);
            }
        }
        for (i, (kind, arg)) in native.args.iter().zip(args).enumerate() {
            if matches!(kind, Kind::Flag) {
                // Distribution calls are closures. Only eager base primitives
                // have pre-evaluated arguments in source order.
                debug_assert!(evaluated.is_empty());
                signature.params.push(AbiParam::new(I32));
                params.push(self.with_strict_arithmetic(|this| this.distribution_flag(arg))?);
                continue;
            }
            let Number(value, arg_kind) = match evaluated.get(i) {
                Some(value) => (*value)?,
                None => self.expr(arg)?,
            };
            let value = match target.adjustment {
                Some(Adjustment::ScaleFromRate(index)) if i + offset == index => {
                    let one = self.b.ins().f64const(1.);
                    self.b.ins().fdiv(one, value)
                }
                Some(Adjustment::Factorial) => {
                    let one = self.b.ins().f64const(1.);
                    self.b.ins().fadd(value, one)
                }
                Some(Adjustment::BesselScale) if i == 2 => {
                    let scaled = self.truth(value);
                    let one = self.b.ins().f64const(1.);
                    let two = self.b.ins().f64const(2.);
                    self.b.ins().select(scaled, two, one)
                }
                _ => value,
            };
            if target.preserve_integer {
                result_kind = arg_kind.max(result_kind);
            }
            signature.params.push(AbiParam::new(F64));
            params.push(value);
        }
        signature.returns.push(AbiParam::new(F64));
        let sig = self.b.import_signature(signature);
        if let Some(kind) = target.draw_kind {
            result_kind = kind;
            self.rng_state(true);
        }
        let address = self.b.ins().iconst(I64, native.address as i64);
        let call = self.b.ins().call_indirect(sig, address, &params);
        let value = self.b.inst_results(call)[0];
        // A namespace-qualified call invokes the R primitive even on a
        // scalar. Only unqualified scalar calls use R's math bytecodes.
        let value = if let Some(Adjustment::VectorMath { rule, qualified }) = target.adjustment
            && (qualified || (self.map_start.is_some() && self.array_operand(&args[0])))
        {
            self.vector_math(rule, params[0], value)
        } else {
            value
        };
        let value = if let Some((finish, arg)) = deferred {
            let param = self.expr(arg)?.0;
            self.r_api(finish as *const (), &[value, param], Some(F64))?
        } else {
            value
        };
        Some(self.checked(value, result_kind))
    }
}
