use super::{
    AbiParam, DOUBLE, Emitter, Expr, F, F64, I, I32, I64, INTEGER, InstBuilder, MEM, Number, Value,
};
use crate::functions::{Adjustment, NearZero, Target};
use crate::native_registry::Kind;
use cranelift_codegen::ir::Signature;

impl Emitter<'_, '_> {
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
        for (i, (kind, arg)) in native.args.iter().zip(args).enumerate() {
            let Number(value, arg_kind) = self.expr(arg)?;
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
            match kind {
                Kind::Double => {
                    signature.params.push(AbiParam::new(F64));
                    params.push(value);
                }
                Kind::Flag => {
                    signature.params.push(AbiParam::new(I32));
                    let boolean = self.truth(value);
                    params.push(self.b.ins().uextend(I32, boolean));
                }
            }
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
        if let Some(rule) = target.rounding {
            self.check_rounding(rule, params[0], value);
        }
        Some(self.checked(value, result_kind))
    }

    // Only publish a native result when both R execution paths agree.
    // Compare the bits as a later division can distinguish +0 from -0.
    fn check_rounding(&mut self, rule: NearZero, x: Value, result: Value) {
        let (limit, approx) = match rule {
            NearZero::Identity(limit) => {
                let zero = self.b.ins().f64const(0.);
                (limit, self.b.ins().fadd(x, zero))
            }
            NearZero::Exp => {
                let one = self.b.ins().f64const(1.);
                (f64::EPSILON.sqrt(), self.b.ins().fadd(one, x))
            }
            NearZero::Cos => {
                let one = self.b.ins().f64const(1.);
                let half = self.b.ins().f64const(0.5);
                let square = self.b.ins().fmul(x, x);
                let offset = self.b.ins().fmul(square, half);
                (
                    (12. * f64::EPSILON).sqrt().sqrt(),
                    self.b.ins().fsub(one, offset),
                )
            }
        };
        let magnitude = self.b.ins().fabs(x);
        let limit = self.b.ins().f64const(limit);
        let outside = self.b.ins().fcmp(F::GreaterThan, magnitude, limit);
        let actual = self.b.ins().bitcast(I64, MEM, result);
        let expected = self.b.ins().bitcast(I64, MEM, approx);
        let same = self.b.ins().icmp(I::Equal, actual, expected);
        let safe = self.b.ins().bor(outside, same);
        self.guard(safe);
    }
}
