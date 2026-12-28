use super::{AbiParam, DOUBLE, Emitter, Expr, F, F64, I32, I64, INTEGER, InstBuilder, Number};
use crate::functions::{Adjustment, Target};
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
            match kind {
                Kind::Double => {
                    signature.params.push(AbiParam::new(F64));
                    params.push(value);
                }
                Kind::Flag => {
                    signature.params.push(AbiParam::new(I32));
                    // stats converts distribution options with asInteger().
                    // Truncate fractions and leave coercion warnings to R.
                    if arg_kind == DOUBLE {
                        let limit = self.b.ins().f64const(-(i32::MIN as f64));
                        let magnitude = self.b.ins().fabs(value);
                        let valid = self.b.ins().fcmp(F::LessThan, magnitude, limit);
                        self.guard(valid);
                    }
                    params.push(self.b.ins().fcvt_to_sint_sat(I32, value));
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
        let value = if let Some((finish, arg)) = deferred {
            let param = self.expr(arg)?.0;
            self.r_api(finish as *const (), &[value, param], Some(F64))?
        } else {
            value
        };
        Some(self.checked(value, result_kind))
    }
}
