//! Compile the expression at the end of a dot product with the same
//! emitter as an ordinary R assignment. A panel calls it with the
//! completed sum and the physical coordinates of the current cell.
use crate::ir::{Expr, Output, Stmt};
use crate::jit::{Emitter, F64, I64, MEM, Number};
use cranelift_codegen::ir::{AbiParam, InstBuilder, StackSlotData, StackSlotKind, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::Module;

impl Emitter<'_, '_> {
    pub(super) fn compile_output(
        &mut self,
        output: Output,
        axes: [usize; 3],
        offsets: [i64; 3],
        saved: &mut Vec<(usize, i32)>,
    ) -> Option<[Value; 2]> {
        // The R thread captures invariant scalars before dispatch. Only
        // the worker owning the final cell publishes outgoing bindings.
        let layout = StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (self.locals.len() * 8) as u32,
            3,
        );
        let area = self.b.create_sized_stack_slot(layout);
        let bindings = self.b.ins().stack_addr(I64, area, 0);
        let mut scalars = Vec::new();
        for id in 0..self.locals.len() {
            if output.inputs & (1 << id) == 0 || axes.contains(&id) || id == output.acc {
                continue;
            }
            if self.locals[id].buffer.is_some() {
                self.read(id);
            } else {
                let Number(v, kind) = self.expr(&Expr::Scalar(id))?;
                self.b.ins().store(MEM, v, bindings, (8 * id) as i32);
                scalars.push((id, kind));
            }
        }
        let mut ctx = self.module.make_context();
        ctx.func
            .signature
            .params
            .extend([I64, I64, I64, I64, I64, F64, I64].map(AbiParam::new));
        ctx.func.signature.returns.push(AbiParam::new(F64));
        let id = self
            .module
            .declare_anonymous_function(&ctx.func.signature)
            .ok()?;
        let mut context = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let [slots, values, row, col, end, sum, last]: [Value; 7] =
            b.block_params(entry).try_into().ok()?;
        let roles: Vec<_> = self.locals.iter().map(|l| l.role).collect();
        // Only arithmetic on checked numerical inputs can reach here.
        // No loop, R callback or poll is emitted into the worker.
        let mut emit = Emitter::new(
            &mut b,
            [slots, slots],
            self.check,
            &roles,
            self.initial_slots,
            &[],
            self.module,
        );
        emit.arithmetic = self.arithmetic;
        for (slot, kind) in scalars {
            let v = emit.b.ins().load(F64, MEM, values, (slot * 8) as i32);
            emit.assign(slot, &[], Number(v, kind))?;
        }
        for ((slot, index), shift) in axes.into_iter().zip([row, col, end]).zip(offsets) {
            let counter = emit.b.ins().iadd_imm_s(index, -shift);
            emit.assign_integer(slot, counter)?;
        }
        let result = emit.output_value(output, sum)?;
        let done = emit.b.create_block();
        let publish = emit.b.create_block();
        emit.b.ins().brif(last, publish, &[], done, &[]);
        emit.b.switch_to_block(publish);
        for slot in std::iter::once(output.acc).chain(output.definitions().filter_map(|def| {
            if let Stmt::Set(slot, ..) = def {
                Some(*slot)
            } else {
                None
            }
        })) {
            let local = emit.locals[slot];
            let v = emit.scalar_value(local);
            emit.b.ins().store(MEM, v, values, (8 * slot) as i32);
            saved.push((slot, local.kind));
        }
        emit.b.ins().jump(done, &[]);
        emit.b.switch_to_block(done);
        emit.b.ins().return_(&[result.0]);
        emit.b.switch_to_block(emit.bail);
        let invalid = emit.b.ins().f64const(f64::NAN);
        emit.b.ins().return_(&[invalid]);
        b.seal_all_blocks();
        b.finalize(self.module.target_config());
        self.stores.push((id, ctx));
        let func = self.module.declare_func_in_func(id, self.b.func);
        Some([self.b.ins().func_addr(I64, func), bindings])
    }
}
