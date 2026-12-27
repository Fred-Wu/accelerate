//! Compile a packed fold once per loop. The row pairs and independent
//! columns live in registers while the pass index advances in R order.
use super::{BAND_COLUMNS, COLS, ROWS};
use crate::ir::FoldOps;
use crate::jit::{Emitter, F, F64, I, I32, I64, MEM, variable};
use cranelift_codegen::ir::{AbiParam, InstBuilder, Value, types::F64X2};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::Module;

pub(super) type Kernel = unsafe extern "C" fn(*mut f64, *const u8, *const f64, usize, usize, isize);

impl Emitter<'_, '_> {
    pub(super) fn compile_fold(
        &mut self,
        ops: FoldOps,
        sparse: bool,
        band: bool,
        narrow: bool,
    ) -> Option<Value> {
        let mut ctx = self.module.make_context();
        ctx.func
            .signature
            .params
            .extend([I64; 6].map(AbiParam::new));
        let id = self
            .module
            .declare_anonymous_function(&ctx.func.signature)
            .ok()?;
        let mut context = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let [dst, left, right, depth, width, stride]: [Value; 6] =
            b.block_params(entry).try_into().ok()?;
        if band {
            // Apply one pivot across the remaining dependent rows.
            // Adjacent right-hand sides share each row's coefficient.
            let pivot = b.create_block();
            let rectangle = b.create_block();
            let single = b.ins().icmp_imm_s(I::Equal, width, BAND_COLUMNS as i64);
            b.ins().brif(single, pivot, &[], rectangle, &[]);
            b.switch_to_block(pivot);
            let values = std::array::from_fn::<_, { BAND_COLUMNS / 2 }, _>(|i| {
                b.ins().load(F64X2, MEM, right, (i * 16) as i32)
            });
            let coeff = variable(&mut b, left);
            let row = variable(&mut b, dst);
            let remaining = variable(&mut b, depth);
            let top = b.create_block();
            let done = b.create_block();
            b.ins().jump(top, &[]);
            b.switch_to_block(top);
            let x = b.use_var(coeff);
            let out = b.use_var(row);
            // Rectangular strips are widened during packing. The band
            // reads the original storage and propagates NA to its guard.
            let scalar = if narrow {
                let v = b.ins().load(I32, MEM, x, 0);
                let missing = b.ins().icmp_imm_s(I::Equal, v, i32::MIN as i64);
                let value = b.ins().fcvt_from_sint(F64, v);
                let nan = b.ins().f64const(f64::NAN);
                b.ins().select(missing, nan, value)
            } else {
                b.ins().load(F64, MEM, x, 0)
            };
            let lhs = b.ins().splat(F64X2, scalar);
            for (i, rhs) in values.into_iter().enumerate() {
                let offset = (i * 16) as i32;
                let prior = b.ins().load(F64X2, MEM, out, offset);
                let next = ops.emit(&mut b, self.arithmetic, prior, lhs, rhs);
                b.ins().store(MEM, next, out, offset);
            }
            let x = b.ins().iadd(x, stride);
            let out = b.ins().iadd_imm_s(out, (8 * BAND_COLUMNS) as i64);
            b.def_var(coeff, x);
            b.def_var(row, out);
            let left = b.use_var(remaining);
            let left = b.ins().iadd_imm_s(left, -1);
            b.def_var(remaining, left);
            b.ins().brif(left, top, &[], done, &[]);
            b.switch_to_block(done);
            b.ins().return_(&[]);
            b.switch_to_block(rectangle);
        }
        let full = b.create_block();
        let tail = b.create_block();
        let wide = b.ins().icmp_imm_s(I::Equal, width, COLS as i64);
        b.ins().brif(wide, full, &[], tail, &[]);
        // Packing presents either a whole group or one remaining column.
        // The calling thread polls interrupts between bounded batches.
        for (block, cols) in [(full, COLS), (tail, 1)] {
            b.switch_to_block(block);
            let sums: Vec<_> = (0..cols * ROWS / 2)
                .map(|i| {
                    let seed = b.ins().load(F64X2, MEM, dst, (i * 16) as i32);
                    variable(&mut b, seed)
                })
                .collect();
            let row = variable(&mut b, left);
            let col = variable(&mut b, right);
            let remaining = variable(&mut b, depth);
            let top = b.create_block();
            let done = b.create_block();
            b.ins().jump(top, &[]);
            b.switch_to_block(top);
            let x = b.use_var(row);
            let y = b.use_var(col);
            // A partially active column is packed on its own. Skip
            // the entire pass when R would skip the guarded assignment.
            let advance = b.create_block();
            if sparse && cols == 1 {
                let active = b.create_block();
                let v = b.ins().load(F64, MEM, y, 0);
                let zero = b.ins().f64const(0.);
                let skip = b.ins().fcmp(F::Equal, v, zero);
                b.ins().brif(skip, advance, &[], active, &[]);
                b.switch_to_block(active);
            }
            let pairs = std::array::from_fn::<_, { ROWS / 2 }, _>(|i| {
                b.ins().load(F64X2, MEM, x, (i * 16) as i32)
            });
            for (j, column) in sums.as_chunks::<{ ROWS / 2 }>().0.iter().enumerate() {
                let scalar = b.ins().load(F64, MEM, y, (j * 8) as i32);
                let rhs = b.ins().splat(F64X2, scalar);
                for (&sum, lhs) in column.iter().zip(pairs) {
                    let prior = b.use_var(sum);
                    let next = ops.emit(&mut b, self.arithmetic, prior, lhs, rhs);
                    b.def_var(sum, next);
                }
            }
            b.ins().jump(advance, &[]);
            b.switch_to_block(advance);
            let next_x = b.ins().iadd_imm_s(x, (8 * ROWS) as i64);
            let next_y = b.ins().iadd_imm_s(y, (8 * cols) as i64);
            b.def_var(row, next_x);
            b.def_var(col, next_y);
            let left = b.use_var(remaining);
            let left = b.ins().iadd_imm_s(left, -1);
            b.def_var(remaining, left);
            b.ins().brif(left, top, &[], done, &[]);
            b.switch_to_block(done);
            for (i, sum) in sums.into_iter().enumerate() {
                let v = b.use_var(sum);
                b.ins().store(MEM, v, dst, (i * 16) as i32);
            }
            b.ins().return_(&[]);
        }
        b.seal_all_blocks();
        b.finalize(self.module.target_config());
        self.stores.push((id, ctx));
        let func = self.module.declare_func_in_func(id, self.b.func);
        Some(self.b.ins().func_addr(I64, func))
    }
}
