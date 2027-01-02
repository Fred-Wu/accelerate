//! Compile the expression at the end of a dot product with the same
//! emitter as an ordinary R assignment. A panel calls it with the
//! physical coordinates and one column of complete register sums.
use super::ROWS;
use crate::ir::{Expr, Output, Stmt};
use crate::jit::{Emitter, F64, I, I64, MEM, Number, lanes::Cells, variable};
use cranelift_codegen::ir::{AbiParam, InstBuilder, StackSlotData, StackSlotKind, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::Module;

impl Emitter<'_, '_> {
    pub(super) fn compile_output(
        &mut self,
        output: Output,
        dst: usize,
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
                let Number(v, kind, _) = self.expr(&Expr::Scalar(id))?;
                self.b.ins().store(MEM, v, bindings, (8 * id) as i32);
                scalars.push((id, kind));
            }
        }
        let mut ctx = self.module.make_context();
        ctx.func
            .signature
            .params
            .extend([I64; 8].map(AbiParam::new));
        ctx.func.signature.returns.push(AbiParam::new(I64));
        let id = self
            .module
            .declare_anonymous_function(&ctx.func.signature)
            .ok()?;
        let mut context = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let [slots, values, row, col, end, sums, old, count]: [Value; 8] =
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
            emit.assign(slot, &[], Number::fixed(v, kind))?;
        }
        for ((slot, index), shift) in axes.into_iter().zip([row, col, end]).zip(offsets) {
            let counter = emit.b.ins().iadd_imm_s(index, -shift);
            emit.assign_integer(slot, counter)?;
        }
        // A complete group may evaluate the same expression on pairs.
        // A tail or the publishing cell uses the scalar expression below.
        if independent_indices(output) {
            let single = emit.b.create_block();
            let full = emit.b.ins().icmp_imm_s(I::Equal, count, ROWS as i64);
            emit.loop_test(full, single);
            emit.with_pairs(|this| {
                for offset in (0..ROWS).step_by(2) {
                    this.output_pair(output, dst, axes[0], sums, old, offset as i32)?;
                }
                Some(())
            })?;
            emit.b.ins().return_(&[count]);
            emit.b.switch_to_block(single);
        }
        let sum = emit.b.ins().load(F64, MEM, sums, 0);
        let result = emit.output_value(output, sum)?;
        emit.b.ins().store(MEM, result.0, sums, 0);
        let last = emit.b.ins().icmp_imm_s(I::Equal, count, 1);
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
        let one = emit.b.ins().iconst(I64, 1);
        emit.b.ins().return_(&[one]);
        emit.b.switch_to_block(emit.bail);
        let invalid = emit.b.ins().iconst(I64, 0);
        emit.b.ins().return_(&[invalid]);
        b.seal_all_blocks();
        b.finalize(self.module.target_config());
        self.stores.push((id, ctx));
        let func = self.module.declare_func_in_func(id, self.b.func);
        Some([self.b.ins().func_addr(I64, func), bindings])
    }

    fn output_pair(
        &mut self,
        output: Output,
        dst: usize,
        row: usize,
        sums: Value,
        old: Value,
        offset: i32,
    ) -> Option<()> {
        let mut packed = self.locals.clone();
        let start = self.b.use_var(self.locals[row].scalar);
        let indices = [0, 1].map(|lane| self.b.ins().iadd_imm_s(start, i64::from(offset) + lane));
        for (id, local) in packed.iter_mut().enumerate() {
            if id == output.acc || output.inputs & (1 << id) == 0 || local.buffer.is_some() {
                continue;
            }
            let v = if id == row {
                let [lo, hi] = indices.map(|v| self.b.ins().fcvt_from_sint(F64, v));
                self.pair(lo, hi)
            } else {
                let scalar = self.scalar_value(*local);
                self.splat_pair(scalar)
            };
            local.scalar = variable(self.b, v);
        }
        // Reuse the scalar subscript guards for additional operands. The
        // destination itself has already been checked for the entire span.
        let mask = self.lane_mask.take();
        for rhs in expressions(output) {
            crate::ir::arithmetic(rhs, Some(&mut 0), &mut |id, at| {
                if at.is_empty() {
                    return true;
                }
                let v = if id == dst {
                    self.load_cells(Cells::Pair(old, offset * 8))
                } else {
                    let mut pair = [start; 2];
                    for (v, index) in pair.iter_mut().zip(indices) {
                        if self.assign_integer(row, index).is_none() {
                            return false;
                        }
                        let Some(addr) = self.address(id, at) else {
                            return false;
                        };
                        let x = self.load_element(id, addr);
                        self.require_value(x);
                        *v = x.0;
                    }
                    self.pair(pair[0], pair[1])
                };
                self.packed_reads.push(packed.len());
                let mut local = self.locals[id];
                local.scalar = variable(self.b, v);
                packed.push(local);
                true
            })?;
        }
        self.assign_integer(row, start)?;
        self.lane_mask = mask;
        self.packed_reads.reverse();
        let original = std::mem::replace(&mut self.locals, packed);
        let pair = Cells::Pair(sums, offset * 8);
        let sum = self.load_cells(pair);
        let result = self.output_value(output, sum)?;
        self.check_lanes(result.0);
        self.store_cells(pair, result.0);
        debug_assert!(self.packed_reads.is_empty());
        self.locals = original;
        Some(())
    }
}

fn expressions<'a>(out: Output<'a>) -> impl Iterator<Item = &'a Expr> {
    out.definitions()
        .filter_map(|s| match s {
            Stmt::Set(_, _, rhs) => Some(rhs),
            _ => None,
        })
        .chain([out.value])
}

// A subscript that needs a value defined within the output expression
// cannot be preloaded. Retain the sequential scalar assignments.
fn independent_indices(out: Output) -> bool {
    let mut written = 1u64 << out.acc;
    for def in out.definitions() {
        if let Stmt::Set(id, ..) = def {
            written |= 1 << id;
        }
    }
    expressions(out).all(|x| {
        crate::ir::arithmetic(x, Some(&mut 0), &mut |_, indices| {
            indices.iter().all(|i| i.bindings() & written == 0)
        })
        .is_some()
    })
}
