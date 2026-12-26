use super::{
    AbiParam, Block, Emitter, FunctionBuilder, FunctionBuilderContext, I, I64, InstBuilder,
    JITModule, MEM, Module, Run, offset_of,
};
use cranelift_codegen::{ir::Signature, isa::CallConv};
use cranelift_module::FuncId;

unsafe extern "C" {
    #[allow(improper_ctypes, reason = "SEXP is an opaque pointer")]
    pub(super) fn accelerate_check_interrupt() -> extendr_ffi::SEXP;
}

pub(super) fn declare(module: &mut JITModule) -> Option<FuncId> {
    let mut sig = Signature::new(CallConv::PreserveAll);
    sig.params.push(AbiParam::new(I64));
    module.declare_anonymous_function(&sig).ok()
}

// Save live registers only on a poll. A normal C call inside the loop
// can force the accumulator onto the stack on every iteration.
pub(super) fn define(module: &mut JITModule, id: FuncId) -> Option<cranelift_codegen::Context> {
    let mut ctx = module.make_context();
    let native = ctx.func.signature.call_conv;
    ctx.func.signature = module
        .declarations()
        .get_function_decl(id)
        .signature
        .clone();
    let mut context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let run = b.block_params(entry)[0];
    let threads = b.ins().load(I64, MEM, run, offset_of!(Run, threads) as i32);
    let poll = b.create_block();
    let done = b.create_block();
    b.ins().brif(threads, poll, &[], done, &[]);
    b.switch_to_block(poll);
    let mut sig = Signature::new(native);
    sig.returns.push(AbiParam::new(I64));
    let sig = b.import_signature(sig);
    let addr = b
        .ins()
        .iconst(I64, accelerate_check_interrupt as *const () as i64);
    let call = b.ins().call_indirect(sig, addr, &[]);
    let result = b.inst_results(call)[0];
    b.ins()
        .store(MEM, result, run, offset_of!(Run, condition) as i32);
    b.ins().jump(done, &[]);
    b.switch_to_block(done);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(module.target_config());
    super::define(module, id, &mut ctx)?;
    Some(ctx)
}

impl Emitter<'_, '_> {
    // Share the counter across nested loops. Every back edge, including
    // next, reaches a header even when the loop has no finite bound.
    pub(super) fn loop_header(&mut self) -> Block {
        self.group_header(1)
    }

    pub(super) fn group_header(&mut self, factor: i64) -> Block {
        // Record full loop headers only. A straight-line tail may poll
        // for two steps without emitting another loop.
        match factor {
            2 => self.unrolled.by_two += 1,
            4 => self.unrolled.by_four += 1,
            _ => {}
        }
        let top = self.b.create_block();
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(top);
        self.poll_group(factor);
        top
    }

    pub(super) fn poll_group(&mut self, factor: i64) {
        debug_assert!(factor > 0 && factor <= 65536 && (factor & (factor - 1)) == 0);
        self.has_loops = true;
        let count = self.b.use_var(self.poll_count);
        let next = self.b.ins().iadd_imm_s(count, factor);
        self.b.def_var(self.poll_count, next);
        // Poll if this group crosses a multiple of 65536. Other loops can
        // leave the shared count unaligned, so test the whole first group.
        let skip = self.b.ins().band_imm_s(next, 65536 - factor);
        let check = self.b.create_block();
        let resume = self.b.create_block();
        self.b.set_cold_block(check);
        self.b.ins().brif(skip, resume, &[], check, &[]);
        self.b.switch_to_block(check);
        self.b.ins().call(self.check, &[self.run]);
        let result = self
            .b
            .ins()
            .load(I64, MEM, self.run, offset_of!(Run, condition) as i32);
        let nil = unsafe { extendr_ffi::R_NilValue };
        let ok = self.b.ins().icmp_imm_s(I::Equal, result, nil as i64);
        self.b.ins().brif(ok, resume, &[], self.bail, &[]);
        self.b.switch_to_block(resume);
    }
}
