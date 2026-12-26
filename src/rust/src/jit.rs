mod arithmetic;
pub(crate) use arithmetic::Arithmetic;
mod bounds;
mod call;
mod counted;
mod dependence;
mod emit_stats;
mod hardware;
pub(super) use hardware::HOST;
mod helper;
mod integer;
mod interrupt;
mod jam;
mod lanes;
mod locality;
mod map;
mod offsets;
mod parallel;
mod range;
mod reduction;
mod sequence;
mod simd;
#[cfg(all(windows, target_arch = "x86_64"))]
mod unwind;
mod updates;

use super::ir::shape::Access;
use super::ir::{Buffer, Expr, Op, Schedule, Stmt};
use super::runtime::{Entry, Rmath};
use super::{DOUBLE, INDEX, INTEGER, LOGICAL, Slot, UNBOUND, VECTOR, WRITE};
use crate::syntax::Program;
use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, Value,
    condcodes::{FloatCC as F, IntCC as I},
    types::{F64, I32, I64},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::mem::{offset_of, size_of};
use std::rc::Rc;

#[repr(C)]
struct Run {
    map_start: usize,
    map_len: usize,
    threads: usize,
    slots: *mut Slot,
    completed: i32,
    condition: extendr_ffi::SEXP,
    counts: Counts,
    panels: parallel::Workers,
    scratch: Vec<u64>,
}

#[repr(C)]
#[derive(Default)]
pub struct Counts {
    pub scratch_bytes: u64,
    pub workers: u64,
    pub distributions: u64,
    pub packed_panels: u64,
    pub packed_tiles: u64,
    pub iterations: u64,
    pub calls: u64,
    pub simd_elements: u64,
    pub blocked_panels: u64,
    pub register_columns: u64,
    pub fixed_updates: u64,
    pub reduction_tiles: u64,
    pub jammed_by_2: u64,
    pub jammed_by_4: u64,
    pub jammed_by_8: u64,
}

// The pointer never leaves its owning plan.
pub struct Kernel {
    buffers: Vec<Buffer>,
    indexed: Option<parallel::Indexed>,
    parallel_map: bool,
    module: Option<JITModule>,
    #[cfg(all(windows, target_arch = "x86_64"))]
    unwind: unwind::Table,
    entry: Entry,
    pub output_kind: Option<i32>,
    pub compact_updates: bool,
    pub unrolled: UnrolledLoops,
}

// Count emitted loops once at compilation, outside the generated code.
#[derive(Clone, Copy, Default)]
pub struct UnrolledLoops {
    pub by_two: usize,
    pub by_four: usize,
}

impl Kernel {
    pub fn run(
        &self,
        slots: &mut [Slot],
        math: Option<&Rmath>,
        helper: Option<&Rmath>,
    ) -> Result<Option<Counts>, extendr_api::Robj> {
        // Private results have the current shape of their R destination.
        // Never cache a data address or expose a temporary as an R binding.
        if self.buffers.is_empty() {
            return self.execute(slots, math, helper);
        }
        let mut frame = slots.to_vec();
        frame.extend(self.buffers.iter().map(|b| b.slot(slots)));
        let mut outcome = self.execute(&mut frame, math, helper)?;
        if let Some(counts) = &mut outcome {
            // Count each selected site once per successful invocation,
            // excluding alternatives skipped by enclosing control flow.
            counts.distributions = frame[slots.len()..]
                .iter()
                .filter(|s| s.len != 0 && s.read != 0)
                .count() as u64;
            slots.copy_from_slice(&frame[..slots.len()]);
        }
        Ok(outcome)
    }

    fn execute(
        &self,
        slots: &mut [Slot],
        math: Option<&Rmath>,
        helper: Option<&Rmath>,
    ) -> Result<Option<Counts>, extendr_api::Robj> {
        let mut run = Run {
            threads: parallel::threads(),
            map_start: 0,
            map_len: slots.last().map_or(0, |s| s.len as usize),
            slots: slots.as_mut_ptr(),
            completed: 0,
            condition: unsafe { extendr_ffi::R_NilValue },
            counts: Counts::default(),
            panels: Default::default(),
            scratch: Vec::new(),
        };
        let length = self.indexed.as_ref().and_then(|plan| plan.length(slots));
        if self.indexed.is_some() {
            run.map_len = length.unwrap_or(usize::MAX);
        }
        let data = std::ptr::from_mut(&mut run).cast();
        unsafe {
            let condition = if (self.parallel_map || length.is_some())
                && run.threads > 1
                && run.map_len >= 1 << 20
            {
                run.chunks(self.entry, self.indexed.as_ref(), slots.len());
                run.condition
            } else if let Some(math) = math {
                math.run(self.entry, data, helper)
            } else {
                (self.entry)(data)
            };
            if condition != extendr_ffi::R_NilValue {
                return Err(extendr_api::Robj::from_sexp(condition));
            }
        }
        run.counts.scratch_bytes = (run.scratch.len() * size_of::<u64>()) as u64;
        Ok((run.completed != 0).then_some(run.counts))
    }
}

// Called only on entry to a selected traversal. A site consumes all
// its results before another can start, including joining panel workers.
unsafe extern "C" fn scratch(run: *mut Run, id: usize) -> *mut u64 {
    // SAFETY: Generated code passes the active invocation and an index
    // into its private slot suffix. Only the calling thread resizes it.
    let (storage, slot) = unsafe { (&mut (*run).scratch, &mut *(*run).slots.add(id)) };
    let words = slot.byte_len().div_ceil(size_of::<u64>());
    if words > storage.len() {
        if storage.try_reserve_exact(words - storage.len()).is_err() {
            return std::ptr::null_mut();
        }
        storage.resize(words, 0);
    }
    let data = storage.as_mut_ptr();
    slot.data = data.cast();
    data
}

impl Drop for Kernel {
    fn drop(&mut self) {
        #[cfg(all(windows, target_arch = "x86_64"))]
        self.unwind.unregister();
        if let Some(module) = self.module.take() {
            unsafe { module.free_memory() }
        }
    }
}

fn define(
    module: &mut JITModule,
    id: cranelift_module::FuncId,
    ctx: &mut cranelift_codegen::Context,
) -> Option<()> {
    if !module.isa().flags().enable_verifier() {
        ctx.verify(module.isa()).ok()?;
    }
    module.define_function(id, ctx).ok()
}

pub fn compile(
    program: &Program,
    slots: &[Slot],
    inlined: Option<Rc<Program>>,
    access: &[Access],
    single_use: bool,
    arithmetic: Arithmetic,
) -> Option<Kernel> {
    let plan = Schedule::plan(&program.body, &program.roles, slots, single_use);
    let mut layout = slots.to_vec();
    layout.extend(plan.buffers.iter().map(Buffer::layout));
    let slots = &layout[..];
    // Check the IR we emit once in production. In debug builds also
    // verify Cranelift's internal transformations after each pass.
    let verify_passes = if cfg!(debug_assertions) {
        "true"
    } else {
        "false"
    };
    let builder = JITBuilder::with_flags(
        &[("opt_level", "speed"), ("enable_verifier", verify_passes)],
        default_libcall_names(),
    )
    .ok()?;
    let mut module = JITModule::new(builder);
    if module.target_config().pointer_type() != I64 {
        return None;
    }
    let mut ctx = module.make_context();
    ctx.func.signature.params.push(AbiParam::new(I64));
    ctx.func.signature.returns.push(AbiParam::new(I64));
    let id = module
        .declare_function("accelerate", Linkage::Local, &ctx.func.signature)
        .ok()?;
    let poll = interrupt::declare(&mut module)?;
    let check = module.declare_func_in_func(poll, &mut ctx.func);
    let mut context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let run = b.block_params(entry)[0];
    let mut scratch_slots = 0u64;
    for (i, buffer) in plan.buffers.iter().enumerate() {
        if buffer.requires_storage() {
            scratch_slots |= 1 << (program.roles.len() + i);
        }
    }
    let mut emitter = Emitter::new(
        &mut b,
        run,
        check,
        &plan.roles,
        slots,
        access,
        scratch_slots,
    );
    emitter.arithmetic = arithmetic;
    emitter.inlined = inlined;
    if single_use {
        emitter.compact_updates = emitter.small_update(&plan.body, slots);
        emitter.estimate_visits(&plan.body, 1, None, &mut Vec::new());
    }
    if program.helper.is_some() {
        let zero = emitter.b.ins().iconst(I64, 0);
        emitter.counts = Some([(); 2].map(|_| variable(emitter.b, zero)));
    }
    let indexed = parallel::Indexed::inspect(&plan.body, arithmetic, slots);
    emitter.split_range = indexed.is_some();
    let output_kind = if access.is_empty() {
        emitter.statement(&plan.body, None)?;
        None
    } else {
        Some(emitter.map(&plan.body, access)?)
    };
    let parallel_map = emitter.parallel_map;
    let has_loops = emitter.has_loops;
    let compact_updates = emitter.compact_updates;
    let unrolled = emitter.unrolled;
    emitter.finish();
    b.seal_all_blocks();
    b.finalize(module.target_config());
    let mut finalize = || {
        define(&mut module, id, &mut ctx)?;
        let poll_ctx = if has_loops {
            Some(interrupt::define(&mut module, poll)?)
        } else {
            None
        };
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let functions = std::iter::once((id, &ctx)).chain(poll_ctx.as_ref().map(|c| (poll, c)));
            unwind::finalize(&mut module, functions)
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            drop(poll_ctx);
            module.finalize_definitions().ok()
        }
    };
    let Some(_unwind) = finalize() else {
        unsafe { module.free_memory() }
        return None;
    };
    let code = module.get_finalized_function(id);
    let entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };
    Some(Kernel {
        buffers: plan.buffers,
        indexed,
        parallel_map,
        module: Some(module),
        #[cfg(all(windows, target_arch = "x86_64"))]
        unwind: _unwind,
        output_kind,
        compact_updates,
        unrolled,
        entry,
    })
}

#[derive(Clone, Copy)]
struct LoopIndex {
    one_based: Value,
    // Vector and dimension that bound this counter, when known.
    bound: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct Local {
    role: u8,
    kind: i32,
    needs_init: bool,
    // An index proven valid for a loop body or an adjacent store.
    index: Option<LoopIndex>,
    // Hoist the fixed buffer address and length out of the loop.
    buffer: Option<(Value, Value)>,
    scalar: Variable,
    read: Variable,
    dirty: Variable,
}

fn variable(b: &mut FunctionBuilder<'_>, initial: Value) -> Variable {
    let var = b.declare_var(b.func.dfg.value_type(initial));
    b.def_var(var, initial);
    var
}

impl Local {
    fn may_be_missing(&self) -> bool {
        self.role & INDEX != 0 || self.buffer.is_some()
    }

    fn new(b: &mut FunctionBuilder<'_>, role: u8, initial: Number, zero: Value) -> Self {
        let value = if initial.1 == INTEGER {
            b.ins().fcvt_to_sint_sat(I64, initial.0)
        } else {
            initial.0
        };
        Self {
            role,
            kind: initial.1,
            needs_init: initial.1 == UNBOUND || role & INDEX != 0,
            index: None,
            buffer: None,
            scalar: variable(b, value),
            read: variable(b, zero),
            dirty: variable(b, zero),
        }
    }
}

// Numeric expressions cross the R and scalar-call boundaries as binary64.
// Keep the R type for promotion, overflow checks, stores and write-back.
#[derive(Clone, Copy)]
struct Number(Value, i32);

impl Number {
    // Replacing an element preserves the buffer's storage type. All
    // supported promotions are exact in the binary64 expression register.
    fn for_cell(self, kind: i32) -> Option<Self> {
        (self.1 <= kind).then_some(Self(self.0, kind))
    }
}

struct Emitter<'a, 'b> {
    scratch_slots: u64,
    parallel_map: bool,
    map_start: Option<Value>,
    split_range: bool,
    arithmetic: Arithmetic,
    b: &'a mut FunctionBuilder<'b>,
    // Dimensions observed during compilation are hints only. Every
    // specialization must validate its assumptions on each invocation.
    initial_slots: &'a [Slot],
    base: Value,
    bail: Block,
    locals: Vec<Local>,
    prechecked: Vec<bounds::Access>,
    checked_path: bool,
    panel: jam::Panel,
    offsets: offsets::Offsets,
    run: Value,
    check: FuncRef,
    has_loops: bool,
    unrolled: UnrolledLoops,
    poll_count: Variable,
    drawing: Variable,
    uses_rng: bool,
    counts: Option<[Variable; 2]>,
    lane_mask: Option<lanes::Validity>,
    packed_reads: Vec<usize>,
    simd_elements: Variable,
    compact_updates: bool,
    // Boxed loop bodies keep their identity when grouped statements move.
    // These addresses are comparison keys only, never dereferenced.
    visits: Vec<(*const Stmt, u64)>,
    single_span: Option<u64>,
    blocked_panels: Variable,
    register_columns: Variable,
    fixed_updates: Variable,
    reduction_tiles: Variable,
    jammed_by_2: Variable,
    jammed_by_4: Variable,
    jammed_by_8: Variable,
    nested: bool,
    inlined: Option<Rc<Program>>,
}

const MEM: MemFlagsData = MemFlagsData::new();
// The invocation keeps each buffer's base address and dimensions fixed for the entire call.
const LAYOUT: MemFlagsData = MemFlagsData::trusted().with_readonly(true);

fn field(i: usize, offset: usize) -> i32 {
    (i * size_of::<Slot>() + offset) as i32
}

impl crate::ir::Dimension {
    fn offset(self) -> usize {
        match self {
            Self::Length => offset_of!(Slot, len),
            Self::Rows => offset_of!(Slot, rows),
            Self::Columns => offset_of!(Slot, cols),
        }
    }
}

impl<'a, 'b> Emitter<'a, 'b> {
    fn new(
        b: &'a mut FunctionBuilder<'b>,
        run: Value,
        check: FuncRef,
        roles: &[u8],
        slots: &'a [Slot],
        access: &[Access],
        scratch_slots: u64,
    ) -> Self {
        let base = b
            .ins()
            .load(I64, LAYOUT, run, offset_of!(Run, slots) as i32);
        let bail = b.create_block();
        b.set_cold_block(bail);
        let zero = b.ins().iconst(I32, 0);
        let poll_count = variable(b, zero);
        let drawing = variable(b, zero);
        let initial = b.ins().iconst(I64, 0);
        let [
            simd_elements,
            blocked_panels,
            register_columns,
            fixed_updates,
            reduction_tiles,
            jammed_by_2,
            jammed_by_4,
            jammed_by_8,
        ] = [(); 8].map(|_| variable(b, initial));
        let mut locals = Vec::new();
        for (i, (&role, slot)) in roles.iter().zip(slots).enumerate() {
            let kind = slot.kind;
            let initial = b
                .ins()
                .load(F64, MEM, base, field(i, offset_of!(Slot, scalar)));
            let mut local = Local::new(b, role, Number(initial, kind), zero);
            let mapped = !access.is_empty()
                && (i == slots.len() - 1 || access.get(i).is_some_and(|a| *a != Access::Scalar));
            if role & VECTOR != 0 || mapped {
                let ptr = if scratch_slots & (1u64.checked_shl(i as u32).unwrap_or(0)) != 0 {
                    initial
                } else {
                    b.ins()
                        .load(I64, LAYOUT, base, field(i, offset_of!(Slot, data)))
                };
                let len = b
                    .ins()
                    .load(I32, LAYOUT, base, field(i, offset_of!(Slot, len)));
                local.buffer = Some((ptr, b.ins().uextend(I64, len)));
            }
            locals.push(local);
        }
        Self {
            b,
            scratch_slots,
            parallel_map: false,
            map_start: None,
            split_range: false,
            arithmetic: Arithmetic::default(),
            initial_slots: slots,
            base,
            bail,
            locals,
            prechecked: Vec::new(),
            checked_path: false,
            panel: jam::Panel::default(),
            offsets: offsets::Offsets::default(),
            run,
            check,
            has_loops: false,
            unrolled: UnrolledLoops::default(),
            poll_count,
            drawing,
            uses_rng: false,
            counts: None,
            lane_mask: None,
            packed_reads: Vec::new(),
            simd_elements,
            compact_updates: false,
            visits: Vec::new(),
            single_span: None,
            blocked_panels,
            register_columns,
            fixed_updates,
            reduction_tiles,
            jammed_by_2,
            jammed_by_4,
            jammed_by_8,
            nested: false,
            inlined: None,
        }
    }

    fn add_count(&mut self, counter: Variable, amount: Value) {
        let previous = self.b.use_var(counter);
        let total = self.b.ins().iadd(previous, amount);
        self.b.def_var(counter, total);
    }

    fn count_one(&mut self, counter: Variable) {
        let previous = self.b.use_var(counter);
        let next = self.b.ins().iadd_imm_s(previous, 1);
        self.b.def_var(counter, next);
    }

    fn increment(&mut self, counter: usize) {
        if let Some(counts) = self.counts {
            self.count_one(counts[counter]);
        }
    }

    fn finish(mut self) {
        let run = self.run;
        for (count, offset) in [
            (self.simd_elements, offset_of!(Run, counts.simd_elements)),
            (self.blocked_panels, offset_of!(Run, counts.blocked_panels)),
            (self.fixed_updates, offset_of!(Run, counts.fixed_updates)),
            (self.jammed_by_2, offset_of!(Run, counts.jammed_by_2)),
            (self.jammed_by_4, offset_of!(Run, counts.jammed_by_4)),
            (self.jammed_by_8, offset_of!(Run, counts.jammed_by_8)),
            (
                self.reduction_tiles,
                offset_of!(Run, counts.reduction_tiles),
            ),
            (
                self.register_columns,
                offset_of!(Run, counts.register_columns),
            ),
        ] {
            let value = self.b.use_var(count);
            self.b.ins().store(MEM, value, run, offset as i32);
        }
        if let Some(counts) = self.counts {
            let offsets = [
                offset_of!(Run, counts.iterations),
                offset_of!(Run, counts.calls),
            ];
            for (count, offset) in counts.into_iter().zip(offsets) {
                let value = self.b.use_var(count);
                self.b.ins().store(MEM, value, run, offset as i32);
            }
        }
        for i in 0..self.locals.len() {
            let slot = self.locals[i];
            let read = self.b.use_var(slot.read);
            self.b
                .ins()
                .store(MEM, read, self.base, field(i, offset_of!(Slot, read)));
            if slot.role & WRITE == 0 {
                continue;
            }
            let dirty = self.b.use_var(slot.dirty);
            self.b
                .ins()
                .store(MEM, dirty, self.base, field(i, offset_of!(Slot, dirty)));
            if slot.role & VECTOR == 0 {
                let value = self.scalar_value(slot);
                let kind = self.b.ins().iconst(I32, slot.kind as i64);
                self.b
                    .ins()
                    .store(MEM, value, self.base, field(i, offset_of!(Slot, scalar)));
                self.b
                    .ins()
                    .store(MEM, kind, self.base, field(i, offset_of!(Slot, kind)));
            }
        }
        // Publish R's seed only after every guard has passed. On a retry
        // the original R loop loads the same seed it started with.
        if self.uses_rng {
            self.rng_state(false);
        }
        let ok = self.b.ins().iconst(I32, 1);
        self.b
            .ins()
            .store(MEM, ok, run, offset_of!(Run, completed) as i32);
        self.b.ins().jump(self.bail, &[]);
        self.b.switch_to_block(self.bail);
        // Only a successful invocation sets completed. A failed guard
        // returns NULL, while an interrupt returns the original condition.
        let result = self
            .b
            .ins()
            .load(I64, MEM, run, offset_of!(Run, condition) as i32);
        self.b.ins().return_(&[result]);
    }

    fn guard(&mut self, ok: Value) {
        let pass = self.b.create_block();
        self.offsets.guard(self.b.current_block(), pass);
        self.b.ins().brif(ok, pass, &[], self.bail, &[]);
        self.b.switch_to_block(pass);
    }

    fn read(&mut self, id: usize) {
        let local = self.locals[id];
        if local.needs_init {
            let dirty = self.b.use_var(local.dirty);
            // NULL after an empty for loop is observable at exit, but it
            // cannot supply a numeric operand to the current kernel.
            let numeric = self.b.ins().icmp_imm_s(I::Equal, dirty, 1);
            self.guard(numeric);
            return;
        }
        let one = self.b.ins().iconst(I32, 1);
        // Element stores always access the original vector binding. Only
        // scalar reassignment can replace a promise before its first read.
        let read = if local.role & (VECTOR | WRITE) == WRITE {
            let dirty = self.b.use_var(local.dirty);
            let prev = self.b.use_var(local.read);
            self.b.ins().select(dirty, prev, one)
        } else {
            one
        };
        self.b.def_var(local.read, read);
    }

    fn write(&mut self, id: usize) {
        self.offsets.invalidate(id);
        let one = self.b.ins().iconst(I32, 1);
        self.b.def_var(self.locals[id].dirty, one);
    }

    fn truth(&mut self, x: Value) -> Value {
        let zero = self.b.ins().f64const(0.0);
        let zero = if self.b.func.dfg.value_type(x).is_vector() {
            self.check_lanes(x);
            self.splat_pair(zero)
        } else {
            zero
        };
        self.b.ins().fcmp(F::NotEqual, x, zero)
    }

    fn select_pair(&mut self, test: Value, yes: Value, no: Value) -> Value {
        let mask = self
            .b
            .ins()
            .bitcast(cranelift_codegen::ir::types::F64X2, MEM, test);
        self.b.ins().bitselect(mask, yes, no)
    }

    fn logical(&mut self, test: Value) -> Number {
        if self.b.func.dfg.value_type(test).is_vector() {
            let one = self.b.ins().f64const(1.);
            let zero = self.b.ins().f64const(0.);
            let yes = self.splat_pair(one);
            let no = self.splat_pair(zero);
            return Number(self.select_pair(test, yes, no), LOGICAL);
        }
        let x = self.b.ins().uextend(I32, test);
        Number(self.b.ins().fcvt_from_sint(F64, x), LOGICAL)
    }

    fn checked(&mut self, x: Value, kind: i32) -> Number {
        if kind == INTEGER {
            let limit = self.b.ins().f64const(i32::MAX as f64);
            if self.b.func.dfg.value_type(x).is_vector() {
                let limit = self.splat_pair(limit);
                let active = self.active_values(x);
                let magnitude = self.b.ins().fabs(active);
                let valid = self.b.ins().fcmp(F::LessThanOrEqual, magnitude, limit);
                let ok = self.b.ins().vall_true(valid);
                self.guard(ok);
                let zero = self.b.ins().f64const(0.);
                let zero = self.splat_pair(zero);
                return Number(self.b.ins().fadd(x, zero), kind);
            }
            let magnitude = self.b.ins().fabs(x);
            let ok = self.b.ins().fcmp(F::LessThanOrEqual, magnitude, limit);
            self.guard(ok);
            // Integer operations cannot produce a negative zero.
            let zero = self.b.ins().f64const(0.0);
            return Number(self.b.ins().fadd(x, zero), kind);
        }
        // Packed arithmetic propagates NaN to the next assignment, where
        // both lanes are checked together before the result is published.
        if self.lane_mask.is_none() {
            let ordered = self.b.ins().fcmp(F::Ordered, x, x);
            self.guard(ordered);
        }
        Number(x, kind)
    }

    fn dim(&mut self, id: usize, offset: usize) -> Value {
        if offset == offset_of!(Slot, len) {
            return self.locals[id].buffer.unwrap().1;
        }
        let v = self.b.ins().load(I32, LAYOUT, self.base, field(id, offset));
        self.b.ins().uextend(I64, v)
    }

    // nrow/ncol can be zero on a matrix. They are NULL on a vector,
    // including one passed to a kernel previously used with a matrix.
    fn size(&mut self, id: usize, offset: usize) -> Value {
        if offset != offset_of!(Slot, len) {
            let matrix = self.dim(id, offset_of!(Slot, matrix));
            self.guard(matrix);
        }
        self.dim(id, offset)
    }

    fn exact_integer(&mut self, n: Number) -> Option<Value> {
        if n.1 == LOGICAL {
            return None;
        }
        let v = self.b.ins().fcvt_to_sint_sat(I64, n.0);
        let back = self.b.ins().fcvt_from_sint(F64, v);
        let exact = self.b.ins().fcmp(F::Equal, n.0, back);
        self.guard(exact);
        Some(v)
    }

    fn scratch_slot(&self, id: usize) -> bool {
        id < 64 && self.scratch_slots & (1 << id) != 0
    }

    fn subscript(&mut self, expr: &Expr, id: usize, offset: usize) -> Option<Value> {
        if let Some(proven) = self.proven_offset(expr, id, offset) {
            return Some(proven);
        }
        let key = self.offset_key(expr, id, offset);
        if let Some(key) = key
            && let Some(index) = self.offsets.get(self.b.current_block(), key)
        {
            return Some(index);
        }
        let (base, shift) = bounds::split_shift(expr);
        let index =
            if matches!(base, Expr::Element(..) | Expr::Scalar(_)) && self.integer_expr(base) {
                // A single valid R integer shift cannot move NA_INTEGER above
                // zero. Widening first lets one unsigned test reject missing,
                // overflowing, zero, negative and out-of-bounds positions.
                let raw = self.raw_integer(base)?;
                self.b.ins().iadd_imm_s(raw, shift - 1)
            } else {
                let value = if self.integer_expr(expr) {
                    self.integer_value(expr)?
                } else {
                    // Logical coordinates include the original sequence
                    // endpoints. Their rounding must match the traversal.
                    let n = if self.scratch_slot(id) {
                        self.sequence_value(expr)?
                    } else {
                        self.expr(expr)?
                    };
                    self.exact_integer(n)?
                };
                self.b.ins().iadd_imm_s(value, -1)
            };
        let limit = self.dim(id, offset);
        let ok = self.b.ins().icmp(I::UnsignedLessThan, index, limit);
        self.guard(ok);
        if let Some(key) = key {
            self.offsets.insert(self.b.current_block(), key, index);
        }
        Some(index)
    }

    fn address(&mut self, id: usize, indices: &[Expr]) -> Option<Value> {
        let index = self.element_index(id, indices)?;
        Some(self.element_address(id, index))
    }

    fn element_index(&mut self, id: usize, indices: &[Expr]) -> Option<Value> {
        self.read(id);
        let index = match indices {
            [i] => self.subscript(i, id, offset_of!(Slot, len))?,
            [i, j] => {
                let row = self.subscript(i, id, offset_of!(Slot, rows))?;
                let col = self.subscript(j, id, offset_of!(Slot, cols))?;
                let rows = self.dim(id, offset_of!(Slot, rows));
                let start = self.b.ins().imul(col, rows);
                self.b.ins().iadd(start, row)
            }
            _ => return None,
        };
        Some(index)
    }

    fn element_address(&mut self, id: usize, index: Value) -> Value {
        let width = if self.locals[id].kind == DOUBLE { 8 } else { 4 };
        let offset = self.b.ins().imul_imm_s(index, width);
        let data = self.locals[id].buffer.unwrap().0;
        self.b.ins().iadd(data, offset)
    }

    fn load_element(&mut self, id: usize, addr: Value) -> Number {
        let kind = self.locals[id].kind;
        if kind == DOUBLE {
            Number(self.b.ins().load(F64, MEM, addr, 0), DOUBLE)
        } else {
            let x = self.b.ins().load(I32, MEM, addr, 0);
            Number(self.b.ins().fcvt_from_sint(F64, x), kind)
        }
    }

    fn missing(&mut self, Number(x, kind): Number) -> Value {
        if kind == DOUBLE {
            self.b.ins().fcmp(F::Unordered, x, x)
        } else {
            let na = self.b.ins().f64const(i32::MIN as f64);
            self.b.ins().fcmp(F::Equal, x, na)
        }
    }

    fn predicate(&mut self, op: &Op, arg: &Expr) -> Option<Number> {
        let Number(x, kind) = self.expr_value(arg, true)?;
        let test = match op {
            Op::IsNa => self.missing(Number(x, kind)),
            Op::IsNan if kind == DOUBLE => {
                let mut sig =
                    cranelift_codegen::ir::Signature::new(self.b.func.signature.call_conv);
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(I32));
                let sig = self.b.import_signature(sig);
                let addr = self
                    .b
                    .ins()
                    .iconst(I64, extendr_ffi::R_IsNaN as *const () as i64);
                let call = self.b.ins().call_indirect(sig, addr, &[x]);
                let flag = self.b.inst_results(call)[0];
                self.b.ins().icmp_imm_s(I::NotEqual, flag, 0)
            }
            Op::IsNan | Op::Infinite if kind != DOUBLE => {
                return Some(Number(self.b.ins().f64const(0.), LOGICAL));
            }
            Op::Finite if kind != DOUBLE => {
                let missing = self.missing(Number(x, kind));
                self.b.ins().icmp_imm_s(I::Equal, missing, 0)
            }
            Op::Finite | Op::Infinite => {
                let inf = self.b.ins().f64const(f64::INFINITY);
                let magnitude = self.b.ins().fabs(x);
                let cc = if *op == Op::Finite {
                    F::LessThan
                } else {
                    F::Equal
                };
                self.b.ins().fcmp(cc, magnitude, inf)
            }
            _ => return None,
        };
        Some(self.logical(test))
    }

    // One double stream transformed by finite literal offsets and
    // nonzero scales has no ambiguous NA/NaN precedence or warning.
    // Keep the ordinary checks for indices, predicates and reductions.
    fn propagates(&self, x: &Expr) -> bool {
        match x {
            Expr::Element(id, _) | Expr::Scalar(id) =>
                self.locals[*id].kind == DOUBLE && self.locals[*id].buffer.is_some(),
            Expr::Binary(op, a, b) if matches!(*op, Op::Add | Op::Sub | Op::Mul) => {
                [(a, b), (b, a)].iter().any(|(value, constant)| {
                    matches!(constant.as_ref(), Expr::Literal(n, _) if n.is_finite() && (*op != Op::Mul || *n != 0.))
                        && self.propagates(value)
                })
            }
            _ => false,
        }
    }

    fn map_value(&mut self, x: &Expr) -> Option<Number> {
        if let Expr::Binary(op, a, b) = x {
            let inline = [crate::ir::multiply(a), crate::ir::multiply(b)];
            let a = self.map_value(a)?.0;
            let b = self.map_value(b)?.0;
            let value = match *op {
                Op::Add => self.sum(a, b, false, inline),
                Op::Sub => self.sum(a, b, true, inline),
                Op::Mul => self.b.ins().fmul(a, b),
                _ => return None,
            };
            Some(Number(value, DOUBLE))
        } else {
            self.expr_value(x, true)
        }
    }

    fn expr(&mut self, expr: &Expr) -> Option<Number> {
        self.expr_value(expr, false)
    }

    fn expr_value(&mut self, expr: &Expr, allow_missing: bool) -> Option<Number> {
        Some(match expr {
            Expr::Literal(x, kind) => {
                let value = self.b.ins().f64const(*x);
                Number(self.broadcast(value), *kind)
            }
            Expr::Scalar(id) => {
                let local = self.locals[*id];
                if let Some(index) = local.index {
                    return Some(Number(
                        self.b.ins().fcvt_from_sint(F64, index.one_based),
                        INTEGER,
                    ));
                }
                if local.kind == UNBOUND {
                    return None;
                }
                self.read(*id);
                let number = Number(self.scalar_value(local), local.kind);
                if !allow_missing && local.may_be_missing() && self.lane_mask.is_none() {
                    self.require_value(number);
                }
                number
            }
            Expr::Size(op, id) => {
                self.read(*id);
                if self.locals[*id].buffer.is_none() {
                    // Scalar calls, including helpers inlined in explicit loops.
                    return (*op == crate::ir::Dimension::Length).then(|| {
                        let one = self.b.ins().f64const(1.);
                        Number(self.broadcast(one), INTEGER)
                    });
                }
                let offset = op.offset();
                let n = self.size(*id, offset);
                let value = self.b.ins().fcvt_from_sint(F64, n);
                Number(self.broadcast(value), INTEGER)
            }
            // The SIMD plan has already loaded each validated pair.
            Expr::Element(..) if self.lane_mask.is_some() => {
                let register = self.packed_reads.pop()?;
                Number(
                    self.scalar_value(self.locals[register]),
                    self.locals[register].kind,
                )
            }
            Expr::Element(id, indices) => {
                let addr = self.address(*id, indices)?;
                let number = self.load_element(*id, addr);
                if !allow_missing {
                    self.require_value(number);
                }
                number
            }
            Expr::Call(target, args) if crate::ir::square(target, args).is_some() => {
                // Base R_pow(x, 2) multiplies the base by itself.
                let base = self.expr(crate::ir::square(target, args)?)?;
                self.binary(&Op::Mul, Number(base.0, DOUBLE), base)?
            }
            Expr::Call(target, args) if self.lane_mask.is_none() => self.call(target, args)?,
            Expr::Call(..) => return None,
            Expr::Stat(call) => self.stat(call)?,
            Expr::Helper(id, args) => self.helper(*id, args, allow_missing)?,
            Expr::Unary(op, arg) if op.predicate() => self.predicate(op, arg)?,
            Expr::Unary(op, arg) => {
                let Number(x, kind) = self.expr(arg)?;
                let k = op.result(kind, kind);
                match *op {
                    Op::Add => Number(x, k),
                    Op::Abs => {
                        let v = self.b.ins().fabs(x);
                        self.checked(v, k)
                    }
                    Op::Sub => {
                        let v = self.b.ins().fneg(x);
                        self.checked(v, k)
                    }
                    Op::Not => {
                        let zero = self.b.ins().f64const(0.0);
                        let zero = self.broadcast(zero);
                        self.check_lanes(x);
                        let test = self.b.ins().fcmp(F::Equal, x, zero);
                        self.logical(test)
                    }
                    _ => return None,
                }
            }
            Expr::Binary(op, a, b) if op.arithmetic() => {
                let lhs = self.arithmetic_operand(a)?;
                let rhs = self.arithmetic_operand(b)?;
                self.infix(
                    op,
                    lhs,
                    rhs,
                    [crate::ir::multiply(a), crate::ir::multiply(b)],
                )?
            }
            Expr::Binary(op, a, b) => {
                let lhs = self.expr(a)?;
                if op.lazy() {
                    return self.short_circuit(op, lhs, b);
                }
                let rhs = self.expr(b)?;
                self.binary(op, lhs, rhs)?
            }
        })
    }

    // IEEE arithmetic propagates a missing double to the checked result.
    // The integer NA sentinel must still be caught before any arithmetic.
    fn arithmetic_operand(&mut self, arg: &Expr) -> Option<Number> {
        let double = matches!(arg, Expr::Element(id, _) | Expr::Scalar(id)
            if self.locals[*id].kind == DOUBLE);
        self.expr_value(arg, double)
    }

    fn require_value(&mut self, number: Number) {
        let missing = self.missing(number);
        let valid = self.b.ins().icmp_imm_s(I::Equal, missing, 0);
        self.guard(valid);
    }

    fn short_circuit(&mut self, op: &Op, lhs: Number, rhs: &Expr) -> Option<Number> {
        let more = self.b.create_block();
        let done = self.b.create_block();
        let answer = self.b.declare_var(F64);
        let test = self.truth(lhs.0);
        let value = self.logical(test);
        self.b.def_var(answer, value.0);
        let (yes, no) = if *op == Op::AndThen {
            (more, done)
        } else {
            (done, more)
        };
        self.b.ins().brif(test, yes, &[], no, &[]);
        self.b.switch_to_block(more);
        let x = self.expr(rhs)?;
        let test = self.truth(x.0);
        let value = self.logical(test);
        self.b.def_var(answer, value.0);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Some(Number(self.b.use_var(answer), LOGICAL))
    }

    fn binary(&mut self, op: &Op, a: Number, b: Number) -> Option<Number> {
        self.infix(op, a, b, [false; 2])
    }

    fn infix(&mut self, op: &Op, a: Number, b: Number, inline: [bool; 2]) -> Option<Number> {
        let (x, y) = (a.0, b.0);
        let kind = op.result(a.1, b.1);
        let value = match op {
            Op::Add if kind == DOUBLE => self.sum(x, y, false, inline),
            Op::Sub if kind == DOUBLE => self.sum(x, y, true, inline),
            Op::Add => self.b.ins().fadd(x, y),
            Op::Sub => self.b.ins().fsub(x, y),
            Op::Mul => self.b.ins().fmul(x, y),
            Op::Div => self.b.ins().fdiv(x, y),
            Op::Min | Op::Max => {
                let cc = if *op == Op::Min {
                    F::LessThan
                } else {
                    F::GreaterThan
                };
                let use_second = self.b.ins().fcmp(cc, y, x);
                if self.b.func.dfg.value_type(x).is_vector() {
                    self.check_lanes(x);
                    self.check_lanes(y);
                    self.select_pair(use_second, y, x)
                } else {
                    self.b.ins().select(use_second, y, x)
                }
            }
            Op::And | Op::Or | Op::Xor => {
                let x = self.truth(x);
                let y = self.truth(y);
                let test = match op {
                    Op::And => self.b.ins().band(x, y),
                    Op::Or => self.b.ins().bor(x, y),
                    _ => self.b.ins().bxor(x, y),
                };
                return Some(self.logical(test));
            }
            _ => {
                let cc = match op {
                    Op::Lt => F::LessThan,
                    Op::Le => F::LessThanOrEqual,
                    Op::Gt => F::GreaterThan,
                    Op::Ge => F::GreaterThanOrEqual,
                    Op::Eq => F::Equal,
                    Op::Ne => F::NotEqual,
                    _ => return None,
                };
                // A comparison discards the NaN that would otherwise
                // propagate to the accumulator's final check.
                if self.b.func.dfg.value_type(x).is_vector() {
                    self.check_lanes(x);
                    self.check_lanes(y);
                }
                let test = self.b.ins().fcmp(cc, x, y);
                return Some(self.logical(test));
            }
        };
        Some(self.checked(value, kind))
    }

    fn assign(&mut self, id: usize, indices: &[Expr], rhs: Number) -> Option<()> {
        let kind = self.locals[id].kind;
        if indices.is_empty() {
            if kind != UNBOUND && kind != rhs.1 {
                return None;
            }
            if rhs.1 == INTEGER {
                let v = self.b.ins().fcvt_to_sint_sat(I64, rhs.0);
                return self.assign_integer(id, v);
            }
            self.check_lanes(rhs.0);
            self.locals[id].kind = rhs.1;
            self.b.def_var(self.locals[id].scalar, rhs.0);
        } else {
            let rhs = rhs.for_cell(kind)?;
            let addr = self.address(id, indices)?;
            self.store(addr, rhs.1, rhs.0);
        }
        self.write(id);
        Some(())
    }

    fn store(&mut self, addr: Value, kind: i32, value: Value) {
        let value = if kind == DOUBLE {
            value
        } else {
            self.b.ins().fcvt_to_sint_sat(I32, value)
        };
        self.b.ins().store(MEM, value, addr, 0);
    }

    // A double update such as y[i] <- y[i] + v needs one checked
    // address. Restrict reuse to identical scalar subscripts so the
    // compiler never merges separate index computations.
    fn update(&mut self, id: usize, at: &[Expr], expr: &Expr) -> Option<bool> {
        if self.locals[id].kind == DOUBLE
            && let Expr::Binary(op, left, right) = expr
            && op.arithmetic()
            && let Expr::Element(source, indices) = left.as_ref()
            && *source == id
            && at.len() == indices.len()
            && at.iter().zip(indices).all(|pair| {
                matches!(pair,
                (Expr::Scalar(i), Expr::Scalar(j)) if i == j)
            })
        {
            let addr = self.address(id, at)?;
            let lhs = self.load_element(id, addr);
            let rhs = self.arithmetic_operand(right)?;
            let result = self.infix(op, lhs, rhs, [false, crate::ir::multiply(right)])?;
            self.store(addr, DOUBLE, result.0);
            self.write(id);
            return Some(true);
        }
        Some(false)
    }

    fn block(&mut self, stmts: &[Stmt], targets: Option<(Block, Block)>) -> Option<bool> {
        let mut rest = stmts;
        while let [stmt, tail @ ..] = rest {
            if let [next, more @ ..] = tail
                && self.indexed_store(stmt, next)?
            {
                rest = more;
            } else {
                if !self.statement(stmt, targets)? {
                    return Some(false);
                }
                rest = tail;
            }
        }
        Some(true)
    }

    fn visits_for(&self, stmt: &Stmt) -> Option<u64> {
        let (Stmt::For(.., body) | Stmt::While(_, body)) = stmt else {
            return None;
        };
        self.visits
            .iter()
            .find_map(|&(site, n)| std::ptr::eq(site, &**body).then_some(n))
    }

    fn branch(
        &mut self,
        expr: &Expr,
        body: &Stmt,
        targets: Option<(Block, Block)>,
    ) -> Option<bool> {
        let Expr::Size(_, id) = *expr else {
            return self.statement(body, targets);
        };
        if !self.scratch_slot(id) {
            return self.statement(body, targets);
        }
        let mut sig = cranelift_codegen::ir::Signature::new(self.b.func.signature.call_conv);
        sig.params.extend([AbiParam::new(I64); 2]);
        sig.returns.push(AbiParam::new(I64));
        let sig = self.b.import_signature(sig);
        let addr = self.b.ins().iconst(I64, scratch as *const () as i64);
        let index = self.b.ins().iconst(I64, id as i64);
        let call = self.b.ins().call_indirect(sig, addr, &[self.run, index]);
        let ptr = self.b.inst_results(call)[0];
        self.guard(ptr);
        let saved = self.locals[id].buffer?;
        self.locals[id].buffer = Some((ptr, saved.1));
        let result = self.statement(body, targets);
        self.locals[id].buffer = Some(saved);
        result
    }

    // Return whether execution can fall through to the next statement.
    fn statement(&mut self, stmt: &Stmt, targets: Option<(Block, Block)>) -> Option<bool> {
        let parent = self.single_span;
        if !self.visits.is_empty() && matches!(stmt, Stmt::For(..) | Stmt::While(..)) {
            // A generated copy inherits the cost assigned by its caller.
            self.single_span = self.visits_for(stmt).or(parent);
        }
        match stmt {
            Stmt::Output(expr) => {
                let result = if self.propagates(expr) {
                    self.map_value(expr)?
                } else {
                    self.expr(expr)?
                };
                self.assign(self.locals.len() - 1, &[], result)?;
            }
            Stmt::Block(stmts) => return self.block(stmts, targets),
            Stmt::Set(id, indices, expr) if indices.is_empty() && self.integer_expr(expr) => {
                let value = self.integer_value(expr)?;
                self.assign_integer(*id, value)?;
            }
            Stmt::Set(id, indices, expr)
                if !indices.is_empty()
                    && self.locals[*id].kind == DOUBLE
                    && self.propagates(expr) =>
            {
                let value = self.map_value(expr)?;
                self.assign(*id, indices, value)?;
            }
            Stmt::Set(id, indices, expr) => {
                if !indices.is_empty() && self.update(*id, indices, expr)? {
                    return Some(true);
                }
                let direct = !indices.is_empty() && matches!(expr, Expr::Helper(..));
                let rhs = self.expr_value(expr, direct)?;
                self.assign(*id, indices, rhs)?;
            }
            Stmt::If(expr, yes, no) => {
                let test = self.condition(expr)?;
                let left = self.b.create_block();
                let right = self.b.create_block();
                let join = self.b.create_block();
                self.b.ins().brif(test, left, &[], right, &[]);
                self.b.switch_to_block(left);
                self.assume_bounds(expr, true);
                let l = self.branch(expr, yes, targets)?;
                if l {
                    self.b.ins().jump(join, &[]);
                }
                self.b.switch_to_block(right);
                self.assume_bounds(expr, false);
                let r = match no {
                    Some(s) => self.statement(s, targets)?,
                    None => true,
                };
                if r {
                    self.b.ins().jump(join, &[]);
                }
                if !l && !r {
                    return Some(false);
                }
                self.b.switch_to_block(join);
                if !l && no.is_none() {
                    self.assume_bounds(expr, false);
                }
            }
            Stmt::Break | Stmt::Next => {
                let (top, end) = targets?;
                let to = if matches!(stmt, Stmt::Break) {
                    end
                } else {
                    top
                };
                self.b.ins().jump(to, &[]);
                return Some(false);
            }
            Stmt::For(id, sequence, body) => self.for_loop(*id, sequence, body)?,
            Stmt::While(test, body) if self.counted_loop(test.as_ref(), body)? => {}
            Stmt::While(condition, body) => self.general_while(condition.as_ref(), body)?,
        }
        self.single_span = parent;
        Some(true)
    }

    fn general_while(&mut self, condition: Option<&Expr>, body: &Stmt) -> Option<()> {
        let (top, end) = self.start_loop();
        if let Some(expr) = condition {
            let test = self.condition(expr)?;
            self.loop_test(test, end);
            self.assume_bounds(expr, true);
        }
        self.loop_body(body, top, end)?;
        self.b.switch_to_block(end);
        Some(())
    }

    fn start_loop(&mut self) -> (Block, Block) {
        (self.loop_header(), self.b.create_block())
    }

    fn loop_test(&mut self, test: Value, end: Block) {
        let body = self.b.create_block();
        self.b.ins().brif(test, body, &[], end, &[]);
        self.b.switch_to_block(body);
    }

    fn loop_body(&mut self, body: &Stmt, top: Block, end: Block) -> Option<()> {
        let nested = std::mem::replace(&mut self.nested, true);
        if !nested {
            self.increment(0);
        }
        if self.statement(body, Some((top, end)))? {
            self.b.ins().jump(top, &[]);
        }
        self.nested = nested;
        Some(())
    }
}
