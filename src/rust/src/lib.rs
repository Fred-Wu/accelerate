mod closure;
mod functions;
mod ir;
mod jit;
mod native_registry;
mod outputs;
mod runtime;
use ir::shape;
mod syntax;

use extendr_api::prelude::*;
use std::cell::{OnceCell, RefCell};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::time::Instant;

// A loop with no elements sets its counter to NULL. Keep this distinct
// from both an untouched binding (0) and a numeric assignment (1).
const NULL_INDEX: i32 = 2;

const UNBOUND: i32 = 0;
const LOGICAL: i32 = 1;
const INTEGER: i32 = 2;
const DOUBLE: i32 = 3;

const VECTOR: u8 = 1;
const WRITE: u8 = 2;
const INDEX: u8 = 4;
const SEQUENCE_INPUT: u8 = 8;
const READ_ELEMENTS: u8 = 16;
const FILLS: u8 = 32;
const CALLABLE: u8 = 128;

// The generated code accesses these fields by offset. Each invocation keeps
// its own R objects alive for as long as their data addresses are in use.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Slot {
    data: *mut c_void,
    object: *mut c_void,
    scalar: f64,
    len: i32,
    matrix: i32,
    rows: i32,
    cols: i32,
    kind: i32,
    dirty: i32,
    read: i32,
    start: i32,
    delayed: bool,
    reused_zero: bool,
}

struct Entry {
    arithmetic: jit::Arithmetic,
    types: Vec<i32>,
    access: Vec<shape::Access>,
    helper: Option<Rc<syntax::Program>>,
    kernel: Option<jit::Kernel>,
}

#[derive(Default)]
struct Cache {
    workers: u64,
    packed_panels: u64,
    shared_panels: u64,
    entries: Vec<Entry>,
    single_use: bool,
    runs: u64,
    retries: u64,
    iterations: u64,
    simd_elements: u64,
    update_panels: u64,
    register_columns: u64,
    fixed_updates: u64,
    reduction_tiles: u64,
    jammed_by_2: u64,
    jammed_by_4: u64,
    jammed_by_8: u64,
    calls: u64,
    inlined: u64,
    compile_seconds: f64,
}

struct Plan {
    outputs: OnceCell<Rc<outputs::Checks>>,
    program: Rc<syntax::Program>,
    cache: RefCell<Cache>,
}

impl Cache {
    fn run(
        &mut self,
        program: &syntax::Program,
        call: &mut runtime::Invocation,
        arithmetic: jit::Arithmetic,
    ) -> Result<bool, Robj> {
        // Keep one full grid of three storage types by three numeric modes.
        const CAPACITY: usize = 9;
        let access = call
            .layout
            .as_mut()
            .map_or(&mut [][..], |layout| layout.inputs.as_mut_slice());
        let slots = &call.slots;
        let helper = &call.inlined;
        // Dimensions and lengths are checked on every invocation.
        let find = |modes: &[shape::Access]| {
            self.entries.iter().position(|entry| {
                entry.arithmetic == arithmetic
                    && entry.access == modes
                    && entry.types.iter().copied().eq(slots.iter().map(|s| s.kind))
                    && match (&entry.helper, helper) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
                        _ => false,
                    }
            })
        };
        let mut cached = find(access);
        if cached.is_none() && self.entries.len() == CAPACITY && !access.is_empty() {
            // Shared loads are optional. Under cache pressure prefer a
            // general kernel that accepts both shared and distinct inputs.
            for i in 0..access.len() {
                if let shape::Access::Shared(owner) = access[i] {
                    access[i] = access[usize::from(owner)];
                }
            }
            cached = find(access);
            if cached.is_none()
                && let Some(i) = self.entries.iter().position(|entry| {
                    entry
                        .access
                        .iter()
                        .any(|mode| matches!(mode, shape::Access::Shared(_)))
                })
            {
                self.entries.remove(i);
            }
        }
        let index = match cached {
            Some(i) if self.entries.len() == CAPACITY => {
                // Keep recently used signatures at the end, without
                // moving the common single-signature entry.
                self.entries[i..].rotate_left(1);
                CAPACITY - 1
            }
            Some(i) => i,
            None => {
                if self.entries.len() == CAPACITY {
                    self.entries.remove(0);
                }
                let start = Instant::now();
                let kernel = jit::compile(
                    program,
                    slots,
                    helper.clone(),
                    access,
                    self.single_use,
                    arithmetic,
                );
                self.compile_seconds += start.elapsed().as_secs_f64();
                self.entries.push(Entry {
                    arithmetic,
                    types: slots.iter().map(|s| s.kind).collect(),
                    access: access.to_vec(),
                    helper: helper.clone(),
                    kernel,
                });
                self.entries.len() - 1
            }
        };
        let Some(kernel) = &self.entries[index].kernel else {
            return Ok(false);
        };
        if let Some(kind) = kernel.output_kind
            && call.allocate_output(kind).is_none()
        {
            return Ok(false);
        }
        let helper = &call.inlined;
        if let Some(counts) = kernel.run(
            &mut call.slots,
            program,
            arithmetic,
            helper.as_ref().and_then(|p| p.rmath.as_ref()),
        )? {
            self.runs += 1;
            self.workers += counts.workers;
            self.packed_panels += counts.packed_panels;
            self.shared_panels += counts.shared_panels;
            self.iterations += counts.iterations;
            self.simd_elements += counts.simd_elements;
            self.update_panels +=
                counts.blocked_panels + counts.register_columns + counts.packed_panels;
            self.register_columns += counts.register_columns;
            self.fixed_updates += counts.fixed_updates;
            self.reduction_tiles += counts.reduction_tiles + counts.packed_tiles;
            self.jammed_by_2 += counts.jammed_by_2;
            self.jammed_by_4 += counts.jammed_by_4;
            self.jammed_by_8 += counts.jammed_by_8;
            if helper.is_some() {
                self.inlined += counts.calls;
            } else {
                self.calls += counts.calls;
            }
            Ok(true)
        } else {
            self.retries += 1;
            Ok(false)
        }
    }
}

#[extendr]
fn rcpp_providers() -> List {
    native_registry::rcpp()
}

// Keep the closure alive for as long as R formats its address. The pointer
// borrows the closure and has no finalizer or callable native entry point.
#[extendr]
fn closure_pointer(f: Function) -> Robj {
    unsafe {
        let addr = f.get();
        Robj::from_sexp(extendr_ffi::R_MakeExternalPtr(
            addr.cast(),
            extendr_ffi::R_NilValue,
            addr,
        ))
    }
}

#[extendr]
fn user_target(ptr: Robj, arity: i32) -> Robj {
    native_registry::scalar(&ptr, arity)
        .map(ExternalPtr::new)
        .into()
}

// Select a typed target only for a literal or directly bound function.
// Keep promises containing expressions lazy, including on zero-trip loops.
#[extendr]
fn native_matches(frame: Environment, parameters: List, functions: List) -> Robj {
    let mut matches = Vec::with_capacity(parameters.len());
    for parameter in parameters.values() {
        let Some(name) = parameter.as_symbol() else {
            return ().into();
        };
        let Some(f) = runtime::function_argument(&name, &frame) else {
            return ().into();
        };
        let Some(i) = functions
            .values()
            .position(|candidate| unsafe { candidate.get() == f.get() })
        else {
            return ().into();
        };
        matches.push((i + 1) as i32);
    }
    matches.into()
}

#[extendr]
fn plan(
    expr: Robj,
    #[extendr(default = ".session$registry")] registry: Environment,
    #[extendr(default = "FALSE")] single_use: bool,
) -> Robj {
    let parsed = syntax::parse(&expr, &registry, false);
    let typed = parsed.as_ref().is_some_and(|p| p.typed_reuse);
    let mut ptr = make_plan(parsed, single_use);
    if typed && ptr.set_attrib("typed_reuse", true).is_err() {
        return ().into();
    }
    ptr
}

#[extendr]
fn callback_plan(expr: Robj, registry: Environment, direct: bool) -> Robj {
    let mut parsed = syntax::parse(&expr, &registry, true);
    if let Some(site) = parsed.as_mut().and_then(|p| p.helper.as_mut()) {
        site.allow_r = direct;
    }
    make_plan(parsed, false)
}

#[extendr]
fn scalar_plan(expr: Robj, params: List, registry: Environment, dispatch: Robj) -> Robj {
    let parsed = syntax::parse_scalar(&expr, &params, &registry, dispatch);
    let assignments = parsed
        .as_ref()
        .and_then(|p| p.scalar.as_ref())
        .is_some_and(|s| s.has_assignments);
    let mut ptr = make_plan(parsed, false);
    if assignments && ptr.set_attrib("has_assignments", true).is_err() {
        return ().into();
    }
    ptr
}

fn make_plan(parsed: Option<syntax::Program>, single_use: bool) -> Robj {
    match parsed {
        Some(program) => ExternalPtr::new(Plan {
            outputs: OnceCell::new(),
            program: Rc::new(program),
            cache: RefCell::new(Cache {
                single_use,
                ..Cache::default()
            }),
        })
        .into(),
        None => ().into(),
    }
}

// A serialized plan has a null address. Its original R loop remains usable.
fn get_plan(ptr: &Robj) -> Option<&Plan> {
    if !ptr.is_external_pointer()
        || unsafe { ptr.external_ptr_tag() }.as_str() != Some(std::any::type_name::<Plan>())
    {
        return None;
    }
    let plan: &ExternalPtr<Plan> = ptr.try_into().ok()?;
    plan.try_addr().ok()
}

#[extendr]
fn link_outputs(steps: List) {
    outputs::link(steps);
}

#[extendr]
fn needs_r(ptr: Robj, frame: Environment, first: bool) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return true.into();
    };
    let program = &plan.program;
    if program.scalar.is_some() || !runtime::eligible(program, &frame) {
        return true.into();
    }
    if !first
        && ptr.get_attrib("multiple_outputs").is_some()
        && !runtime::prefer_fusion(program, &frame)
    {
        return true.into();
    }
    let Some(mut call) = runtime::Invocation::prepare(program, &frame) else {
        // Plain sequence arguments use the same peek and commit path as
        // other inputs. Only re-enter R when an expression needs evaluation.
        if first && let Some(sym) = runtime::sequence_promise(program, &frame) {
            return sym.into();
        }
        return true.into();
    };
    match execute(plan, &mut call, &frame) {
        Ok(true) => {
            call.commit(program, &frame);
            false.into()
        }
        Ok(false) => true.into(),
        Err(condition) => condition,
    }
}

// Rewriting the operands of a base primitive is safe only while a
// user-defined function cannot capture them or change their evaluation order.
#[extendr]
fn base_visible(
    names: Vec<String>,
    frame: Environment,
    #[extendr(default = "NULL")] leading: Nullable<List>,
    #[extendr(default = "NULL")] inputs: Nullable<List>,
) -> bool {
    let ops: Vec<_> = names.into_iter().map(Symbol::from_string).collect();
    runtime::unmasked(&ops, &frame)
        && leading.into_option().is_none_or(|args| {
            args.values().all(|arg| {
                arg.as_symbol()
                    .is_some_and(|name| runtime::simple_read(&name, &frame))
            })
        })
        && inputs.into_option().is_none_or(|args| {
            args.values()
                .all(|arg| runtime::plain_operand(&arg, &frame))
        })
}

// Substitute the dispatcher's already forced ... promises into the
// resolved primitive calls. An unevaluated subtree still belongs to R.
#[extendr]
fn retry_operands(expr: Robj, dots: Robj) -> Robj {
    fn restore(x: Robj, dots: &Robj) -> Robj {
        if let Some(call) = x.as_language()
            && call.values().next().is_some_and(|head| head.is_primitive())
        {
            let args: Vec<_> = call.values().map(|arg| restore(arg, dots)).collect();
            return Language::from_values(args).into();
        }
        if x.is_symbol() {
            // R's public pairlist accessors also accept ... objects.
            // The dispatch frame owns the promises throughout this call.
            unsafe {
                let mut node = dots.get();
                while node != extendr_ffi::R_NilValue {
                    if extendr_ffi::TAG(node) == x.get() {
                        return Robj::from_sexp(extendr_ffi::CAR(node));
                    }
                    node = extendr_ffi::CDR(node);
                }
            }
        }
        x
    }
    if dots.rtype() == Rtype::Dot {
        restore(expr, &dots)
    } else {
        expr
    }
}

#[extendr]
fn scalar_result(
    ptr: Robj,
    frame: Environment,
    #[extendr(default = "NULL")] operands: Nullable<List>,
) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return ().into();
    };
    let program = &plan.program;
    let Some(scalar) = &program.scalar else {
        return ().into();
    };
    if !runtime::eligible(program, &frame) {
        return ().into();
    }
    let saved = operands.into_option();
    let inputs = saved.as_ref().map_or(&[][..], List::as_slice);
    let mut call = match runtime::Invocation::prepare_function(program, &frame, inputs) {
        Some(runtime::FunctionCall::Compiled(call)) => call,
        // Return the plan to request the statement alternative in its R frame.
        Some(runtime::FunctionCall::Statements) => return ptr,
        // Saved operands have already run. Resume with those exact values.
        None if !inputs.is_empty() => return ().into(),
        None => {
            return runtime::function_promise(program, &frame)
                .map_or_else(|| ().into(), Into::into);
        }
    };
    match execute(plan, &mut call, &frame) {
        Ok(true) => {
            // An expression in a larger R body must finish its argument
            // reads before the following statement can rebind their sources.
            if scalar.dispatch.is_null() {
                call.commit_inputs(program, &frame);
            }
            call.result()
        }
        Ok(false) => ().into(),
        Err(condition) => condition,
    }
}

fn execute(plan: &Plan, call: &mut runtime::Invocation, frame: &Environment) -> Result<bool, Robj> {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let Ok(mut cache) = plan.cache.try_borrow_mut() else {
            return Ok(false);
        };
        cache.run(&plan.program, call, plan.arithmetic(frame))
    }))
    .unwrap_or(Ok(false));
    if !matches!(result, Ok(true)) {
        call.restore_outputs();
    }
    result
}

#[extendr]
fn can_scan(ptr: Robj, frame: Environment) -> bool {
    get_plan(&ptr)
        .is_some_and(|plan| !plan.program.draws() && runtime::eligible(&plan.program, &frame))
        && runtime::unmasked(&["repeat", "{", "next"].map(Symbol::from_string), &frame)
}

// Search a numeric guard up to the first iteration needing R. The plan
// contains only "for (i in seq_along(x)) if (test) break". No writes
// escape this invocation. R performs the actual iteration in its own frame.
#[extendr]
fn seek(ptr: Robj, frame: Environment, start: i32, end: i32) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return start.into();
    };
    let program = &plan.program;
    let ir::Stmt::For(index, ir::Sequence::Count(ir::Expr::Size(_, input)), _) = &program.body
    else {
        return start.into();
    };
    if start < 1
        || start >= end
        || program.draws()
        || !runtime::eligible(program, &frame)
        || !runtime::search_ready(program, &frame)
    {
        return start.into();
    }
    let Some(mut call) = runtime::Invocation::prepare(program, &frame) else {
        return start.into();
    };
    if call.slots[*input].len != end {
        return start.into();
    }
    call.slots[*index].start = start - 1;
    match execute(plan, &mut call, &frame) {
        Ok(true) => (call.slots[*index].scalar as i32).into(),
        Ok(false) => start.into(),
        Err(condition) => condition,
    }
}

#[extendr]
fn stats(ptr: Robj) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return ().into();
    };
    let cache = plan.cache.borrow();
    let kernels = cache
        .entries
        .iter()
        .filter_map(|entry| entry.kernel.as_ref());
    let mut counts = vec![
        kernels.clone().count() as f64,
        cache.runs as f64,
        cache.retries as f64,
        cache.compile_seconds,
    ];
    if plan.program.helper.is_some() {
        counts.extend([
            cache.iterations as f64,
            cache.calls as f64,
            cache.inlined as f64,
        ]);
    } else {
        counts.extend([
            cache.simd_elements as f64,
            cache.update_panels as f64,
            cache.register_columns as f64,
            kernels.clone().filter(|k| k.compact_updates).count() as f64,
            cache.fixed_updates as f64,
            kernels.clone().map(|k| k.unrolled.by_two).sum::<usize>() as f64,
            kernels.map(|k| k.unrolled.by_four).sum::<usize>() as f64,
            cache.reduction_tiles as f64,
            cache.jammed_by_2 as f64,
            cache.jammed_by_4 as f64,
            cache.jammed_by_8 as f64,
            cache.workers as f64,
            cache.packed_panels as f64,
            cache.shared_panels as f64,
        ]);
    }
    let mut result = Robj::from(counts);
    let host = &*jit::HOST;
    let rows = list!(
        panel = host.panel as i32,
        passes = host.passes as i32,
        depth = host.depth as i32,
        stream = host.stream as i32,
        dots = host.dots as i32,
        revisit = host.revisit as i32,
        transpose = host.transpose as i32
    );
    let _ = result.set_attrib("block_rows", rows);
    result
}

extendr_module! {
    mod accelerate_native;
    fn rcpp_providers;
    fn closure_pointer;
    fn user_target;
    fn native_matches;
    fn plan;
    fn link_outputs;
    fn needs_r;
    fn can_scan;
    fn seek;
    fn callback_plan;
    fn scalar_plan;
    fn base_visible;
    fn retry_operands;
    fn scalar_result;
    fn stats;
}
