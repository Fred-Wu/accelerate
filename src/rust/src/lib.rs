mod closure;
mod functions;
mod ir;
mod jit;
mod native_registry;
mod runtime;
use ir::shape;
mod syntax;

use extendr_api::prelude::*;
use std::cell::RefCell;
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
    fills: bool,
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
    inlined: u64,
    compile_seconds: f64,
}

struct Plan {
    program: Rc<syntax::Program>,
    cache: RefCell<Cache>,
}

impl Cache {
    fn run(
        &mut self,
        program: &syntax::Program,
        call: &mut runtime::Invocation,
        fused: bool,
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
        let arithmetic = jit::Arithmetic::current();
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
                    fused,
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
        if let Some(kind) = kernel.output_kind {
            if call.allocate_output(kind).is_none() {
                return Ok(false);
            }
        } else if program.scalar.is_none()
            && call.prepare_outputs(program, &kernel.storage).is_none()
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
            self.inlined += counts.calls;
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
        // Select a candidate plan. eligible() checks its writes before execution.
        let Some(f) = runtime::function_argument(&name, &frame, None) else {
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
fn inline_plan(expr: Robj, registry: Environment) -> Robj {
    make_plan(syntax::parse(&expr, &registry, true), false)
}

#[extendr]
fn scalar_plan(
    expr: Robj,
    params: List,
    registry: Environment,
    dispatch: Robj,
    scope: Environment,
) -> Robj {
    let parsed = syntax::parse_scalar(&expr, &params, &registry, dispatch, scope);
    let calls = parsed.as_ref().is_some_and(|p| {
        !p.users.is_empty() || p.scalar.as_ref().is_some_and(|s| !s.calls.is_empty())
    });
    let assignments = parsed
        .as_ref()
        .and_then(|p| p.scalar.as_ref())
        .is_some_and(|s| s.has_assignments);
    let mut ptr = make_plan(parsed, false);
    if assignments && ptr.set_attrib("has_assignments", true).is_err() {
        return ().into();
    }
    if calls && ptr.set_attrib("function_calls", true).is_err() {
        return ().into();
    }
    ptr
}

fn make_plan(parsed: Option<syntax::Program>, single_use: bool) -> Robj {
    match parsed {
        Some(program) => ExternalPtr::new(Plan {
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

// Inspect the same static restrictions as the dispatchers without reading
// argument bindings, preparing an invocation or consulting the kernel cache.
#[extendr]
fn plan_kind(ptr: Robj) -> &'static str {
    let Some(plan) = get_plan(&ptr) else {
        return "unavailable";
    };
    // Arithmetic on export results also receives literals through input
    // slots. A missing scalar there always fails the native input check.
    let missing_input = ptr
        .get_attrib("inputs")
        .and_then(|x| x.as_list())
        .is_some_and(|inputs| {
            inputs
                .values()
                .any(|x| runtime::numeric_constant(&x).is_some_and(|(v, _)| v.is_nan()))
        });
    if plan.program.missing_constant || missing_input {
        "missing_constant"
    } else if plan.program.helper.is_some() {
        "helper"
    } else {
        "native"
    }
}

#[extendr]
fn needs_r(ptr: Robj, frame: Environment, first: bool) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return true.into();
    };
    let program = &plan.program;
    if program.scalar.is_some() || !runtime::eligible(program, &frame, None) {
        return true.into();
    }
    let fusion = if first {
        None
    } else {
        ptr.get_attrib("fused_multiple_outputs")
            .and_then(|x| x.as_bool())
    };
    if fusion == Some(true) && !runtime::prefer_fusion(program, &frame) {
        return true.into();
    }
    if program.missing_constant {
        return runtime::check_inputs(program, &frame).fallback(|| true.into());
    }
    let mut call = match runtime::Invocation::prepare(program, &frame) {
        Ok(call) => call,
        Err(runtime::Inputs::Invalid(name)) => return name,
        Err(inputs) => {
            // Only re-enter R when the sequence needs evaluation.
            if first && let Some(sym) = runtime::sequence_promise(program, &frame) {
                return sym.into();
            }
            return inputs.fallback(|| true.into());
        }
    };
    match execute(plan, &mut call, fusion.is_some()) {
        Ok(true) => {
            call.commit(program, &frame);
            false.into()
        }
        // An uninitialized local may require an inherited value on retry.
        Ok(false) => runtime::check_inputs(program, &frame).fallback(|| true.into()),
        Err(condition) => condition,
    }
}

#[extendr]
fn base_visible(names: Vec<String>, frame: Environment) -> bool {
    let ops: Vec<_> = names.into_iter().map(Symbol::from_string).collect();
    runtime::unmasked(&ops, &frame)
}

#[extendr]
fn invalid_input(name: Symbol, frame: Environment) -> bool {
    runtime::invalid_input(&name, &frame) == Some(true)
}

#[extendr]
fn loop_assignments(ptr: Robj, frame: Environment) -> Vec<String> {
    get_plan(&ptr)
        .map(|plan| runtime::loop_assignments(&plan.program, &frame))
        .unwrap_or_default()
}

#[extendr]
fn plan_visible(ptr: Robj, frame: Environment) -> bool {
    // Check the original operator bindings before R evaluates any inputs.
    get_plan(&ptr).is_some_and(|plan| runtime::eligible(&plan.program, &frame, None))
}

#[extendr]
fn scalar_result(ptr: Robj, frame: Environment) -> Robj {
    let Some(plan) = get_plan(&ptr) else {
        return ().into();
    };
    let program = &plan.program;
    let Some(scalar) = &program.scalar else {
        return ().into();
    };
    if !runtime::eligible(program, &frame, None) {
        return ().into();
    }
    let prepared = if program.missing_constant {
        scalar
            .has_assignments
            .then_some(runtime::FunctionCall::Statements)
    } else {
        runtime::Invocation::prepare_function(program, &frame)
    };
    let mut call = match prepared {
        Some(runtime::FunctionCall::Compiled(call)) => call,
        other => {
            // Reject supplied data before evaluating a constructor or
            // running the first statement in a multi-statement function.
            let inputs = runtime::check_inputs(program, &frame);
            if let runtime::Inputs::Invalid(name) = inputs {
                return name;
            }
            if other.is_some() {
                return ptr;
            }
            if !program.missing_constant
                && let Some(sym) = runtime::function_promise(program, &frame)
            {
                return sym.into();
            }
            // A default may depend on a local created by an earlier
            // statement. Evaluate those statements in the function frame.
            if scalar.has_assignments && matches!(inputs, runtime::Inputs::Unknown(_)) {
                return ptr;
            }
            return inputs.fallback(|| ().into());
        }
    };
    match execute(plan, &mut call, false) {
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

fn execute(plan: &Plan, call: &mut runtime::Invocation, fused: bool) -> Result<bool, Robj> {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let Ok(mut cache) = plan.cache.try_borrow_mut() else {
            return Ok(false);
        };
        cache.run(&plan.program, call, fused)
    }))
    .unwrap_or(Ok(false));
    if !matches!(result, Ok(true)) {
        call.restore_outputs();
    }
    result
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
        counts.extend([cache.iterations as f64, cache.inlined as f64]);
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
    fn plan_kind;
    fn needs_r;
    fn inline_plan;
    fn scalar_plan;
    fn base_visible;
    fn invalid_input;
    fn loop_assignments;
    fn plan_visible;
    fn scalar_result;
    fn stats;
}
