mod arguments;
mod buffers;
pub use arguments::function_promise;
pub use buffers::FunctionCall;

use super::{
    CALLABLE, DOUBLE, FILLS, INDEX, INTEGER, LOGICAL, READ_ELEMENTS, SEQUENCE_INPUT, Slot, VECTOR,
    WRITE, syntax::Program,
};
use crate::ir::shape::{Layout, Shape};
use extendr_api::prelude::*;
use extendr_ffi::{self as ffi, Rboolean, SEXP};
use std::ffi::c_void;
use std::rc::Rc;

pub type Entry = unsafe extern "C" fn(*mut c_void) -> SEXP;

// Public R APIs for inspecting bindings and attributes that extendr 0.9
// does not yet expose with their R 4.6 signatures.
#[allow(
    improper_ctypes,
    reason = "SEXP is an opaque pointer to extendr-ffi's non-exhaustive SEXPREC"
)]
unsafe extern "C" {
    fn Rf_GetOption1(name: SEXP) -> SEXP;
    fn MAYBE_SHARED(x: SEXP) -> i32;
    fn R_GetBindingType(sym: SEXP, env: SEXP) -> i32;
    fn R_DelayedBindingExpression(sym: SEXP, env: SEXP) -> SEXP;
    fn R_DelayedBindingEnvironment(sym: SEXP, env: SEXP) -> SEXP;
    fn R_EnvironmentIsLocked(env: SEXP) -> Rboolean;
    fn R_BindingIsLocked(sym: SEXP, env: SEXP) -> Rboolean;
    fn R_getAttribCount(x: SEXP) -> isize;
    fn R_altrep_class_package(x: SEXP) -> SEXP;
    fn R_getVar(sym: SEXP, env: SEXP, inherits: Rboolean) -> SEXP;
    fn R_getRegisteredNamespace(name: *const std::ffi::c_char) -> SEXP;
    fn Rf_inherits(x: SEXP, class: *const std::ffi::c_char) -> Rboolean;
    fn R_tryCatch(
        run: Entry,
        data: *mut c_void,
        classes: SEXP,
        handle: unsafe extern "C" fn(SEXP, *mut c_void) -> SEXP,
        handler_data: *mut c_void,
        cleanup: Option<unsafe extern "C" fn(*mut c_void)>,
        cleanup_data: *mut c_void,
    ) -> SEXP;
    fn wilcox_free();
    fn signrank_free();
}

// Read once on R's thread. Never consult options inside generated loops.
pub(crate) fn option(key: &std::ffi::CStr) -> Robj {
    unsafe {
        let value = Robj::from_sexp(Rf_GetOption1(ffi::Rf_install(key.as_ptr())));
        if value.is_altrep() || value.is_object() {
            ().into()
        } else {
            value
        }
    }
}

// An Rmath warning or error leaves the run incomplete, so R can replay
// the original expression. An interrupt must reach the caller immediately.
unsafe extern "C" fn caught(condition: SEXP, _: *mut c_void) -> SEXP {
    unsafe {
        if Rf_inherits(condition, c"interrupt".as_ptr()) == Rboolean::TRUE {
            condition
        } else {
            ffi::R_NilValue
        }
    }
}

pub struct Rmath {
    classes: Robj,
    pub draws: bool,
    wilcox: bool,
    signrank: bool,
}

impl Rmath {
    pub fn protect(slot: &mut Option<Self>) -> &mut Self {
        slot.get_or_insert_with(|| Self {
            classes: r!(["warning", "error", "interrupt"]),
            draws: false,
            wilcox: false,
            signrank: false,
        })
    }

    pub fn register(slot: &mut Option<Self>, name: &str) {
        let math = Self::protect(slot);
        math.draws |= name.starts_with('r');
        math.wilcox |= name.ends_with("wilcox");
        math.signrank |= name.ends_with("signrank");
    }

    // R calls the generated entry directly. Its own interrupt checks
    // return conditions (including time limits) without invoking caught.
    pub unsafe fn run(&self, entry: Entry, data: *mut c_void, helper: Option<&Self>) -> SEXP {
        unsafe {
            let null = std::ptr::null_mut();
            let result = R_tryCatch(entry, data, self.classes.get(), caught, null, None, null);
            // These distributions cache scratch space across scalar calls.
            if self.wilcox || helper.is_some_and(|m| m.wilcox) {
                wilcox_free();
            }
            if self.signrank || helper.is_some_and(|m| m.signrank) {
                signrank_free();
            }
            result
        }
    }
}

// A retry reads the original seed again. Box-Muller has a spare normal
// outside .Random.seed, and user-defined generators can hold private state.
fn rollback_safe_seed() -> bool {
    let env = global_env();
    let name = Symbol::from_string(".Random.seed");
    match binding(&name, &env) {
        UNBOUND => return unsafe { R_EnvironmentIsLocked(env.get()) != Rboolean::TRUE },
        VALUE | FORCED => (),
        _ => return false,
    }
    if unsafe { R_BindingIsLocked(name.get(), env.get()) == Rboolean::TRUE } {
        return false;
    }
    let seed = value(&name, &env);
    if seed.rtype() != Rtype::Integers || seed.is_altrep() || seed.is_object() {
        return false;
    }
    let Some(&code) = seed.as_integer_slice().and_then(|s| s.first()) else {
        return false;
    };
    rollback_safe_kind(code, seed.len(), cfg!(r_binom_kind))
}

fn rollback_safe_kind(code: i32, len: usize, has_binom_kind: bool) -> bool {
    // R versions with RNGkind(binom.kind=) store the binomial algorithm
    // above the single decimal digit for sample.kind. Both BTPE variants
    // use the generator state saved in .Random.seed.
    if code < 0 || code / 100_000 > i32::from(has_binom_kind) {
        return false;
    }
    let size = match code % 100 {
        0 => 4,
        1 | 2 => 3,
        3 => 626,
        4 | 6 => 102,
        7 => 7,
        _ => return false,
    };
    len == size
        && matches!((code / 100) % 100, 0 | 1 | 4 | 5)
        && matches!((code / 10_000) % 10, 0 | 1)
}

const UNBOUND: i32 = 0;
const VALUE: i32 = 1;
const DELAYED: i32 = 3;
const FORCED: i32 = 4;

fn binding(sym: &Symbol, env: &Environment) -> i32 {
    unsafe { R_GetBindingType(sym.get(), env.get()) }
}

fn value(sym: &Symbol, env: &Environment) -> Robj {
    unsafe { Robj::from_sexp(R_getVar(sym.get(), env.get(), Rboolean::FALSE)) }
}

pub fn registered(sym: &Symbol, registry: &Environment) -> Option<Robj> {
    (binding(sym, registry) == VALUE).then(|| value(sym, registry))
}

// Look through a direct function argument without running user code.
// Other promises and active bindings keep R's evaluation order.
pub fn function_argument(sym: &Symbol, frame: &Environment) -> Option<Robj> {
    match binding(sym, frame) {
        VALUE | FORCED => return Some(value(sym, frame)),
        DELAYED => {}
        _ => return None,
    }
    unsafe {
        let expr = Robj::from_sexp(R_DelayedBindingExpression(sym.get(), frame.get()));
        if expr.is_function() {
            return Some(expr);
        }
        let name = expr.as_symbol()?;
        let mut env = R_DelayedBindingEnvironment(sym.get(), frame.get());
        while !env.is_null() && env != ffi::R_NilValue && env != ffi::R_EmptyEnv {
            match R_GetBindingType(name.get(), env) {
                UNBOUND => env = ffi::get_parent_env(env),
                VALUE | FORCED => {
                    return Some(Robj::from_sexp(R_getVar(name.get(), env, Rboolean::FALSE)));
                }
                _ => return None,
            }
        }
    }
    None
}

// A provider's R symbol is cleared on DLL unload. Compare the actual
// closure, including when an accelerated function survives a redefinition.
fn user_binding(user: &crate::functions::UserBinding, frame: &Environment) -> bool {
    if [&user.owner, &user.export].iter().any(|ptr| {
        !ptr.is_external_pointer() || unsafe { ffi::R_ExternalPtrAddr(ptr.get()) }.is_null()
    }) {
        return false;
    }
    if user.embedded {
        return true;
    }
    unsafe {
        let mut env = if let Some(pkg) = &user.namespace {
            let Ok(pkg) = std::ffi::CString::new(pkg.as_str()) else {
                return false;
            };
            R_getRegisteredNamespace(pkg.as_ptr())
        } else {
            frame.get()
        };
        while !env.is_null() && env != ffi::R_NilValue && env != ffi::R_EmptyEnv {
            match R_GetBindingType(user.name.get(), env) {
                UNBOUND if user.namespace.is_none() => env = ffi::get_parent_env(env),
                DELAYED if env == frame.get() => {
                    return function_argument(&user.name, frame)
                        .is_some_and(|f| f.get() == user.function.get());
                }
                VALUE | FORCED => {
                    return R_getVar(user.name.get(), env, Rboolean::FALSE) == user.function.get();
                }
                _ => return false,
            }
        }
    }
    false
}

pub fn eligible(program: &Program, frame: &Environment) -> bool {
    unmasked(&program.ops, frame)
        && (!program.draws()
            || (rollback_safe_seed() && program.vars.iter().all(|s| s.as_str() != ".Random.seed")))
        && program.users.iter().all(|user| user_binding(user, frame))
        && program
            .stats
            .iter()
            .all(|(sym, qualified)| stats_binding(sym, *qualified, frame))
}

// A bare stats name must still resolve to the package export on every
// invocation. Never force a user's promise or read an active binding here.
pub fn stats_binding(sym: &Symbol, qualified: bool, frame: &Environment) -> bool {
    unsafe {
        let stats = R_getRegisteredNamespace(c"stats".as_ptr());
        if stats.is_null() || stats == ffi::R_NilValue {
            return false;
        }
        let name = sym.get();
        let expected = R_GetBindingType(name, stats);
        if !matches!(expected, VALUE | FORCED | DELAYED)
            || R_BindingIsLocked(name, stats) != Rboolean::TRUE
        {
            return false;
        }
        // Tracing replaces a namespace export with a classed function.
        // Respect it even when the caller spells the name as stats::foo.
        if expected != DELAYED {
            let function = R_getVar(name, stats, Rboolean::FALSE);
            if ffi::TYPEOF(function) != ffi::SEXPTYPE::CLOSXP
                || ffi::Rf_isObject(function) == Rboolean::TRUE
                || ffi::get_closure_env(function) != stats
            {
                return false;
            }
        }
        if qualified {
            return true;
        }
        let mut env = frame.get();
        while env != ffi::R_EmptyEnv {
            match R_GetBindingType(name, env) {
                UNBOUND => env = ffi::get_parent_env(env),
                VALUE | FORCED if expected != DELAYED => {
                    return R_getVar(name, env, Rboolean::FALSE)
                        == R_getVar(name, stats, Rboolean::FALSE);
                }
                DELAYED if expected == DELAYED => {
                    return R_DelayedBindingEnvironment(name, env)
                        == R_DelayedBindingEnvironment(name, stats)
                        && R_DelayedBindingExpression(name, env)
                            == R_DelayedBindingExpression(name, stats);
                }
                _ => return false,
            }
        }
        false
    }
}

// A leading argument is evaluated before an inner primitive is resolved.
// Only plain reads can share the enclosing operator visibility check.
pub fn simple_read(name: &Symbol, frame: &Environment) -> bool {
    match binding(name, frame) {
        VALUE | FORCED => true,
        DELAYED => peek(name, frame).is_some(),
        _ => false,
    }
}

pub fn unmasked(ops: &[Symbol], frame: &Environment) -> bool {
    // The frame roots its entire parent chain. Inspect bindings without
    // allocating an extendr handle for every environment on the search path.
    unsafe {
        let mut env = frame.get();
        if R_EnvironmentIsLocked(env) == Rboolean::TRUE {
            return false;
        }
        while env != ffi::R_BaseEnv && env != ffi::R_BaseNamespace {
            if env == ffi::R_EmptyEnv
                || ops
                    .iter()
                    .any(|s| R_GetBindingType(s.get(), env) != UNBOUND)
            {
                return false;
            }
            env = ffi::get_parent_env(env);
        }
        true
    }
}

pub fn sequence_promise(program: &Program, frame: &Environment) -> Option<Symbol> {
    program
        .vars
        .iter()
        .zip(&program.roles)
        .find_map(|(sym, role)| {
            (role & SEQUENCE_INPUT != 0
                && binding(sym, frame) == DELAYED
                && peek(sym, frame).is_none())
            .then(|| sym.clone())
        })
}

// A search skips whole iterations. It must neither force promises nor
// skip an observable assignment to a locked or active index binding.
pub fn search_ready(program: &Program, frame: &Environment) -> bool {
    program.vars.iter().zip(&program.roles).all(|(sym, role)| {
        let state = binding(sym, frame);
        if role & (INDEX | CALLABLE) != 0 {
            matches!(state, UNBOUND | VALUE | FORCED)
        } else {
            matches!(state, VALUE | FORCED)
        }
    })
}

fn kind(x: &Robj) -> Option<i32> {
    Some(match x.rtype() {
        Rtype::Doubles => DOUBLE,
        Rtype::Integers => INTEGER,
        Rtype::Logicals => LOGICAL,
        _ => return None,
    })
}

// A factorisation can supply several arguments from one list. Only
// inspect an existing plain list and a literal, in-range position.
fn list_element(arg: &Robj, index: &Robj, env: Environment, frame: &Environment) -> Option<Robj> {
    let name = arg.as_symbol()?;
    if name.as_str().starts_with("..") {
        return None;
    }
    let (n, INTEGER | DOUBLE) = literal(index)? else {
        return None;
    };
    let x = direct_value(&name, env, frame)?;
    if x.is_object() || x.is_s4() || x.is_altrep() {
        return None;
    }
    let list = x.as_list()?;
    if n < 1. || n > list.len() as f64 || n.fract() != 0. {
        return None;
    }
    let item = list.elt(n as usize - 1).ok()?;
    plain_kind(&item)?;
    Some(item)
}

// Only inspect literals and ordinary values in a different frame. A branch
// that never reads a variable must leave its promise unevaluated.
fn peek(sym: &Symbol, frame: &Environment) -> Option<Robj> {
    let expr = unsafe { Robj::from_sexp(R_DelayedBindingExpression(sym.get(), frame.get())) };
    if kind(&expr).is_some() {
        return Some(expr);
    }
    let env = unsafe { Robj::from_sexp(R_DelayedBindingEnvironment(sym.get(), frame.get())) }
        .as_environment()?;
    if let Some(call) = expr.as_language() {
        let mut args = call.iter();
        let op = args.next()?.1.as_symbol()?;
        let (tag, arg) = args.next()?;
        if !tag.is_empty()
            || !matches!(op.as_str(), "-" | "[[")
            || !unmasked(std::slice::from_ref(&op), &env)
        {
            return None;
        }
        if op.as_str() == "[[" {
            let (tag, index) = args.next()?;
            if !tag.is_empty() || args.next().is_some() {
                return None;
            }
            return list_element(&arg, &index, env, frame);
        }
        // R parses a negative literal such as -2L as a call to unary minus.
        if args.next().is_some() {
            return None;
        }
        let (number, kind) = literal(&arg)?;
        return match kind {
            INTEGER => Some((-(number as i32)).into()),
            DOUBLE => Some((-number).into()),
            _ => None,
        };
    }
    let name = expr.as_symbol()?;
    direct_value(&name, env, frame)
}

// Match lexical lookup without crossing an active or unforced binding.
// A default argument can refer back to the current frame.
fn direct_value(name: &Symbol, mut scope: Environment, frame: &Environment) -> Option<Robj> {
    while unsafe { scope.get() != frame.get() && scope.get() != ffi::R_EmptyEnv } {
        match binding(name, &scope) {
            UNBOUND => scope = scope.parent()?,
            VALUE | FORCED => return Some(value(name, &scope)),
            _ => return None,
        }
    }
    None
}

fn plain_kind(x: &Robj) -> Option<i32> {
    let k = kind(x)?;
    if x.is_object()
        || x.is_s4()
        || (x.is_altrep()
            && unsafe { R_altrep_class_package(x.get()) != ffi::Rf_install(c"base".as_ptr()) })
    {
        return None;
    }
    Some(k)
}

pub fn literal(x: &Robj) -> Option<(f64, i32)> {
    let k = plain_kind(x)?;
    if x.len() != 1 || unsafe { R_getAttribCount(x.get()) } != 0 {
        return None;
    }
    let v = match k {
        DOUBLE => x.as_real()?,
        INTEGER => f64::from(x.as_integer()?),
        _ => f64::from(x.as_bool()?),
    };
    (!v.is_nan()).then_some((v, k))
}

fn prepare_slot(
    frame: &Environment,
    sym: &Symbol,
    role: u8,
    original: &mut Option<Robj>,
    allow_reuse: bool,
) -> Option<(Slot, Robj)> {
    let state = binding(sym, frame);
    if !matches!(state, UNBOUND | VALUE | DELAYED | FORCED)
        || (state != UNBOUND
            && unsafe { R_BindingIsLocked(sym.get(), frame.get()) } == Rboolean::TRUE)
    {
        return None;
    }
    let mut slot = Slot::default();
    if role & CALLABLE != 0 {
        // Callable slots track the first read of a function argument.
        slot.kind = DOUBLE;
        slot.delayed = state == DELAYED;
        return Some((slot, ().into()));
    }
    if role & INDEX != 0 {
        // The sequence determines the type of the loop variable.
        return Some((slot, ().into()));
    }
    if state == UNBOUND {
        return (role & WRITE != 0 && role & VECTOR == 0).then(|| (slot, ().into()));
    }
    let mut unique = false;
    let x = if state == DELAYED {
        slot.delayed = true;
        peek(sym, frame)?
    } else if allow_reuse && state == VALUE && role & (VECTOR | WRITE) == (VECTOR | WRITE) {
        // Check before extendr adds its own reference to the protection list.
        unsafe {
            let raw = R_getVar(sym.get(), frame.get(), Rboolean::FALSE);
            unique = MAYBE_SHARED(raw) == 0;
            Robj::from_sexp(raw)
        }
    } else {
        value(sym, frame)
    };
    if role & VECTOR == 0 {
        (slot.scalar, slot.kind) = literal(&x)?;
        slot.len = 1;
        return Some((slot, x));
    }
    let shape = slot.describe(&x)?;
    if role & WRITE == 0 {
        slot.object = unsafe { x.get().cast() };
        if role & READ_ELEMENTS != 0 {
            slot.data = unsafe { ffi::DATAPTR_RO(x.get()).cast_mut() };
        }
        return Some((slot, x));
    }
    // A zero-filled local can be restored exactly on a failed guard.
    // Inspect the actual bytes, including the sign bit of floating zero.
    if unique && !x.is_altrep() && slot.len > 0 {
        let data = unsafe { ffi::DATAPTR_RO(x.get()) };
        let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), slot.byte_len()) };
        if all_zero(bytes) {
            slot.data = slot.writable_data(&x);
            slot.reused_zero = true;
            return Some((slot, x));
        }
    }
    // The coverage proof needs the current dimensions of every input.
    // Keep the original rooted until all slots have been prepared.
    let mut copy = Robj::alloc_vector(x.sexptype(), x.len());
    if matches!(shape, Shape::Matrix { .. }) {
        copy.set_attrib(dim_symbol(), x.get_attrib(dim_symbol())?)
            .ok()?;
    }
    slot.data = slot.writable_data(&copy);
    *original = Some(x);
    Some((slot, copy))
}

// Compare whole blocks so the compiler can use wide loads. Reject a
// nonzero prefix without scanning the rest of a populated vector.
fn all_zero(bytes: &[u8]) -> bool {
    let (blocks, tail) = bytes.as_chunks::<128>();
    blocks.iter().all(|block| *block == [0; 128]) && tail.iter().all(|&b| b == 0)
}

impl Slot {
    // Only plain numeric storage with optional two-dimensional extents can
    // be borrowed. All products and subsequent offsets must fit R's int.
    fn describe(&mut self, x: &Robj) -> Option<Shape> {
        self.kind = plain_kind(x)?;
        self.len = i32::try_from(x.len()).ok()?;
        match unsafe { R_getAttribCount(x.get()) } {
            0 if self.len == 1 => Some(Shape::Scalar),
            0 => Some(Shape::Vector(self.len)),
            1 => {
                let dim = x.get_attrib(dim_symbol())?;
                let &[rows, cols] = dim.as_integer_slice()? else {
                    return None;
                };
                if rows < 0 || cols < 0 || rows.checked_mul(cols)? != self.len {
                    return None;
                }
                self.matrix = 1;
                self.rows = rows;
                self.cols = cols;
                Some(Shape::Matrix { rows, cols })
            }
            _ => None,
        }
    }

    fn writable_data(&self, x: &Robj) -> *mut c_void {
        unsafe {
            match self.kind {
                DOUBLE => ffi::REAL(x.get()).cast(),
                INTEGER => ffi::INTEGER(x.get()).cast(),
                _ => ffi::LOGICAL(x.get()).cast(),
            }
        }
    }

    fn byte_len(&self) -> usize {
        self.len as usize * if self.kind == DOUBLE { 8 } else { 4 }
    }

    pub fn result(&self) -> Robj {
        match self.kind {
            DOUBLE => self.scalar.into(),
            INTEGER => (self.scalar as i32).into(),
            LOGICAL if self.scalar == i32::MIN as f64 => Rbool::na().into(),
            _ => (self.scalar != 0.).into(),
        }
    }
}

pub struct Invocation {
    pub slots: Vec<Slot>,
    pub copied_bytes: usize,
    pub skipped_bytes: usize,
    pub layout: Option<Layout>,
    pub inlined: Option<Rc<Program>>,
    roots: Vec<Robj>,
}

impl Invocation {
    pub fn prepare(program: &Program, frame: &Environment) -> Option<Self> {
        // Check the closure before allocating any private output buffers.
        // A general R helper should cost only one check at loop entry.
        let helper = if let Some(site) = &program.helper {
            let mut delayed = 0u64;
            for (i, sym) in program.vars.iter().enumerate() {
                // The sequence always forces its own input.
                if program.roles[i] & SEQUENCE_INPUT == 0 && binding(sym, frame) == DELAYED {
                    delayed |= 1 << i;
                }
            }
            Some((
                site.id,
                site.prepare(&program.vars[site.id], frame, delayed)?,
            ))
        } else {
            None
        };
        let mut slots = Vec::with_capacity(program.roles.len());
        let mut roots = Vec::with_capacity(program.roles.len());
        // Calls into R can expose a partly written binding. Keep their
        // outputs private until the invocation has completed.
        let allow_reuse = program.rmath.is_none() && program.users.is_empty();
        let mut pending = Vec::new();
        let mut skipped_bytes = 0;
        let mut fills = program.fills.iter();
        for (id, (sym, &role)) in program.vars.iter().zip(&program.roles).enumerate() {
            let fill = if role & FILLS != 0 {
                Some(fills.next()?)
            } else {
                None
            };
            let mut original = None;
            let (slot, root) = prepare_slot(frame, sym, role, &mut original, allow_reuse)?;
            if slot.reused_zero {
                skipped_bytes += slot.byte_len();
            }
            if original.is_some() || fill.is_some_and(|f| f.borrowed) {
                pending.push((id, original, fill));
            }
            slots.push(slot);
            roots.push(root);
        }
        let mut copied_bytes = 0;
        for (id, x, fill) in pending {
            let slot = slots[id];
            let Some(x) = x else {
                // A unique zero local still updates in place. Every input
                // load of this cell precedes its first store, and no other
                // iteration reads it. Only the owner performs rollback.
                debug_assert!(slot.reused_zero);
                slots.push(Slot {
                    reused_zero: false,
                    ..slot
                });
                continue;
            };
            let span = fill
                .and_then(|f| f.coverage(&program.body, &slots))
                .unwrap_or_default();
            let width = if slot.kind == DOUBLE { 8 } else { 4 };
            let len = slot.len as usize;
            let borrowed = fill.is_some_and(|f| f.borrowed);
            skipped_bytes += span.len() * width;
            copied_bytes += (len - span.len()) * width;
            if !borrowed && span.len() == len {
                continue;
            }
            let data = unsafe { ffi::DATAPTR_RO(x.get()) };
            span.gaps(len, |cells| {
                // SAFETY: the original and private output are disjoint
                // and the span was checked against this output's shape.
                unsafe {
                    let start = cells.start * width;
                    std::ptr::copy_nonoverlapping(
                        data.cast::<u8>().add(start),
                        slot.data.cast::<u8>().add(start),
                        cells.len() * width,
                    );
                }
            });
            if borrowed {
                slots.push(Slot {
                    data: data.cast_mut(),
                    object: unsafe { x.get().cast() },
                    delayed: false,
                    ..slot
                });
                roots.push(x);
            }
        }
        let mut inlined = None;
        if let Some((id, target)) = helper {
            // The callable slot roots a private R call when needed.
            let slot = &mut slots[id];
            match target {
                crate::closure::Target::R(call, kind) => {
                    slot.kind = kind;
                    slot.object = unsafe { call.get().cast() };
                    slot.data = unsafe { frame.get().cast() };
                    roots[id] = call;
                }
                crate::closure::Target::Inline(program) => inlined = Some(program),
            }
        }
        Some(Self {
            slots,
            copied_bytes,
            skipped_bytes,
            layout: None,
            roots,
            inlined,
        })
    }

    pub fn restore_outputs(&mut self) {
        for slot in &self.slots {
            if slot.reused_zero {
                // The invocation still roots this ordinary writable vector.
                unsafe { slot.data.cast::<u8>().write_bytes(0, slot.byte_len()) };
            }
        }
    }

    pub fn commit(self, program: &Program, frame: &Environment) {
        for (sym, slot) in program.vars.iter().zip(&self.slots) {
            if slot.delayed && slot.read != 0 {
                value(sym, frame);
            }
        }
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.dirty == 0 {
                continue;
            }
            let result = if slot.dirty == crate::NULL_INDEX {
                ().into()
            } else if program.roles[i] & VECTOR != 0 {
                self.roots[i].clone()
            } else {
                slot.result()
            };
            frame.set_local(program.vars[i].clone(), result);
        }
    }
}

// Resolve the current helper without forcing unused arguments or running
// active bindings. Commit forces a direct promise only when the call ran.
pub fn callback_function(sym: &Symbol, frame: &Environment) -> Option<Function> {
    let mut env = frame.clone();
    while unsafe { env.get() != ffi::R_EmptyEnv } {
        match binding(sym, &env) {
            VALUE | FORCED => return value(sym, &env).as_function(),
            DELAYED if unsafe { env.get() == frame.get() } => {
                return function_argument(sym, frame)?.as_function();
            }
            UNBOUND => env = env.parent()?,
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::rollback_safe_kind;

    #[test]
    fn seed_fields_follow_the_host_rng_format() {
        assert!(rollback_safe_kind(10_403, 626, false));
        assert!(!rollback_safe_kind(110_403, 626, false));
        for code in [403, 10_403, 100_403, 110_403] {
            assert!(rollback_safe_kind(code, 626, true));
            assert!(!rollback_safe_kind(code, 625, true));
        }
        // Unknown binomial and sample kinds, Box-Muller and user generators.
        for code in [210_403, 120_403, 110_203, 110_303, 110_405, i32::MIN] {
            assert!(!rollback_safe_kind(code, 626, true));
        }
    }
}
