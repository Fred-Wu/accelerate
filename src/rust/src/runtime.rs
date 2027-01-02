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
    fn R_DotsExist(env: SEXP) -> Rboolean;
    fn R_DotsLength(env: SEXP) -> i32;
    fn R_GetDotType(i: i32, env: SEXP) -> i32;
    fn R_DotsElt(i: i32, env: SEXP) -> SEXP;
    fn R_DotDelayedExpression(i: i32, env: SEXP) -> SEXP;
    fn R_DotDelayedEnvironment(i: i32, env: SEXP) -> SEXP;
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
    pub fn include(slot: &mut Option<Self>, other: &Self) {
        let math = Self::protect(slot);
        math.wilcox |= other.wilcox;
        math.signrank |= other.signrank;
    }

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

// R_DotType_t has its own numbering in Rinternals.h.
const DOT_VALUE: i32 = 0;
const DOT_DELAYED: i32 = 2;
const DOT_FORCED: i32 = 3;

fn binding(sym: &Symbol, env: &Environment) -> i32 {
    unsafe { R_GetBindingType(sym.get(), env.get()) }
}

fn value(sym: &Symbol, env: &Environment) -> Robj {
    unsafe { Robj::from_sexp(R_getVar(sym.get(), env.get(), Rboolean::FALSE)) }
}

// Commit a delayed read for its effect on the binding. The result stays
// in R's frame and is never used by Rust.
fn force(sym: &Symbol, env: &Environment) {
    unsafe { R_getVar(sym.get(), env.get(), Rboolean::FALSE) };
}

pub fn registered(sym: &Symbol, registry: &Environment) -> Option<Robj> {
    (binding(sym, registry) == VALUE).then(|| value(sym, registry))
}

// Locate a proper ... binding without invoking active bindings on the way.
fn dots_env(mut env: Environment) -> Option<Environment> {
    let dots = dots_symbol();
    while unsafe { env.get() != ffi::R_EmptyEnv } {
        match binding(&dots, &env) {
            UNBOUND => env = env.parent()?,
            VALUE if unsafe { R_DotsExist(env.get()) == Rboolean::TRUE } => return Some(env),
            _ => return None,
        }
    }
    None
}

// Inspect a function argument without forcing it. Registered functions first
// select a candidate by identity, then validate it with the selected program.
pub fn function_argument(
    sym: &Symbol,
    frame: &Environment,
    program: Option<&Program>,
) -> Option<Robj> {
    match binding(sym, frame) {
        VALUE | FORCED => return Some(value(sym, frame)),
        DELAYED => {}
        _ => return None,
    }
    let mut expr = unsafe { Robj::from_sexp(R_DelayedBindingExpression(sym.get(), frame.get())) };
    let mut scope = unsafe { Robj::from_sexp(R_DelayedBindingEnvironment(sym.get(), frame.get())) };
    // Bound chains of forwarded ..n arguments just like nested expressions.
    for _ in 0..64 {
        if expr.is_function() {
            return Some(expr);
        }
        let name = expr.as_symbol()?;
        let env = scope.as_environment()?;
        let Some(index) = name.as_str().strip_prefix("..") else {
            // A default is looked up in this invocation. A counter or other
            // assignment can shadow its source before the first call.
            let stop = program.is_some_and(|p| p.writes(&name)).then_some(frame);
            return direct_value(&name, env, stop);
        };
        if !index.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let i = index.parse::<i32>().ok()?;
        let dots = dots_env(env)?;
        unsafe {
            let env = dots.get();
            if i < 1 || i > R_DotsLength(env) {
                return None;
            }
            match R_GetDotType(i, env) {
                DOT_VALUE | DOT_FORCED => return Some(Robj::from_sexp(R_DotsElt(i, env))),
                DOT_DELAYED => {
                    expr = Robj::from_sexp(R_DotDelayedExpression(i, env));
                    scope = Robj::from_sexp(R_DotDelayedEnvironment(i, env));
                }
                _ => return None,
            }
        }
    }
    None
}

// A provider's R symbol is cleared on DLL unload. Compare the actual
// closure, including when an accelerated function survives a redefinition.
fn user_binding(
    user: &crate::functions::UserBinding,
    frame: &Environment,
    program: &Program,
    enclosing_loop: Option<(&Program, &Environment)>,
) -> bool {
    if [&user.owner, &user.export].iter().any(|ptr| {
        !ptr.is_external_pointer() || unsafe { ffi::R_ExternalPtrAddr(ptr.get()) }.is_null()
    }) {
        return false;
    }
    let Some(scope) = user
        .function
        .as_function()
        .and_then(|fun| fun.environment())
    else {
        return false;
    };
    if !base_operators(&user.export_ops, &scope) {
        return false;
    }
    if let Some((name, expected)) = &user.export_binding {
        let (caller, env) = enclosing_loop.unwrap_or((program, frame));
        let stop = caller.writes(name).then_some(env);
        if !direct_value(name, scope, stop)
            .is_some_and(|value| unsafe { value.get() == expected.get() })
        {
            return false;
        }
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
                DELAYED if env == frame.get() && program.scalar.is_none() => {
                    return function_argument(&user.name, frame, Some(program))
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

pub fn eligible(
    program: &Program,
    frame: &Environment,
    enclosing_loop: Option<(&Program, &Environment)>,
) -> bool {
    // An inlined call can close over the loop's own frame. A write there
    // can replace a function anywhere in the nested lexical lookup chain.
    let stable = |name: &Symbol| {
        enclosing_loop.is_none_or(|(caller, scope)| {
            !caller.writes(name) || direct_value(name, frame.clone(), Some(scope)).is_some()
        })
    };
    unmasked(&program.ops, frame)
        && program.scalar.as_ref().is_none_or(|s| {
            s.calls
                .iter()
                .all(|call| stable(&call.name) && call.valid(frame, enclosing_loop))
        })
        && (!program.draws()
            || (rollback_safe_seed() && program.vars.iter().all(|s| s.as_str() != ".Random.seed")))
        && program.users.iter().all(|user| {
            (user.embedded || user.namespace.is_some() || stable(&user.name))
                && user_binding(user, frame, program, enclosing_loop)
        })
        && program.stats.iter().all(|(sym, qualified)| {
            (*qualified || stable(sym)) && stats_binding(sym, *qualified, frame)
        })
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

pub fn unmasked(ops: &[Symbol], frame: &Environment) -> bool {
    unsafe { R_EnvironmentIsLocked(frame.get()) != Rboolean::TRUE && base_operators(ops, frame) }
}

// Native exports can live in a locked package namespace. Checking the
// operators there only requires inspecting the chain of bindings.
fn base_operators(ops: &[Symbol], frame: &Environment) -> bool {
    // The frame roots its entire parent chain. Inspect bindings without
    // allocating an extendr handle for every environment on the search path.
    unsafe {
        let mut env = frame.get();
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

// Distinct output passes can require a private copy of an input that
// a later pass overwrites. Above the stream budget, use the separate
// native loops before allocating any of the combined output buffers.
pub fn prefer_fusion(program: &Program, frame: &Environment) -> bool {
    let Some((sym, role)) = program
        .vars
        .iter()
        .zip(&program.roles)
        .find(|(_, r)| **r & SEQUENCE_INPUT != 0)
    else {
        return false;
    };
    let Some((slot, _)) = prepare_slot(frame, sym, role & VECTOR, None, false, false) else {
        return false;
    };
    let count = if role & VECTOR != 0 {
        f64::from(slot.len)
    } else {
        slot.scalar
    };
    count <= crate::jit::HOST.stream as f64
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
    let (n, INTEGER | DOUBLE) = literal(index)? else {
        return None;
    };
    let x = direct_value(&name, env, Some(frame))?;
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
    direct_value(&name, env, Some(frame))
}

// Match lexical lookup without crossing an active or unforced binding.
// Stop before a frame in which the loop could change the binding.
pub(crate) fn direct_value(
    name: &Symbol,
    mut scope: Environment,
    stop: Option<&Environment>,
) -> Option<Robj> {
    // R resolves ..1 and similar references through the caller's dots.
    if name.as_str().starts_with("..") {
        return None;
    }
    while unsafe { scope.get() != ffi::R_EmptyEnv && stop.is_none_or(|e| scope.get() != e.get()) } {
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

// A failed layout check can still leave ordinary numerical data for R.
// Request a type check only for inputs whose type is unsupported or unknown.
pub enum Inputs {
    Valid,
    Unknown(Robj),
    Invalid(Robj),
}

impl Inputs {
    pub fn fallback(self, original: impl FnOnce() -> Robj) -> Robj {
        match self {
            Self::Valid => original(),
            Self::Unknown(names) | Self::Invalid(names) => names,
        }
    }
}

// An ordinary R function can forward the same input through several
// calls. Follow names to an available value without evaluating R code.
fn supplied_value(sym: &Symbol, frame: &Environment) -> Option<Robj> {
    let mut name = sym.clone();
    let mut scope = frame.clone();
    for _ in 0..64 {
        if let Some(x) = peek(&name, &scope) {
            return Some(x);
        }
        let expr = unsafe { Robj::from_sexp(R_DelayedBindingExpression(name.get(), scope.get())) };
        let env = unsafe { Robj::from_sexp(R_DelayedBindingEnvironment(name.get(), scope.get())) };
        name = expr.as_symbol()?;
        scope = env.as_environment()?;
        // A default referring to another formal reads the function's
        // current value, including any assignment before the first use.
        if unsafe { scope.get() == frame.get() } {
            break;
        }
        if binding(&name, &scope) != DELAYED {
            break;
        }
    }
    None
}

// Inspect a supplied value without committing the argument read. In
// particular, an earlier calculation can still change a later argument.
pub fn invalid_input(sym: &Symbol, frame: &Environment) -> Option<bool> {
    let x = match binding(sym, frame) {
        VALUE | FORCED => value(sym, frame),
        DELAYED => supplied_value(sym, frame)?,
        UNBOUND => direct_value(sym, frame.clone(), None)?,
        _ => return None,
    };
    let dim = unsafe { ffi::Rf_getAttrib(x.get(), ffi::R_DimSymbol) };
    Some(
        kind(&x).is_none()
            || x.is_object()
            || x.is_s4()
            || unsafe { dim != ffi::R_NilValue && ffi::Rf_xlength(dim) != 2 },
    )
}

pub fn check_inputs(program: &Program, frame: &Environment) -> Inputs {
    let mut checked = 0u64;
    let mut unknown = false;
    for (i, (sym, &role)) in program.vars.iter().zip(&program.roles).enumerate() {
        if program.possible_inputs & (1 << i) == 0 || role & CALLABLE != 0 {
            continue;
        }
        // A whole-variable assignment can initialize a local or argument
        // before its first read. An indexed store needs the existing buffer.
        let state = binding(sym, frame);
        let replaceable = role & (WRITE | VECTOR) == WRITE;
        let invalid = if replaceable && state == UNBOUND {
            None
        } else {
            invalid_input(sym, frame)
        };
        if invalid == Some(true) && program.required_inputs & (1 << i) != 0 {
            let mut name: Robj = sym.as_str().into();
            let _ = name.set_attrib("invalid", true);
            return Inputs::Invalid(name);
        }
        if replaceable || invalid.is_some() || state == DELAYED {
            checked |= 1 << i;
            unknown |= invalid != Some(false);
        }
    }
    if !unknown {
        return Inputs::Valid;
    }
    let names: Vec<_> = program
        .vars
        .iter()
        .enumerate()
        .filter(|(i, _)| checked & (1 << i) != 0)
        .map(|(_, sym)| sym.as_str())
        .collect();
    Inputs::Unknown(names.into())
}

// Checked inputs are promises even after a read. Only an assignment in
// the original loop creates a value binding in the private environment.
pub fn loop_assignments(program: &Program, frame: &Environment) -> Vec<String> {
    program
        .vars
        .iter()
        .filter(|sym| binding(sym, frame) == VALUE)
        .map(|sym| sym.as_str().to_owned())
        .collect()
}

pub fn literal(x: &Robj) -> Option<(f64, i32)> {
    numeric_constant(x).filter(|(value, _)| !value.is_nan())
}

// Missing constants are valid numerical syntax. Retain their storage type
// for planning, and let R evaluate the original expression with its exact NA.
pub fn numeric_constant(x: &Robj) -> Option<(f64, i32)> {
    let k = plain_kind(x)?;
    if x.len() != 1 || unsafe { R_getAttribCount(x.get()) } != 0 {
        return None;
    }
    let v = match k {
        DOUBLE => x.as_real(),
        INTEGER => x.as_integer().map(f64::from),
        _ => x.as_bool().map(f64::from),
    };
    Some((v.unwrap_or(f64::NAN), k))
}

fn prepare_slot(
    frame: &Environment,
    sym: &Symbol,
    role: u8,
    sequence_len: Option<f64>,
    allow_reuse: bool,
    reads_dimension: bool,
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
    let (_, dim) = slot.describe(&x)?;
    // nrow() and ncol() can return a named integer. The scalar IR
    // carries only its value, whereas length() ignores these names.
    if reads_dimension && dim.is_some() {
        return None;
    }
    if role & WRITE == 0 {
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
    // A successful complete fill initializes every element before commit.
    // If any guard fails, the private buffer is discarded without being read.
    slot.fills = role & FILLS != 0
        && (role & SEQUENCE_INPUT != 0 || sequence_len == Some(f64::from(slot.len)));
    Some((slot, x))
}

// Compare whole blocks so the compiler can use wide loads. Reject a
// nonzero prefix without scanning the rest of a populated vector.
fn all_zero(bytes: &[u8]) -> bool {
    let (blocks, tail) = bytes.as_chunks::<128>();
    blocks.iter().all(|block| *block == [0; 128]) && tail.iter().all(|&b| b == 0)
}

impl Shape {
    fn allocate(self, storage: ffi::SEXPTYPE, dim: Option<Robj>) -> Option<Robj> {
        let Self::Matrix { rows, cols } = self else {
            return Some(Robj::alloc_vector(storage, self.len() as usize));
        };
        // Allocate ordinary matrices with their validated shape in one
        // call. A copied dimension vector can itself have attributes.
        if let Some(dim) = dim {
            let mut copy = Robj::alloc_vector(storage, self.len() as usize);
            copy.set_attrib(dim_symbol(), dim).ok()?;
            return Some(copy);
        }
        Some(unsafe { Robj::from_sexp(ffi::Rf_allocMatrix(storage, rows, cols)) })
    }
}

impl Slot {
    // Only plain numeric storage with optional two-dimensional extents can
    // be borrowed. All products and subsequent offsets must fit R's int.
    fn describe(&mut self, x: &Robj) -> Option<(Shape, Option<Robj>)> {
        self.kind = plain_kind(x)?;
        self.len = i32::try_from(x.len()).ok()?;
        match unsafe { R_getAttribCount(x.get()) } {
            0 if self.len == 1 => Some((Shape::Scalar, None)),
            0 => Some((Shape::Vector(self.len), None)),
            1 => {
                // The input roots the dimension pair. Only an annotated
                // pair needs a separate handle to preserve its attributes.
                let (rows, cols, annotated) = unsafe {
                    let dim = ffi::Rf_getAttrib(x.get(), ffi::R_DimSymbol);
                    if ffi::TYPEOF(dim) != ffi::SEXPTYPE::INTSXP || ffi::Rf_xlength(dim) != 2 {
                        return None;
                    }
                    let annotated = (R_getAttribCount(dim) != 0).then(|| Robj::from_sexp(dim));
                    (
                        ffi::INTEGER_ELT(dim, 0),
                        ffi::INTEGER_ELT(dim, 1),
                        annotated,
                    )
                };
                if rows < 0 || cols < 0 || rows.checked_mul(cols)? != self.len {
                    return None;
                }
                self.matrix = 1;
                self.rows = rows;
                self.cols = cols;
                Some((Shape::Matrix { rows, cols }, annotated))
            }
            _ => None,
        }
    }

    fn storage(&self) -> ffi::SEXPTYPE {
        match self.kind {
            DOUBLE => ffi::SEXPTYPE::REALSXP,
            INTEGER => ffi::SEXPTYPE::INTSXP,
            _ => ffi::SEXPTYPE::LGLSXP,
        }
    }

    // A skipped widening store can leave a narrower R result even after
    // other writes have changed the contents.
    fn buffer_result(&self, x: Robj) -> Robj {
        let storage = self.storage();
        if x.sexptype() == storage {
            x
        } else {
            x.coerce_vector(storage)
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
            // A direct loop counter can carry an NA from a widened
            // buffer whose executed stores kept its narrower R type.
            INTEGER if self.scalar.is_nan() => Rint::na().into(),
            INTEGER => (self.scalar as i32).into(),
            LOGICAL if self.scalar.is_nan() || self.scalar == i32::MIN as f64 => Rbool::na().into(),
            _ => (self.scalar != 0.).into(),
        }
    }
}

pub struct Invocation {
    pub slots: Vec<Slot>,
    pub layout: Option<Layout>,
    pub inlined: Option<Rc<Program>>,
    roots: Vec<Robj>,
}

impl Invocation {
    pub fn prepare(program: &Program, frame: &Environment) -> Result<Self, Inputs> {
        // Check the closure before allocating any private output buffers.
        let inlined = if let Some(site) = &program.helper {
            let mut delayed = 0u64;
            for (i, sym) in program.vars.iter().enumerate() {
                // The sequence always forces its own input.
                if program.roles[i] & SEQUENCE_INPUT == 0 && binding(sym, frame) == DELAYED {
                    delayed |= 1 << i;
                }
            }
            // An ordinary callback must receive its original argument syntax.
            Some(site.prepare(program, frame, delayed).ok_or(Inputs::Valid)?)
        } else {
            None
        };
        let mut slots = Vec::with_capacity(program.vars.len());
        let mut roots = Vec::with_capacity(program.vars.len());
        // Calls into R can expose a partly written binding. Keep their
        // outputs private until the invocation has completed.
        let allow_reuse = program.rmath.is_none() && program.users.is_empty();
        let mut sequence_len = None;
        for (sym, &role) in program.vars.iter().zip(&program.roles) {
            let reads_dimension = program.dimension_reads & (1 << slots.len()) != 0;
            let (slot, root) =
                prepare_slot(frame, sym, role, sequence_len, allow_reuse, reads_dimension)
                    .ok_or_else(|| check_inputs(program, frame))?;
            if role & SEQUENCE_INPUT != 0 {
                sequence_len = Some(if role & VECTOR != 0 {
                    f64::from(slot.len)
                } else {
                    slot.scalar
                });
            }
            slots.push(slot);
            roots.push(root);
        }
        Ok(Self {
            slots,
            layout: None,
            roots,
            inlined,
        })
    }

    // Choose the physical width after the cache lookup, before exposing
    // pointers to the JIT. A promoted buffer always has private storage.
    pub fn prepare_outputs(
        &mut self,
        program: &Program,
        storage: &[crate::ir::types::Storage],
    ) -> Option<()> {
        for s in storage {
            let slot = &mut self.slots[s.id];
            slot.kind = s.kind;
            slot.reused_zero = false;
        }
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if program.roles[i] & (VECTOR | WRITE) != VECTOR | WRITE || slot.reused_zero {
                continue;
            }
            let x = &self.roots[i];
            let storage = slot.storage();
            // R can coerce a compact integer sequence to another ALTREP
            // whose summary methods still use the original sequence bounds.
            // Only ordinary private buffers may become kernel destinations.
            let converted =
                (!slot.fills && x.sexptype() != storage).then(|| x.coerce_vector(storage));
            let copy = match converted {
                Some(value) if !value.is_altrep() && !x.is_altrep() => value,
                other => {
                    let source = other.as_ref().unwrap_or(x);
                    let shape = if slot.matrix == 0 {
                        Shape::Vector(slot.len)
                    } else {
                        Shape::Matrix {
                            rows: slot.rows,
                            cols: slot.cols,
                        }
                    };
                    let dim = if slot.matrix == 0 {
                        None
                    } else {
                        x.get_attrib(dim_symbol())
                            .filter(|d| unsafe { R_getAttribCount(d.get()) } != 0)
                    };
                    let copy = shape.allocate(storage, dim)?;
                    if !slot.fills && slot.len > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                ffi::DATAPTR_RO(source.get()).cast::<u8>(),
                                slot.writable_data(&copy).cast::<u8>(),
                                slot.byte_len(),
                            );
                        }
                    }
                    copy
                }
            };
            slot.data = slot.writable_data(&copy);
            self.roots[i] = copy;
        }
        Some(())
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
                force(sym, frame);
            }
        }
        for (i, (slot, root)) in self.slots.iter().zip(self.roots).enumerate() {
            if slot.dirty == 0 {
                continue;
            }
            let result = if slot.dirty == crate::NULL_INDEX {
                ().into()
            } else if program.roles[i] & VECTOR != 0 {
                slot.buffer_result(root)
            } else {
                slot.result()
            };
            // Both the interned symbol and the value remain rooted for
            // the entire assignment on R's calling thread.
            unsafe { ffi::Rf_defineVar(program.vars[i].get(), result.get(), frame.get()) };
        }
    }
}

// Resolve the current helper without forcing unused arguments or running
// active bindings. Commit forces a direct promise only when the call ran.
pub fn helper_function(sym: &Symbol, frame: &Environment, program: &Program) -> Option<Function> {
    let mut env = frame.clone();
    while unsafe { env.get() != ffi::R_EmptyEnv } {
        match binding(sym, &env) {
            VALUE | FORCED => return value(sym, &env).as_function(),
            DELAYED if unsafe { env.get() == frame.get() } => {
                return function_argument(sym, frame, Some(program))?.as_function();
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
