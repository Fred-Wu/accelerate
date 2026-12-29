//! Resolve the current helper. Explicitly accelerated helpers carry a scalar
//! plan. Other eligible closures receive their scalar arguments in R.
//! We can omit the caller's intermediate bindings only when the helper
//! cannot inspect promises, reach outside its arguments, or cause effects.
use super::{DOUBLE, LOGICAL, functions, ir::Expr, runtime};
use crate::syntax::Program;
use extendr_api::prelude::*;
use extendr_ffi::SEXP;
use std::rc::Rc;

pub enum Target {
    R(Robj, i32),
    Inline(Rc<Program>),
}

#[allow(improper_ctypes)]
unsafe extern "C" {
    fn Rf_allocLang(n: i32) -> SEXP;
    fn SETCAR(cell: SEXP, value: SEXP) -> SEXP;
    fn R_ClosureExpr(fun: SEXP) -> SEXP;
}

// Helpers that produce a literal or pass through an input can participate
// in an eager arithmetic region. The helper itself still runs in R.
pub fn plain_result(fun: &Function, call: &Language, frame: &Environment) -> Option<bool> {
    if fun.is_object() {
        return None;
    }
    let formals = fun.formals()?;
    if formals.len() + 1 != call.len()
        || formals.names().any(|name| name == "...")
        || call
            .iter()
            .skip(1)
            .any(|(name, arg)| !name.is_empty() || arg.is_missing_arg())
    {
        return None;
    }
    let mut result = unsafe { Robj::from_sexp(R_ClosureExpr(fun.get())) };
    if let Some(block) = result.as_language() {
        let env = fun.environment()?;
        let mut statements = block.values();
        let brace = statements.next()?.as_symbol()?;
        if brace.as_str() != "{" || !runtime::unmasked(&[brace], &env) {
            return None;
        }
        let mut tail = statements.next()?;
        for next in statements {
            plain_write(&tail.as_language()?, &env, &formals, frame)?;
            tail = next;
        }
        result = tail;
    }
    if let Some(param) = result.as_symbol() {
        return Some(formals.names().any(|name| name == param.as_str()));
    }
    Some(runtime::literal(&result).is_some())
}

// A helper can replace a later operand after we inspected it. Allow only
// writes of plain data, with no further calls hidden in the target or value.
fn plain_write(
    call: &Language,
    env: &Environment,
    formals: &Pairlist,
    frame: &Environment,
) -> Option<()> {
    let mut parts = call.iter();
    let op = parts.next()?.1.as_symbol()?;
    let (key, target) = parts.next()?;
    let (tag, rhs) = parts.next()?;
    if !key.is_empty() || !tag.is_empty() || !runtime::unmasked(std::slice::from_ref(&op), env) {
        return None;
    }
    // Writing to an active binding can execute arbitrary R code.
    match op.as_str() {
        "<<-" if target.is_symbol() && runtime::plain_operand(&target, env) => (),
        "assign" if target.is_string() && !target.is_altrep() => {
            let key = target.as_str()?;
            if key.is_empty() || !runtime::simple_read(&Symbol::from_string(key), frame) {
                return None;
            }
            let (name, dest) = parts.next()?;
            let dest = dest.as_language()?;
            let parent = dest.values().next()?.as_symbol()?;
            if name != "envir"
                || dest.len() != 1
                || parent.as_str() != "parent.frame"
                || !runtime::unmasked(&[parent], env)
            {
                return None;
            }
        }
        _ => return None,
    }
    if parts.next().is_some() {
        return None;
    }
    if runtime::literal(&rhs).is_some() {
        return Some(());
    }
    let mut args = rhs.as_language()?.values();
    let op = args.next()?.as_symbol()?;
    if !matches!(op.as_str(), "c" | "+" | "-" | ":") || !runtime::unmasked(&[op], env) {
        return None;
    }
    args.all(|arg| {
        runtime::literal(&arg).is_some()
            || (arg.is_string() && !arg.is_object() && !arg.is_s4() && !arg.is_altrep())
            || arg.as_symbol().is_some_and(|sym| {
                formals.names().any(|s| s == sym.as_str()) || runtime::plain_operand(&arg, env)
            })
    })
    .then_some(())
}

pub struct Site {
    pub id: usize,
    pub allow_r: bool,
    inputs: Vec<u64>,
    registry: Environment,
}

impl Site {
    pub fn new(id: usize, args: &[Expr], registry: &Environment) -> Self {
        Self {
            id,
            allow_r: false,
            inputs: args.iter().map(Expr::bindings).collect(),
            registry: registry.clone(),
        }
    }

    pub fn prepare(&self, name: &Symbol, frame: &Environment, delayed: u64) -> Option<Target> {
        let fun = runtime::callback_function(name, frame)?;
        if fun.sexptype() != extendr_ffi::SEXPTYPE::CLOSXP {
            return None;
        }
        // Rstr equality compares interned R strings without interpreting
        // arbitrary class names as UTF-8. Only our own function class can
        // proceed to the dispatcher and plan checks below.
        if fun.is_object() {
            if !fun.is_s4() {
                return None;
            }
            let class = fun.as_robj().get_attrib("class")?;
            let package = class.get_attrib("package")?;
            let expected = Rstr::from("accelerate");
            for attr in [class, package] {
                let names = Strings::try_from(attr).ok()?;
                if names.len() != 1 || names.elt(0) != expected {
                    return None;
                }
            }
        }
        let formals = fun.formals()?;
        if formals.len() != self.inputs.len() {
            return None;
        }
        let mut check = Check {
            registry: &self.registry,
            env: fun.environment()?,
            locals: Vec::new(),
            required: Vec::new(),
            ops: Vec::new(),
            nodes: 0,
        };
        for ((key, _), inputs) in formals.iter().zip(&self.inputs) {
            if key.is_empty() || key.starts_with("..") {
                return None;
            }
            let sym = Symbol::from_string(key);
            if inputs & delayed != 0 {
                check.required.push(sym.clone());
            }
            check.locals.push(sym);
        }
        let body = unsafe { Robj::from_sexp(R_ClosureExpr(fun.get())) };
        // Check the embedded dispatcher, formals and the helper's own
        // lexical environment before reusing its numerical program.
        if let Some(call) = body.as_language()
            && let mut parts = call.iter().map(|(_, value)| value)
            && let Some(head) = parts.next()
            && head.is_function()
        {
            let ptr = parts.next()?;
            let plan = crate::get_plan(&ptr)?;
            let program = &plan.program;
            let scalar = program.scalar.as_ref()?;
            let original = parts.next()?;
            // Only functions with assignments carry an extra argument for
            // array calls. Inlining checks reads in the original scalar body.
            if scalar.has_flag_input
                || parts.next().is_some() != scalar.has_assignments
                || parts.next().is_some()
                || unsafe { scalar.dispatch.get() != head.get() }
                || scalar.arity != self.inputs.len()
                || program.vars[..scalar.arity] != check.locals
                || !runtime::eligible(program, &check.env)
            {
                return None;
            }
            if !check.required.is_empty() {
                check.result(&original)?;
                if !check.required.is_empty() {
                    return None;
                }
            }
            return Some(Target::Inline(program.clone()));
        }
        if fun.is_object() || !self.allow_r {
            return None;
        }
        let kind = check.result(&body)?;
        if !check.required.is_empty() || !runtime::unmasked(&check.ops, &check.env) {
            return None;
        }
        // Each invocation owns the call and its argument cells. The first
        // cell contains the original closure, including its environment.
        unsafe {
            let call = Robj::from_sexp(Rf_allocLang(self.inputs.len() as i32 + 1));
            SETCAR(call.get(), fun.get());
            Some(Target::R(call, kind))
        }
    }
}

struct Check<'a> {
    registry: &'a Environment,
    env: Environment,
    locals: Vec<Symbol>,
    // An argument using an unforced input needs an unconditional read
    // before reassignment. Otherwise evaluation must stay lazy in R.
    required: Vec<Symbol>,
    ops: Vec<Symbol>,
    nodes: usize,
}

impl Check<'_> {
    fn parts(&mut self, expr: &Robj, depth: usize) -> Option<(Symbol, Vec<Robj>)> {
        if depth > 64 {
            return None;
        }
        let mut iter = expr.as_language()?.iter();
        let op = iter.next()?.1.as_symbol()?;
        let mut args = Vec::new();
        for (tag, arg) in iter {
            self.nodes += 1;
            if self.nodes > 512 || !tag.is_empty() || arg.is_missing_arg() {
                return None;
            }
            args.push(arg);
        }
        Some((op, args))
    }

    fn result(&mut self, expr: &Robj) -> Option<i32> {
        if let Some(call) = expr.as_language()
            && let Some(op) = call.iter().next()?.1.as_symbol()
            && op.as_str() == "{"
        {
            let (_, args) = self.parts(expr, 0)?;
            self.ops.push(op);
            let (last, statements) = args.split_last()?;
            for stmt in statements {
                self.statement(stmt, 1)?;
            }
            self.scalar(last, 1, true)
        } else {
            self.scalar(expr, 0, true)
        }
    }

    // A branch may update a scalar, but cannot introduce a binding that
    // would otherwise be looked up in the helper's enclosing environment.
    fn statement(&mut self, expr: &Robj, depth: usize) -> Option<()> {
        let (op, args) = self.parts(expr, depth)?;
        self.ops.push(op.clone());
        match (op.as_str(), args.as_slice()) {
            ("<-" | "=", [lhs, rhs]) => {
                let name = lhs.as_symbol()?;
                if name.as_str().starts_with("..")
                    || self.scalar(rhs, depth + 1, depth == 1)? != DOUBLE
                    || self.required.contains(&name)
                {
                    return None;
                }
                if !self.locals.contains(&name) {
                    self.locals.push(name);
                }
            }
            ("if", [test, yes] | [test, yes, _]) => {
                self.scalar(test, depth + 1, depth == 1)?;
                let n = self.locals.len();
                self.statement(yes, depth + 1)?;
                self.locals.truncate(n);
                if let Some(no) = args.get(2) {
                    self.statement(no, depth + 1)?;
                    self.locals.truncate(n);
                }
            }
            ("{", stmts) => {
                for stmt in stmts {
                    self.statement(stmt, depth + 1)?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn scalar(&mut self, expr: &Robj, depth: usize, eager: bool) -> Option<i32> {
        if let Some(sym) = expr.as_symbol() {
            if eager {
                self.required.retain(|arg| *arg != sym);
            }
            return self.locals.contains(&sym).then_some(DOUBLE);
        }
        if !expr.is_language() {
            return (runtime::literal(expr)?.1 == DOUBLE).then_some(DOUBLE);
        }
        let (op, args) = self.parts(expr, depth)?;
        let kind = match (op.as_str(), args.len()) {
            ("(", 1) => {
                self.ops.push(op);
                return self.scalar(&args[0], depth + 1, eager);
            }
            ("+" | "-", 1 | 2) | ("*" | "/" | "min" | "max", 2) => DOUBLE,
            ("<" | ">" | "<=" | ">=" | "==" | "!=" | "&&" | "||", 2) => LOGICAL,
            _ => {
                // Reuse the package's scalar catalogue only to recognise
                // pure base/stats calls. R evaluates the actual expressions.
                let mut f = functions::resolve(functions::lookup(expr, self.registry)?)?;
                let matched = f.arguments(expr)?;
                if f.target.draw_kind.is_some() || f.has_flag_input(&matched) {
                    return None;
                }
                match f.binding {
                    functions::Binding::User(_) => return None,
                    functions::Binding::Stats => {
                        if !runtime::stats_binding(&op, false, &self.env) {
                            return None;
                        }
                    }
                    functions::Binding::Base => self.ops.push(op),
                }
                for arg in &args {
                    if self.scalar(arg, depth + 1, false)? != DOUBLE {
                        return None;
                    }
                }
                return Some(DOUBLE);
            }
        };
        let logical = matches!(op.as_str(), "&&" | "||");
        self.ops.push(op);
        for (i, arg) in args.iter().enumerate() {
            if self.scalar(arg, depth + 1, eager && (i == 0 || !logical))? != DOUBLE && !logical {
                return None;
            }
        }
        Some(kind)
    }
}
