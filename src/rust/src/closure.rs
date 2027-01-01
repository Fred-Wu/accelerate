//! Check R closure identity and the dispatcher of explicitly accelerated functions.
use super::{
    ir::{Expr, Stmt},
    runtime,
    syntax::Program,
};
use extendr_api::prelude::*;
use extendr_ffi::SEXP;
use std::rc::Rc;

#[allow(improper_ctypes)]
unsafe extern "C" {
    fn R_ClosureExpr(fun: SEXP) -> SEXP;
}

pub struct Site {
    id: usize,
    inputs: Vec<u64>,
}

impl Site {
    pub fn new(id: usize, args: &[Expr]) -> Self {
        Self {
            id,
            inputs: args.iter().map(Expr::bindings).collect(),
        }
    }

    pub fn prepare(
        &self,
        caller: &Program,
        frame: &Environment,
        delayed: u64,
    ) -> Option<Rc<Program>> {
        let fun = runtime::helper_function(&caller.vars[self.id], frame, caller)?;
        let (formals, body) = definition(&fun)?;
        let program = accelerated(&formals, &body)?;
        if program.missing_constant
            || formals.len() != self.inputs.len()
            || !runtime::eligible(&program, &fun.environment()?, Some((caller, frame)))
        {
            return None;
        }
        // An inlined call computes its inputs eagerly. Preserve a lazy
        // argument when a branch or reassignment might skip its first read.
        for (i, inputs) in self.inputs.iter().enumerate() {
            if delayed & inputs != 0 && !reads(&program.body, i) {
                return None;
            }
        }
        Some(program)
    }
}

pub(crate) fn definition(fun: &Function) -> Option<(Pairlist, Robj)> {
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
    let body = unsafe { Robj::from_sexp(R_ClosureExpr(fun.get())) };
    Some((formals, body))
}

pub(crate) fn accelerated(formals: &Pairlist, body: &Robj) -> Option<Rc<Program>> {
    let call = body.as_language()?;
    let mut parts = call.values();
    let head = parts.next()?;
    if !head.is_function() {
        return None;
    }
    let ptr = parts.next()?;
    let program = &crate::get_plan(&ptr)?.program;
    let scalar = program.scalar.as_ref()?;
    if unsafe { scalar.dispatch.get() != head.get() }
        || call.len() != 3 + usize::from(scalar.has_assignments)
        || scalar.arity != formals.len()
        || !formals
            .names()
            .eq(program.vars[..scalar.arity].iter().map(Symbol::as_str))
    {
        return None;
    }
    Some(program.clone())
}

// Only unconditional reads before the first possible write count. A
// conditional read can safely stay lazy by leaving the loop to R.
fn reads(stmt: &Stmt, id: usize) -> bool {
    fn eager(x: &Expr, id: usize) -> bool {
        match x {
            Expr::Scalar(i) | Expr::Size(_, i) => *i == id,
            Expr::Unary(_, x) | Expr::Temporary(_, x) => eager(x, id),
            Expr::Binary(op, a, b) => eager(a, id) || (!op.lazy() && eager(b, id)),
            Expr::Call(_, args) => args.iter().any(|x| eager(x, id)),
            _ => false,
        }
    }
    match stmt {
        Stmt::Block(body) => {
            for s in body {
                if reads(s, id) {
                    return true;
                }
                if crate::ir::Effects::inspect(std::slice::from_ref(s)).writes(id) {
                    break;
                }
            }
            false
        }
        Stmt::Set(_, _, x) | Stmt::Output(x) | Stmt::If(x, ..) => eager(x, id),
        _ => false,
    }
}
