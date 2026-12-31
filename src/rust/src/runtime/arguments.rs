//! Let R construct an input such as matrix(1:6, 2) at its first required
//! read. Arbitrary argument code could change an operator that R has
//! already looked up, so leave those calls in their original context.
use super::{
    DELAYED, FORCED, Program, R_DelayedBindingEnvironment, R_DelayedBindingExpression, VALUE,
    binding, direct_value, peek, plain_kind, unmasked,
};
use extendr_api::prelude::*;

pub fn function_promise(program: &Program, frame: &Environment) -> Option<Symbol> {
    let mut first = None;
    let scalar = program.scalar.as_ref()?;
    for &id in &scalar.initial_inputs {
        let name = &program.vars[id];
        match binding(name, frame) {
            DELAYED if peek(name, frame).is_none() => {
                let expr =
                    unsafe { Robj::from_sexp(R_DelayedBindingExpression(name.get(), frame.get())) };
                let env = unsafe {
                    Robj::from_sexp(R_DelayedBindingEnvironment(name.get(), frame.get()))
                }
                .as_environment()?;
                // A warning handler could replace a function or an operator
                // inside it after R has already resolved the original call.
                // Only materialise simple numeric literals across a call.
                if !scalar.calls.is_empty() || !program.users.is_empty() {
                    return literal_vector(&expr, &env).then(|| name.clone());
                }
                // A constructor can warn. Commit earlier reads before a
                // calling handler can change the bindings they refer to.
                return constructor(&expr, &env, frame, 0).then(|| first.unwrap_or(name).clone());
            }
            DELAYED => {
                first.get_or_insert(name);
            }
            VALUE | FORCED => (),
            _ => return None,
        }
    }
    None
}

fn literal_vector(expr: &Robj, env: &Environment) -> bool {
    let Some(call) = expr.as_language() else {
        return false;
    };
    let mut parts = call.iter();
    let Some(op) = parts.next().and_then(|(_, x)| x.as_symbol()) else {
        return false;
    };
    matches!(op.as_str(), "c" | ":")
        && unmasked(&[op], env)
        && parts.all(|(tag, x)| tag.is_empty() && super::literal(&x).is_some())
}

// Inspect only the syntax and existing data. R supplies the actual values,
// including any dimensions, coercion, argument matching and diagnostics.
fn constructor(expr: &Robj, env: &Environment, frame: &Environment, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(call) = expr.as_language() else {
        if let Some(name) = expr.as_symbol() {
            return direct_value(&name, env.clone(), Some(frame))
                .is_some_and(|x| plain_kind(&x).is_some());
        }
        return plain_kind(expr).is_some();
    };
    let mut parts = call.iter();
    let Some(op) = parts.next().and_then(|(_, op)| op.as_symbol()) else {
        return false;
    };
    matches!(
        op.as_str(),
        "c" | ":"
            | "matrix"
            | "numeric"
            | "integer"
            | "logical"
            | "double"
            | "seq_len"
            | "rep"
            | "-"
            | "+"
    ) && unmasked(&[op], env)
        && parts.all(|(_, x)| constructor(&x, env, frame, depth + 1))
}
