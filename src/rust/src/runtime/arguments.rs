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
    for &id in &program.scalar.as_ref()?.initial_inputs {
        let name = &program.vars[id];
        match binding(name, frame) {
            DELAYED if peek(name, frame).is_none() => {
                let expr =
                    unsafe { Robj::from_sexp(R_DelayedBindingExpression(name.get(), frame.get())) };
                let env = unsafe {
                    Robj::from_sexp(R_DelayedBindingEnvironment(name.get(), frame.get()))
                }
                .as_environment()?;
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
