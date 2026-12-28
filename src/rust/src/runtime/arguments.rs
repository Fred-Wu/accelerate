//! Let R construct an input such as matrix(1:6, 2) at its first required
//! read. Arbitrary argument code could change an operator that R has
//! already looked up, so leave those calls in their original context.
use super::{
    DELAYED, FORCED, Program, R_DelayedBindingEnvironment, R_DelayedBindingExpression, UNBOUND,
    VALUE, binding, direct_value, peek, plain_kind, unmasked, value,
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

// Leave the whole call intact when an input can dispatch a method. Do
// not force promises or active bindings just to choose the execution path.
pub fn plain_operand(arg: &Robj, frame: &Environment) -> bool {
    if let Some(call) = arg.as_language() {
        return plain_call(&call, frame).unwrap_or(false);
    }
    let Some(ref name) = arg.as_symbol() else {
        return false;
    };
    match binding(name, frame) {
        VALUE | FORCED => plain_data(value(name, frame)),
        UNBOUND => frame
            .parent()
            .and_then(|env| direct_value(name, env, frame))
            .is_some_and(plain_data),
        DELAYED => {
            if let Some(x) = peek(name, frame) {
                return plain_data(x);
            }
            let expr =
                unsafe { Robj::from_sexp(R_DelayedBindingExpression(name.get(), frame.get())) };
            if !expr.is_language() {
                return plain_data(expr);
            }
            let env =
                unsafe { Robj::from_sexp(R_DelayedBindingEnvironment(name.get(), frame.get())) };
            env.as_environment()
                .is_some_and(|e| constructor(&expr, &e, frame, 0))
        }
        _ => false,
    }
}

// Keep the implicit classes in sync with operand_checks() in R/partial.R.
fn plain_data(x: Robj) -> bool {
    plain_kind(&x).is_some() || (x.is_string() && !x.is_object() && !x.is_s4() && !x.is_altrep())
}

// A method can observe its entire call, including nested operands.
// Keep opaque calls in R before any argument has been evaluated.
fn plain_call(call: &Language, frame: &Environment) -> Option<bool> {
    let mut parts = call.values();
    let head = parts.next()?;
    let (op, package) = if let Some(op) = head.as_symbol() {
        (op, None)
    } else {
        let mut path = head.as_language()?.values();
        if path.next()?.as_symbol()?.as_str() != "::" {
            return None;
        }
        let package = path.next()?.as_symbol()?;
        (path.next()?.as_symbol()?, Some(package))
    };
    let qualified = package.as_ref().map(Symbol::as_str);
    if op.as_str() == "median" && matches!(qualified, None | Some("stats")) {
        return Some(
            super::stats_binding(&op, qualified.is_some(), frame)
                && super::stats_binding(&Symbol::from_string("median.default"), false, frame),
        );
    }
    if matches!(op.as_str(), "$" | "[[") && qualified.is_none() {
        if !unmasked(std::slice::from_ref(&op), frame) {
            return None;
        }
        let name = parts.next()?.as_symbol()?;
        let field = parts.next()?;
        let value = match binding(&name, frame) {
            VALUE | FORCED => value(&name, frame),
            DELAYED => peek(&name, frame).or_else(|| {
                let x =
                    unsafe { Robj::from_sexp(R_DelayedBindingExpression(name.get(), frame.get())) };
                x.is_list().then_some(x)
            })?,
            _ => return None,
        };
        if value.is_altrep() || value.is_object() || value.is_s4() || parts.next().is_some() {
            return None;
        }
        let list = value.as_list()?;
        let item = if let Some((index, _)) = super::literal(&field) {
            list.elt((index as usize).checked_sub(1)?).ok()?
        } else if op.as_str() == "$" {
            let key = field.as_symbol()?;
            list.iter().find(|(k, _)| *k == key.as_str())?.1
        } else {
            return None;
        };
        return Some(plain_data(item));
    }
    if qualified.is_some() {
        return None;
    }
    let fun = super::callback_function(&op, frame)?;
    crate::closure::plain_result(&fun, call, frame)
}

// Inspect only the syntax and existing data. R supplies the actual values,
// including any dimensions, coercion, argument matching and diagnostics.
fn constructor(expr: &Robj, env: &Environment, frame: &Environment, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(call) = expr.as_language() else {
        if let Some(name) = expr.as_symbol() {
            return direct_value(&name, env.clone(), frame)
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
