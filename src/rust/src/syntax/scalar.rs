//! A scalar function has its own argument slots, locals and one private
//! output slot. Both standalone calls and inlined calls use this same IR.
use super::{CALLABLE, Expr, INDEX, Parser, Program, SCALAR, Stmt, VECTOR, WRITE, inline};
use extendr_api::prelude::*;

pub struct Scalar {
    pub calls: Vec<inline::Call>,
    pub(super) nodes: usize,
    pub arity: usize,
    pub has_assignments: bool,
    // Whole functions retain their dispatcher for inlining. An expression
    // evaluated in a continuing R frame has no function dispatcher.
    pub dispatch: Robj,
    pub initial_inputs: Vec<usize>,
}

pub fn parse_scalar(
    body: &Robj,
    params: &List,
    registry: &Environment,
    dispatch: Robj,
    scope: Environment,
) -> Option<Program> {
    let mut parser = Parser::new(registry, false);
    parser.scope = Some(scope);
    let arity = params.len();
    if arity == 0 || arity > 64 {
        return None;
    }
    for (i, sym) in params.values().enumerate() {
        if parser.var(&sym, SCALAR)? != i {
            return None;
        }
    }
    parser.formals = arity;
    let body = parser.tail(body, 0)?;
    // Element-wise expressions share this scalar body. Explicit subscripts,
    // mutations of measured inputs and effects require the original context.
    if parser.rmath.as_ref().is_some_and(|math| math.draws)
        || parser
            .ops
            .iter()
            .any(|op| matches!(op.as_str(), "for" | "while" | "repeat" | "break" | "next"))
        || parser.roles.iter().enumerate().any(|(i, role)| {
            role & (VECTOR | INDEX | CALLABLE) != 0
                || (i >= arity && role & WRITE == 0)
                || (parser.measured & (1 << i) != 0 && role & WRITE != 0)
        })
        || parser.vars.iter().any(|v| {
            parser.ops.contains(v)
                || parser.stats.iter().any(|(s, _)| s == v)
                || parser.calls.iter().any(|call| call.name == *v)
                || parser
                    .users
                    .iter()
                    .any(|user| user.namespace.is_none() && user.name == *v)
        })
    {
        return None;
    }
    // Exclude the implicit output slot from user assignments.
    let has_assignments = parser.roles.iter().any(|role| role & WRITE != 0);
    if has_assignments && dispatch.is_null() {
        return None;
    }
    parser.roles.push(WRITE);
    let mut initial_inputs = Vec::new();
    // Substitution of a private local can change the apparent order of
    // first reads. Let R force any pending constructors in that case.
    if !parser.calls.iter().any(inline::Call::has_locals)
        && let Some(expr) = first_expression(&body)
    {
        initial_reads(expr, &mut initial_inputs);
    }
    // Reading a local before assignment can look outside the function.
    if initial_inputs.iter().any(|&id| id >= arity) {
        initial_inputs.clear();
    }
    let calls = std::mem::take(&mut parser.calls);
    let nodes = parser.nodes;
    Some(parser.finish(
        body,
        Some(Scalar {
            calls,
            nodes,
            arity,
            has_assignments,
            dispatch,
            initial_inputs,
        }),
    ))
}

// An argument expression such as matrix(...) may have to run in R before
// we can inspect its dimensions. Only request reads preceding the first
// computation or branch. Later arguments may never be evaluated.
pub(super) fn first_expression(stmt: &Stmt) -> Option<&Expr> {
    match stmt {
        Stmt::Block(body) => first_expression(body.first()?),
        Stmt::While(None, body) => first_expression(body),
        Stmt::Set(_, _, expr)
        | Stmt::Output(expr)
        | Stmt::If(expr, ..)
        | Stmt::While(Some(expr), _) => Some(expr),
        _ => None,
    }
}

pub(super) fn initial_reads(expr: &Expr, inputs: &mut Vec<usize>) -> bool {
    match expr {
        Expr::Literal(..) => return true,
        Expr::Scalar(id) => {
            inputs.push(*id);
            return true;
        }
        Expr::Size(_, id) => inputs.push(*id),
        // Loop retries can also have indexed operands. Plain numerical
        // reads with simple indices precede the enclosing arithmetic.
        Expr::Element(id, at) => {
            inputs.push(*id);
            return at.iter().all(|index| initial_reads(index, inputs));
        }
        Expr::Unary(_, x) => {
            initial_reads(x, inputs);
        }
        Expr::Binary(op, a, b) => {
            if initial_reads(a, inputs) && !op.lazy() {
                initial_reads(b, inputs);
            }
        }
        Expr::Call(target, args) if target.arithmetic || args.len() == 1 => {
            for arg in args {
                if !initial_reads(arg, inputs) {
                    break;
                }
            }
        }
        _ => {}
    }
    false
}

impl Parser<'_> {
    // Only a final expression supplies the result. Both arms of a final
    // conditional must produce a value of the same storage type.
    fn tail(&mut self, expr: &Robj, depth: usize) -> Option<Stmt> {
        if depth > 64 {
            return None;
        }
        if let Some(call) = expr.as_language()
            && let Some(op) = call.iter().next()?.1.as_symbol()
            && matches!(op.as_str(), "{" | "if" | "return")
        {
            let (op, args) = self.call(expr, depth)?;
            let depth = depth + 1;
            return Some(match (op.as_str(), args.as_slice()) {
                ("{", [stmts @ .., last]) => {
                    let mut block = stmts
                        .iter()
                        .map(|s| self.statement(s, depth))
                        .collect::<Option<Vec<_>>>()?;
                    block.push(self.tail(last, depth)?);
                    Stmt::Block(block)
                }
                ("if", [test, yes, no]) => Stmt::If(
                    self.expr(test, depth)?,
                    Box::new(self.tail(yes, depth)?),
                    Some(Box::new(self.tail(no, depth)?)),
                ),
                ("return", [value]) => self.tail(value, depth)?,
                _ => return None,
            });
        }
        Some(Stmt::Output(self.expr(expr, depth)?))
    }
}
