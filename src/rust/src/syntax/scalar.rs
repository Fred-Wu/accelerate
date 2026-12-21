//! A scalar function has its own argument slots, locals and one private
//! output slot. Both standalone calls and inlined calls use this same IR.
use super::{CALLABLE, Expr, INDEX, Parser, Program, SCALAR, Stmt, VECTOR, WRITE};
use extendr_api::prelude::*;

pub struct Scalar {
    pub arity: usize,
    pub dispatch: Robj,
    pub initial_inputs: Vec<usize>,
    pub definitions: Vec<Robj>,
}

pub fn parse_scalar(
    expr: &Robj,
    params: &List,
    registry: &Environment,
    dispatch: Robj,
    fused: bool,
) -> Option<Program> {
    let mut parser = Parser::new(registry, false);
    let arity = params.len();
    if arity == 0 {
        return None;
    }
    for (i, sym) in params.values().enumerate() {
        if parser.var(&sym, SCALAR)? != i {
            return None;
        }
    }
    parser.formals = arity;
    let body = parser.tail(expr, 0)?;
    // Element-wise expressions share this scalar body. Explicit subscripts,
    // mutations of measured inputs and effects require the original context.
    if parser.calls_stats_r
        || !parser.users.is_empty()
        || parser.rmath.as_ref().is_some_and(|math| math.draws)
        || parser
            .ops
            .iter()
            .any(|op| matches!(op.as_str(), "for" | "while" | "repeat" | "break" | "next"))
        || parser.roles.iter().enumerate().any(|(i, role)| {
            role & (VECTOR | INDEX | CALLABLE) != 0
                || (i >= arity && role & WRITE == 0)
                || (parser.measured & (1 << i) != 0 && role & WRITE != 0)
        })
        || parser
            .vars
            .iter()
            .any(|v| parser.ops.contains(v) || parser.stats.iter().any(|(s, _)| s == v))
    {
        return None;
    }
    // A fused block has one definition per private slot, in source order.
    // Retain only pure right-hand sides, with eager R operands replaced by
    // parameters. The original function frame may outlive the call.
    let mut definitions = Vec::new();
    if fused {
        // Committing an eager read is only valid on a straight-line path.
        if parser
            .ops
            .iter()
            .any(|s| matches!(s.as_str(), "if" | "&&" | "||"))
        {
            return None;
        }
        let block = expr.as_language()?;
        let mut statements = block.iter().skip(1);
        for local in &parser.vars[arity..] {
            let assignment = statements.next()?.1.as_language()?;
            let mut parts = assignment.iter().skip(1);
            if parts.next()?.1.as_symbol()? != *local {
                return None;
            }
            definitions.push(parts.next()?.1);
        }
        if statements.count() != 1 {
            return None;
        }
    }
    parser.roles.push(WRITE);
    let mut initial_inputs = Vec::new();
    if let Some(expr) = first_expression(&body) {
        initial_reads(expr, &mut initial_inputs);
    }
    // Reading a local before assignment can look outside the function.
    if initial_inputs.iter().any(|&id| id >= arity) {
        initial_inputs.clear();
    }
    Some(parser.finish(
        body,
        Some(Scalar {
            arity,
            dispatch,
            initial_inputs,
            definitions,
        }),
    ))
}

// An argument expression such as matrix(...) may have to run in R before
// we can inspect its dimensions. Only request reads preceding the first
// computation or branch. Later arguments may never be evaluated.
fn first_expression(stmt: &Stmt) -> Option<&Expr> {
    match stmt {
        Stmt::Block(body) => first_expression(body.first()?),
        Stmt::Set(_, _, expr) | Stmt::Output(expr) | Stmt::If(expr, ..) => Some(expr),
        _ => None,
    }
}

fn initial_reads(expr: &Expr, inputs: &mut Vec<usize>) -> bool {
    match expr {
        Expr::Literal(..) => return true,
        Expr::Scalar(id) => {
            inputs.push(*id);
            return true;
        }
        Expr::Size(_, id) => inputs.push(*id),
        Expr::Unary(_, x) => {
            initial_reads(x, inputs);
        }
        Expr::Binary(op, a, b) => {
            if initial_reads(a, inputs) && !matches!(op.as_str(), "&&" | "||") {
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
