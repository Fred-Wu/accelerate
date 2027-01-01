//! Inline explicit accelerate() plans before shape inference. Keep lexical
//! lookup separate for each function, including when names coincide.
use super::{Expr, Parser, Program, Stmt};
use crate::{closure, functions, ir, runtime};
use extendr_api::prelude::*;
use extendr_ffi::{R_compute_identical, Rboolean};
use std::rc::Rc;

pub struct Call {
    pub name: Symbol,
    formals: Pairlist,
    body: Robj,
    program: Rc<Program>,
}

// An argument, assignment or return rounds its product before the next
// operation. Unary plus keeps the integer/double type of a product while
// preventing contraction across that boundary in the scalar and SIMD paths.
fn rounded(value: Expr) -> Expr {
    if ir::multiply(&value) {
        Expr::Unary(ir::Op::Add, Box::new(value))
    } else {
        value
    }
}

// R can replace an expression with an equal copy. Compare constants by
// bits (including signed zero) and external pointers by reference.
fn same_syntax(a: &Robj, b: &Robj) -> bool {
    // Rinternals.h: NUM_AS_BITS, NA_AS_BITS, USE_CLOENV, EXTPTR_AS_REF.
    const FLAGS: i32 = 1 | 2 | 16 | 64;
    unsafe { a.get() == b.get() || R_compute_identical(a.get(), b.get(), FLAGS) == Rboolean::TRUE }
}

impl Call {
    pub(super) fn has_locals(&self) -> bool {
        self.program.scalar.as_ref().is_some_and(|scalar| {
            scalar.has_assignments || scalar.calls.iter().any(Self::has_locals)
        })
    }

    // Keep the syntax, not the defining environment. The latter can contain
    // the caller itself. Recheck the actual lexical chain on every invocation.
    pub fn valid(
        &self,
        frame: &Environment,
        enclosing_loop: Option<(&Program, &Environment)>,
    ) -> bool {
        let Some(fun) = runtime::direct_value(&self.name, frame.clone(), None)
            .and_then(|value| value.as_function())
        else {
            return false;
        };
        let Some((formals, body)) = closure::definition(&fun) else {
            return false;
        };
        same_syntax(formals.as_robj(), self.formals.as_robj())
            && same_syntax(&body, &self.body)
            && fun
                .environment()
                .is_some_and(|scope| runtime::eligible(&self.program, &scope, enclosing_loop))
    }
}

impl Parser<'_> {
    fn bind_value(&mut self, value: Expr) -> Expr {
        match value {
            Expr::Unary(..) | Expr::Binary(..) | Expr::Call(..) => {
                let id = self.temporaries;
                self.temporaries += 1;
                Expr::Temporary(id, Box::new(rounded(value)))
            }
            _ => value,
        }
    }

    pub(super) fn inline_call(&mut self, x: &Robj, name: Symbol, depth: usize) -> Option<Expr> {
        if depth >= 64 || self.vars.contains(&name) {
            return None;
        }
        let fun = runtime::direct_value(&name, self.scope.clone()?, None)?.as_function()?;
        let (formals, body) = closure::definition(&fun)?;
        let program = closure::accelerated(&formals, &body)?;
        if !runtime::unmasked(&[], &fun.environment()?) {
            return None;
        }
        let names: Vec<_> = formals.names().collect();
        if names.is_empty() || names.contains(&"...") {
            return None;
        }
        let matched = functions::match_arguments(x, &names, functions::Matching::Closure)?;
        let mut args = Vec::with_capacity(names.len());
        for (arg, (_, default)) in matched.into_iter().zip(formals.iter()) {
            let value = match arg.filter(|(_, value)| !value.is_missing_arg()) {
                Some((_, value)) => self.expr(&value, depth + 1)?,
                None => self.constant(runtime::numeric_constant(&default)?),
            };
            args.push(self.bind_value(value));
        }

        let scalar = program.scalar.as_ref()?;
        self.nodes += scalar.nodes;
        if self.nodes > ir::MAX_NODES {
            return None;
        }
        // Two calls to the same function have independent temporaries.
        let base = self.temporaries;
        self.temporaries += scalar.temporaries;
        let statements = ir::statements(&program.body);
        let (Stmt::Output(result), locals) = statements.split_last()? else {
            return None;
        };
        // Substitute only private, single-assignment locals. Dropping a
        // computation or moving it behind a short circuit can hide a warning.
        let mut read = result.bindings();
        for local in locals {
            let Stmt::Set(id, at, rhs) = local else {
                return None;
            };
            if *id != args.len() || !at.is_empty() {
                return None;
            }
            read |= rhs.bindings();
            let value = self.expand(rhs, Some((&args, base)), depth + 1)?;
            args.push(self.bind_value(value));
        }
        if read.count_ones() as usize != args.len() {
            return None;
        }
        let expanded = self.expand(result, Some((&args, base)), depth + 1)?;
        if let Some(math) = &program.rmath {
            runtime::Rmath::include(&mut self.rmath, math);
        }
        self.missing_constant |= program.missing_constant;
        self.calls.push(Call {
            name,
            formals,
            body,
            program,
        });
        Some(rounded(expanded))
    }

    // Bind the callee's slots to the caller's expressions once. Charge
    // repeated arguments against the same limits as handwritten arithmetic.
    fn expand(
        &mut self,
        expr: &Expr,
        args: Option<(&[Expr], usize)>,
        depth: usize,
    ) -> Option<Expr> {
        self.nodes += 1;
        if depth > 64 || self.nodes > ir::MAX_NODES {
            return None;
        }
        let next = depth + 1;
        Some(match expr {
            Expr::Scalar(i) => match args {
                Some((args, _)) => self.expand(args.get(*i)?, None, next)?,
                None => expr.clone(),
            },
            Expr::Temporary(id, value) => Expr::Temporary(
                id + args.map_or(0, |(_, base)| base),
                Box::new(self.expand(value, args, next)?),
            ),
            Expr::Literal(..) => expr.clone(),
            Expr::Size(dim, i) => {
                let id = match args {
                    Some((args, _)) => {
                        let Expr::Scalar(id) = args.get(*i)? else {
                            return None;
                        };
                        if *id >= self.formals {
                            return None;
                        }
                        *id
                    }
                    None => *i,
                };
                self.measured |= 1 << id;
                if *dim != ir::Dimension::Length {
                    self.dimension_reads |= 1 << id;
                }
                Expr::Size(*dim, id)
            }
            Expr::Unary(op, a) => Expr::Unary(*op, Box::new(self.expand(a, args, next)?)),
            Expr::Binary(op, ..) if op.lazy() => return None,
            Expr::Binary(op, a, b) => Expr::Binary(
                *op,
                Box::new(self.expand(a, args, next)?),
                Box::new(self.expand(b, args, next)?),
            ),
            Expr::Call(target, inputs) => Expr::Call(
                target.clone(),
                inputs
                    .iter()
                    .map(|a| self.expand(a, args, next))
                    .collect::<Option<_>>()?,
            ),
            Expr::Element(..) | Expr::Helper(..) => return None,
        })
    }
}
