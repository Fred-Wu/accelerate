//! Walk one element-wise expression before allocating a result. Every
//! intermediate must obey R's shape rules, even if a later operation would
//! hide an incompatible length or flatten two different matrix shapes.
use super::{Layout, Shape};
use crate::functions::{Adjustment, Target};
use crate::ir::Op;
use crate::ir::{Expr, Stmt};
use crate::native_registry::Kind;
use crate::syntax::Program;

struct Inference {
    inputs: Vec<Shape>,
    used: u64,
    fuse: bool,
    // An empty output skips the entire kernel. Scalar calculations might
    // still signal a condition, e.g. numeric(0) + sqrt(-1).
    can_skip: bool,
}

impl Layout {
    pub fn infer(program: &Program, inputs: &[Shape]) -> Option<Self> {
        let mut state = Inference {
            inputs: inputs.to_vec(),
            used: 0,
            fuse: program.scalar.as_ref()?.has_assignments,
            can_skip: true,
        };
        let output = state.output(&program.body)?;
        if output.len() == 0 && !state.can_skip {
            return None;
        }
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(i, shape)| shape.access(state.used & (1 << i) != 0, output))
            .collect::<Option<_>>()?;
        Some(Self { inputs, output })
    }
}

impl Inference {
    // A straight-line chain can keep private arrays
    // in registers. Validate every intermediate before fusing any work.
    fn output(&mut self, stmt: &Stmt) -> Option<Shape> {
        match stmt {
            Stmt::Output(expr) => self.expr(expr),
            Stmt::Block(body) => {
                let (last, prefix) = body.split_last()?;
                if !prefix.is_empty() && !matches!(last, Stmt::Output(_)) {
                    return None;
                }
                let first = self.inputs.len();
                for assignment in prefix {
                    let Stmt::Set(id, at, expr) = assignment else {
                        return None;
                    };
                    if *id < first || *id > self.inputs.len() || !at.is_empty() {
                        return None;
                    }
                    let shape = self.expr(expr)?;
                    if *id == self.inputs.len() {
                        self.inputs.push(shape);
                    } else if self.inputs[*id] != shape {
                        // Every definition must have the same access mode.
                        return None;
                    }
                }
                let output = self.output(last)?;
                if self.inputs[first..]
                    .iter()
                    .any(|shape| *shape != Shape::Scalar && *shape != output)
                {
                    return None;
                }
                Some(output)
            }
            Stmt::If(test, yes, Some(no)) if !self.fuse => {
                // R's if selects one branch for the entire call.
                if self.expr(test)? != Shape::Scalar {
                    return None;
                }
                self.can_skip = false;
                let left = self.output(yes)?;
                (self.output(no)? == left).then_some(left)
            }
            _ => None,
        }
    }

    fn expr(&mut self, expr: &Expr) -> Option<Shape> {
        let shape = match expr {
            Expr::Literal(..) => return Some(Shape::Scalar),
            Expr::Temporary(_, x) => return self.expr(x),
            Expr::Scalar(id) => {
                self.used |= 1 << id;
                return self.inputs.get(*id).copied();
            }
            Expr::Size(op, id) => {
                if *op != crate::ir::Dimension::Length
                    && !matches!(self.inputs.get(*id)?, Shape::Matrix { .. })
                {
                    return None;
                }
                return Some(Shape::Scalar);
            }
            // Only combine straight-line element-wise operators. Function
            // calls and short circuits retain their statement boundaries.
            Expr::Unary(op, _) if self.fuse && !matches!(*op, Op::Add | Op::Sub | Op::Not) => {
                return None;
            }
            Expr::Unary(_, arg) => self.expr(arg)?,
            Expr::Binary(op, a, b) => {
                if self.fuse && matches!(*op, Op::Min | Op::Max | Op::AndThen | Op::OrElse) {
                    return None;
                }
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                if matches!(*op, Op::Min | Op::Max | Op::AndThen | Op::OrElse)
                    && (a != Shape::Scalar || b != Shape::Scalar)
                {
                    return None;
                }
                a.combine(b)?
            }
            Expr::Call(target, args) if !self.fuse => self.call(target, args)?,
            _ => return None,
        };
        self.can_skip &= shape.len() == 0;
        Some(shape)
    }

    fn call(&mut self, target: &Target, args: &[Expr]) -> Option<Shape> {
        if target.arithmetic {
            let [a, b] = args else { return None };
            return self.expr(a)?.combine(self.expr(b)?);
        }
        // Rmath vectorizes double parameters and takes scalar C int options.
        // For equal lengths Rmath copies the first longest argument's
        // attributes. Leave mixed shapes and ambiguous empty cases to R.
        let mut result = Shape::Scalar;
        for (i, (arg, kind)) in args.iter().zip(&target.native.args).enumerate() {
            let shape = self.expr(arg)?;
            if shape == Shape::Scalar {
                continue;
            }
            // A registered scalar address says nothing about the R
            // wrapper's behaviour for a vector or matrix argument.
            if target.scalar_only
                || matches!(kind, Kind::Int)
                || (i == 2 && matches!(target.adjustment, Some(Adjustment::BesselScale)))
                || (i != 0 && shape.len() <= 1)
                || (result != Shape::Scalar && shape != result)
            {
                return None;
            }
            result = shape;
        }
        Some(result)
    }
}
