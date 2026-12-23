//! Walk one element-wise expression before allocating a result. Every
//! intermediate must obey R's shape rules, even if a later operation would
//! hide an incompatible length or flatten two different matrix shapes.
use super::{Layout, Shape};
use crate::functions::{Adjustment, Target};
use crate::native_registry::Kind;
use crate::syntax::{Expr, Program, Stmt};

struct Inference<'a> {
    inputs: &'a [Shape],
    used: u64,
    // An empty output skips the entire kernel. Scalar calculations might
    // still signal a condition, e.g. numeric(0) + sqrt(-1).
    can_skip: bool,
}

impl Layout {
    pub fn infer(program: &Program, inputs: &[Shape]) -> Option<Self> {
        let mut state = Inference {
            inputs,
            used: 0,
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

impl Inference<'_> {
    // A map may contain braces or a final conditional. Assignments belong
    // to separate statements, each with its own inputs and output shape.
    fn output(&mut self, stmt: &Stmt) -> Option<Shape> {
        match stmt {
            Stmt::Output(expr) => self.expr(expr),
            Stmt::Block(body) if body.len() == 1 => self.output(&body[0]),
            Stmt::If(test, yes, Some(no)) => {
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
            Expr::Scalar(id) => {
                self.used |= 1 << id;
                return self.inputs.get(*id).copied();
            }
            Expr::Size(op, id) => {
                if op != "length" && !matches!(self.inputs.get(*id)?, Shape::Matrix { .. }) {
                    return None;
                }
                return Some(Shape::Scalar);
            }
            Expr::Unary(_, arg) => self.expr(arg)?,
            Expr::Binary(op, a, b) => {
                let (a, b) = (self.expr(a)?, self.expr(b)?);
                if matches!(op.as_str(), "min" | "max" | "&&" | "||")
                    && (a != Shape::Scalar || b != Shape::Scalar)
                {
                    return None;
                }
                a.combine(b)?
            }
            Expr::Call(target, args) => self.call(target, args)?,
            Expr::Element(..) | Expr::Helper(..) | Expr::Stat(_) => return None,
        };
        self.can_skip &= shape.len() == 0;
        Some(shape)
    }

    fn call(&mut self, target: &Target, args: &[Expr]) -> Option<Shape> {
        if target.arithmetic.is_some() {
            let [a, b] = args else { return None };
            return self.expr(a)?.combine(self.expr(b)?);
        }
        // Rmath vectorizes its numeric arguments. Flags are scalar options.
        // For equal lengths Rmath copies the first longest argument's
        // attributes. Leave mixed shapes and ambiguous empty cases to R.
        let mut result = Shape::Scalar;
        for (i, (arg, kind)) in args.iter().zip(&target.native.args).enumerate() {
            let shape = self.expr(arg)?;
            if shape == Shape::Scalar {
                continue;
            }
            if matches!(kind, Kind::Flag)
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
