//! Walk the existing scalar program before allocating a result. Every
//! intermediate must obey R's shape rules, even if a later operation would
//! hide an incompatible length or flatten two different matrix shapes.
use super::{Layout, Shape};
use crate::functions::{Adjustment, Target};
use crate::native_registry::Kind;
use crate::syntax::{Expr, Program, Stmt};

struct Inference {
    values: Vec<Option<Shape>>,
    used: u64,
    // An empty output skips the entire kernel. Scalar calculations might
    // still signal a condition, e.g. numeric(0) + sqrt(-1).
    can_skip: bool,
}

impl Layout {
    pub fn infer(program: &Program, inputs: &[Shape]) -> Option<Self> {
        let mut values = vec![None; program.roles.len()];
        for (slot, &shape) in values.iter_mut().zip(inputs) {
            *slot = Some(shape);
        }
        let mut state = Inference {
            values,
            used: 0,
            can_skip: true,
        };
        state.statement(&program.body)?;
        let output = state.values.last().copied().flatten()?;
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
    fn statement(&mut self, stmt: &Stmt) -> Option<()> {
        match stmt {
            Stmt::Output(expr) => {
                let result = self.expr(expr)?;
                *self.values.last_mut()? = Some(result);
            }
            Stmt::Set(id, indices, expr) if indices.is_empty() => {
                self.values[*id] = Some(self.expr(expr)?);
            }
            Stmt::Block(body) => {
                for stmt in body {
                    self.statement(stmt)?;
                }
            }
            Stmt::If(test, yes, no) => {
                // R's if selects one branch for the entire call.
                if self.expr(test)? != Shape::Scalar {
                    return None;
                }
                self.can_skip = false;
                let before = self.values.clone();
                self.statement(yes)?;
                let left = std::mem::replace(&mut self.values, before);
                if let Some(no) = no {
                    self.statement(no)?;
                }
                if left != self.values {
                    return None;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn expr(&mut self, expr: &Expr) -> Option<Shape> {
        let shape = match expr {
            Expr::Literal(..) => return Some(Shape::Scalar),
            Expr::Scalar(id) => {
                self.used |= 1 << id;
                return self.values[*id];
            }
            Expr::Size(op, id) => {
                if op != "length" && !matches!(self.values[*id]?, Shape::Matrix { .. }) {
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
        if target.arithmetic {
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
