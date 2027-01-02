//! Inline a scalar program with private locals in the enclosing loop.
use super::{Emitter, Expr, I32, InstBuilder, Local, Number, UNBOUND};

impl Emitter<'_, '_> {
    pub(super) fn helper(&mut self, id: usize, args: &[Expr]) -> Option<Number> {
        let program = self.inlined.clone()?;
        self.increment(1);
        self.read(id);
        // Arguments use the caller's scope. Helper assignments have their own SSA variables.
        let zero = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut locals = Vec::with_capacity(program.roles.len());
        for (i, &role) in program.roles.iter().enumerate() {
            let value = match args.get(i) {
                Some(arg) => self.expr(arg)?,
                None => Number::fixed(empty, UNBOUND),
            };
            let local = if role & super::WRITE != 0 || value.2.is_some() {
                let tag = self.kind(value);
                let mut local =
                    Local::new(self.b, role, Number::fixed(value.0, super::DOUBLE), zero);
                local.tag = Some(super::variable(self.b, tag));
                local.needs_init = value.1 == UNBOUND;
                local
            } else {
                Local::new(self.b, role, value, zero)
            };
            locals.push(local);
        }
        let outer = std::mem::replace(&mut self.locals, locals);
        self.statement(&program.body, None)?;
        let output = self.locals.len() - 1;
        self.read(output);
        let slot = self.locals[output];
        let value = self.scalar_value(slot);
        self.locals = outer;
        Some(self.number(slot, value))
    }
}
