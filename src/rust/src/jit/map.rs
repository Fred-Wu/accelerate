//! Emit one column-major pass for a single element-wise expression.
//! Assignments between expressions are evaluated in the R frame.
use super::simd::{Input, Output, Plan, Stream};
use super::{
    Access, DOUBLE, Emitter, I, I32, I64, InstBuilder, Local, Number, Stmt, Value, Variable,
};

impl Emitter<'_, '_> {
    fn map_plan<'a>(&self, body: &'a Stmt, access: &[Access]) -> Option<Plan<'a>> {
        if !access.contains(&Access::Linear) {
            return None;
        }
        let output = self.locals.len() - 1;
        let mut plan = Plan::analyze(
            self.locals.len(),
            std::slice::from_ref(body),
            Some(output),
            |id, at, _| at.is_empty().then_some(id),
        )?;
        for (id, mode) in access.iter().enumerate() {
            let local = self.locals[id];
            if local.kind != DOUBLE {
                return None;
            }
            plan.inputs[id] = match mode {
                Access::Linear => Input::Buffer(Stream {
                    base: local.buffer?.0,
                    pitch: None,
                }),
                Access::Scalar => Input::Scalar,
                Access::Shared(owner) => Input::Shared(usize::from(*owner)),
                _ => return None,
            };
        }
        plan.outputs.push((
            output,
            output,
            Output::Buffer(Stream {
                base: self.locals[output].buffer?.0,
                pitch: None,
            }),
        ));
        Some(plan)
    }

    pub(super) fn map(&mut self, body: &Stmt, access: &[Access]) -> Option<i32> {
        let output = self.locals.len() - 1;
        let (_, len) = self.locals[output].buffer?;
        let zero = self.b.ins().iconst(I64, 0);
        // Every linear input has the output length.
        let start = if let Some(plan) = self.map_plan(body, access) {
            let one = self.b.ins().iconst(I64, 1);
            self.simd_prefix(plan, len, one, false)?
        } else {
            zero
        };
        let recycled: Vec<_> = access
            .iter()
            .map(|mode| (*mode == Access::Recycle).then(|| super::variable(self.b, zero)))
            .collect();

        self.for_range(start, len, 1, |this, i| {
            let mut locals = Vec::with_capacity(this.locals.len());
            let clean = this.b.ins().iconst(I32, 0);
            for id in 0..this.locals.len() {
                let source = this.locals[id];
                let value = match access.get(id) {
                    Some(Access::Linear | Access::Recycle) => {
                        let index = if let Some(&Some(cursor)) = recycled.get(id) {
                            this.recycle_index(cursor, source.buffer?.1, zero)
                        } else {
                            i
                        };
                        let address = this.element_address(id, index);
                        this.load_element(id, address)
                    }
                    Some(Access::Shared(owner)) => {
                        Number(this.scalar_value(locals[usize::from(*owner)]), source.kind)
                    }
                    _ => Number(this.scalar_value(source), source.kind),
                };
                let mut local = Local::new(this.b, source.role, value, clean);
                local.buffer = source.buffer;
                locals.push(local);
            }
            this.locals = locals;
            this.statement(body, None)?;
            let result = this.locals[output];
            let value = this.scalar_value(result);
            let addr = this.element_address(output, i);
            this.store(addr, result.kind, value);
            Some(())
        })?;
        // Only the output buffer escapes this traversal.
        let kind = self.locals[output].kind;
        self.locals.clear();
        Some(kind)
    }

    // Exact recycling uses a wrapping cursor instead of a division per item.
    fn recycle_index(&mut self, cursor: Variable, len: Value, zero: Value) -> Value {
        let index = self.b.use_var(cursor);
        let next = self.b.ins().iadd_imm_s(index, 1);
        let wrap = self.b.ins().icmp(I::Equal, next, len);
        let next = self.b.ins().select(wrap, zero, next);
        self.b.def_var(cursor, next);
        index
    }
}
