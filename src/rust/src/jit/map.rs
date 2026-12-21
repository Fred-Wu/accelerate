//! Emit one column-major pass over the result. Every iteration evaluates
//! the original scalar program with fresh parameters and local variables.
use super::simd::{Input, Output, Plan};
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
            |_, at, _| at.is_empty(),
        )?;
        for (id, mode) in access.iter().enumerate() {
            let local = self.locals[id];
            if local.kind != DOUBLE {
                return None;
            }
            plan.inputs[id] = match mode {
                Access::Linear => Input::Buffer(local.buffer?.0),
                Access::Scalar => Input::Scalar,
                Access::Shared(owner) => Input::Shared(usize::from(*owner)),
                _ => return None,
            };
        }
        plan.outputs
            .push((output, Output::Buffer(self.locals[output].buffer?.0)));
        Some(plan)
    }

    pub(super) fn map(&mut self, body: &Stmt, access: &[Access]) -> Option<i32> {
        let output = self.locals.len() - 1;
        let (_, len) = self.locals[output].buffer?;
        let zero = self.b.ins().iconst(I64, 0);
        // Every linear input has the output length.
        let start = if let Some(plan) = self.map_plan(body, access) {
            let one = self.b.ins().iconst(I64, 1);
            self.simd_prefix(plan, len, one)?
        } else {
            zero
        };
        let position = self.counter(start);
        let recycled: Vec<_> = access
            .iter()
            .map(|mode| (*mode == Access::Recycle).then(|| self.counter(zero)))
            .collect();

        let (top, end) = self.start_loop();
        let i = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, i, len);
        self.loop_test(more, end);
        let mut locals = Vec::with_capacity(self.locals.len());
        let clean = self.b.ins().iconst(I32, 0);
        for id in 0..self.locals.len() {
            let source = self.locals[id];
            let value = match access.get(id) {
                Some(Access::Linear | Access::Recycle) => {
                    let index = if let Some(cursor) = recycled[id] {
                        self.recycle_index(cursor, source.buffer?.1, zero)
                    } else {
                        i
                    };
                    let address = self.element_address(id, index);
                    self.load_element(id, address)
                }
                Some(Access::Shared(owner)) => {
                    Number(self.scalar_value(locals[usize::from(*owner)]), source.kind)
                }
                _ => Number(self.scalar_value(source), source.kind),
            };
            let mut local = Local::new(self.b, source.role, value, clean);
            local.buffer = source.buffer;
            locals.push(local);
        }
        self.locals = locals;
        self.statement(body, None)?;
        let result = self.locals[output];
        let value = self.scalar_value(result);
        let addr = self.element_address(output, i);
        self.store(addr, result.kind, value);
        let next = self.b.ins().iadd_imm_s(i, 1);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(end);
        // Only the output buffer escapes. No per-element local is committed.
        self.locals.clear();
        Some(result.kind)
    }

    fn counter(&mut self, initial: Value) -> Variable {
        let counter = self.b.declare_var(I64);
        self.b.def_var(counter, initial);
        counter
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
