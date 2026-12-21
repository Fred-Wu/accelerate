//! Emit one column-major pass over the result. Every iteration evaluates
//! the original scalar program with fresh parameters and local variables.
use super::{Access, Emitter, I, I32, I64, InstBuilder, Local, Number, Stmt, Value, Variable};

impl Emitter<'_, '_> {
    pub(super) fn map(&mut self, body: &Stmt, access: &[Access], run: Value) -> Option<i32> {
        let output = self.locals.len() - 1;
        let (_, len) = self.locals[output].buffer?;
        let zero = self.b.ins().iconst(I64, 0);
        let position = self.counter(zero);
        // Resume at the first unprocessed element, including an odd tail.
        self.simd_prefix(body, access, position, len, run)?;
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
