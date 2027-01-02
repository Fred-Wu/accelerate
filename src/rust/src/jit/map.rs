//! Emit a column-major pass for compatible element-wise expressions.
use super::simd::{Input, Output, Plan, Stream};
use super::{
    Access, DOUBLE, Emitter, I, I32, I64, InstBuilder, Local, Number, Stmt, Value, Variable,
};

impl Emitter<'_, '_> {
    fn map_plan<'a>(
        &mut self,
        body: &'a Stmt,
        access: &[Access],
        cursors: &[Option<Variable>],
    ) -> Option<Plan<'a>> {
        if self.tagged || !access.contains(&Access::Linear) {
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

            plan.inputs[id] = match mode {
                Access::Recycle => Input::Recycle(cursors[id]?),
                Access::Linear if local.kind != DOUBLE => Input::Narrow(
                    Stream {
                        base: local.buffer?.0,
                        pitch: Some(self.b.ins().iconst(I64, 4)),
                    },
                    local.kind,
                ),
                Access::Linear => Input::Buffer(Stream {
                    base: local.buffer?.0,
                    pitch: None,
                }),
                Access::Scalar => Input::Scalar,
                Access::Shared(owner) => Input::Shared(usize::from(*owner)),
                Access::Dimensions => Input::Fresh,
            };
        }
        plan.outputs
            .push((output, output, Output::Map(self.locals[output].buffer?.0)));
        Some(plan)
    }

    pub(super) fn map(&mut self, body: &Stmt, access: &[Access]) -> Option<i32> {
        let output = self.locals.len() - 1;
        let len = self.b.ins().load(
            I64,
            super::LAYOUT,
            self.run,
            std::mem::offset_of!(super::Run, map_len) as i32,
        );
        let offset = self.b.ins().load(
            I64,
            super::LAYOUT,
            self.run,
            std::mem::offset_of!(super::Run, map_start) as i32,
        );
        self.map_start = Some(offset);
        let zero = self.b.ins().iconst(I64, 0);
        let recycled: Vec<_> = access
            .iter()
            .enumerate()
            .map(|(id, mode)| {
                (*mode == Access::Recycle).then(|| {
                    let len = self.locals[id].buffer.expect("recycled input").1;
                    let start = self.b.ins().urem(offset, len);
                    super::variable(self.b, start)
                })
            })
            .collect();

        // Every linear input has the output length.
        let start = if let Some(plan) = self.map_plan(body, access, &recycled) {
            if super::parallel::independent(body) {
                self.map_weight = super::parallel::stream_weight(plan.operations);
            }
            let one = self.b.ins().iconst(I64, 1);
            self.simd_prefix(plan, len, one, false)?
        } else {
            zero
        };
        self.for_range(start, len, 1, |this, i| {
            this.map_index = Some(i);
            let i = this.b.ins().iadd(i, offset);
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
                        Number::fixed(this.scalar_value(locals[usize::from(*owner)]), source.kind)
                    }
                    _ => Number::fixed(this.scalar_value(source), source.kind),
                };
                let mut local = Local::new(this.b, source.role, value, clean);
                local.buffer = source.buffer;
                local.tag = source.tag;
                locals.push(local);
            }
            this.locals = locals;
            // Shape inference proves that this prefix defines only private
            // locals. Each definition has its own storage type, including
            // when the scalar tail promotes an integer temporary to double.
            let mut tail = body;
            if let Stmt::Block(stmts) = body {
                let (last, prefix) = stmts.split_last()?;
                for stmt in prefix {
                    let Stmt::Set(id, at, expr) = stmt else {
                        return None;
                    };
                    if !at.is_empty() || !(access.len()..output).contains(id) {
                        return None;
                    }
                    this.temporaries.clear();
                    let value = this.expr(expr)?;
                    this.locals[*id] = Local::new(this.b, this.locals[*id].role, value, clean);
                }
                tail = last;
            }
            this.statement(tail, None)?;
            let result = this.locals[output];
            let value = this.scalar_value(result);
            let addr = this.element_address(output, i);
            this.store(addr, result.kind, value);
            Some(())
        })?;
        // Only the output buffer escapes this traversal.
        // A scalar condition selects the same arm for the whole map.
        // Layout inference rules out empty maps for such conditionals.
        if let Some(tag) = self.locals[output].tag {
            let kind = self.b.use_var(tag);
            let offset = super::field(output, std::mem::offset_of!(super::Slot, kind));
            self.b.ins().store(super::MEM, kind, self.base, offset);
        }
        let kind = self.locals[output].kind;
        self.locals.clear();
        Some(kind)
    }

    // Exact recycling uses a wrapping cursor instead of a division per item.
    pub(super) fn recycle_index(&mut self, cursor: Variable, len: Value, zero: Value) -> Value {
        let index = self.b.use_var(cursor);
        let next = self.b.ins().iadd_imm_s(index, 1);
        let wrap = self.b.ins().icmp(I::Equal, next, len);
        let next = self.b.ins().select(wrap, zero, next);
        self.b.def_var(cursor, next);
        index
    }
}
