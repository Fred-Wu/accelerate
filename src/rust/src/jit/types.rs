//! The checked traversal carries an SSA type alongside a changing value.
//! Cranelift merges both variables at the same branches and loop headers.
use super::{
    DOUBLE, Emitter, F, I, I32, INTEGER, InstBuilder, LOGICAL, Local, Number, Value, variable,
};
use crate::ir::types::Storage;

impl Number {
    pub(super) fn fixed(value: Value, kind: i32) -> Self {
        Self(value, kind, None)
    }
}

impl Emitter<'_, '_> {
    pub(super) fn specialize(&mut self, storage: &[Storage], slots: &[super::Slot]) {
        for s in storage {
            if s.tagged {
                self.tagged = true;
                let incoming = slots[s.id].kind;
                let tag = self.b.ins().iconst(I32, i64::from(incoming));
                self.locals[s.id].tag = Some(variable(self.b, tag));
                self.locals[s.id].needs_init = incoming == super::UNBOUND;
            }
        }
    }

    pub(super) fn number(&mut self, local: Local, value: Value) -> Number {
        Number(value, local.kind, local.tag.map(|tag| self.b.use_var(tag)))
    }

    pub(super) fn kind(&mut self, value: Number) -> Value {
        value
            .2
            .unwrap_or_else(|| self.b.ins().iconst(I32, i64::from(value.1)))
    }

    pub(super) fn require_numeric(&mut self, value: Number) -> Option<()> {
        if let Some(tag) = value.2 {
            let numeric = self
                .b
                .ins()
                .icmp_imm_s(I::NotEqual, tag, i64::from(LOGICAL));
            self.guard(numeric);
        }
        (value.1 != LOGICAL).then_some(())
    }

    // A fixed double operand settles the type at compile time. Otherwise
    // arithmetic on logicals and integers produces an integer until one
    // operand has actually become double.
    pub(super) fn arithmetic_tag(&mut self, a: Number, b: Number) -> Option<Value> {
        if (a.1 != DOUBLE && b.1 != DOUBLE)
            || (a.2.is_none() && b.2.is_none())
            || (a.2.is_none() && a.1 == DOUBLE)
            || (b.2.is_none() && b.1 == DOUBLE)
        {
            return None;
        }
        let x = self.kind(a);
        let y = self.kind(b);
        let kind = self.b.ins().umax(x, y);
        let int = self.b.ins().iconst(I32, i64::from(INTEGER));
        Some(self.b.ins().umax(kind, int))
    }

    pub(super) fn checked_result(&mut self, x: Value, kind: i32, tag: Option<Value>) -> Number {
        let Some(tag) = tag else {
            return self.checked(x, kind);
        };
        let double = self.b.ins().icmp_imm_s(I::Equal, tag, i64::from(DOUBLE));
        let inf = self.b.ins().f64const(f64::INFINITY);
        let limit = self.b.ins().f64const(i32::MAX as f64);
        let limit = self.b.ins().select(double, inf, limit);
        let magnitude = self.b.ins().fabs(x);
        let ok = self.b.ins().fcmp(F::LessThanOrEqual, magnitude, limit);
        self.guard(ok);
        let zero = self.b.ins().f64const(0.);
        let integer = self.b.ins().fadd(x, zero);
        Number(self.b.ins().select(double, x, integer), DOUBLE, Some(tag))
    }
}
