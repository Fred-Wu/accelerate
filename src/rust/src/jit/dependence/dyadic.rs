//! Exact fixed-point coordinates for binary fractions. Reserve 31 bits
//! for the fractional part, leaving space for the difference between any
//! two R integer positions. A failed conversion selects native scalar code.
use super::{Block, Emitter, F64, I, I64, InstBuilder, Span, Value};
use crate::jit::F;

pub(super) const SHIFT: i64 = 31;
const UNIT: i64 = 1 << SHIFT;
const LIMIT: i64 = (i32::MAX as i64) << SHIFT;

// These helpers run once per affine operation on the progression, before
// any packed store. The wider intermediate cannot overflow for i64 inputs.
// i64::MIN lies outside the valid range of both positions and differences.
extern "C" fn product(a: i64, b: i64) -> i64 {
    let p = i128::from(a) * i128::from(b);
    if p & i128::from(UNIT - 1) != 0 {
        return i64::MIN;
    }
    i64::try_from(p >> SHIFT).unwrap_or(i64::MIN)
}

extern "C" fn quotient(a: i64, b: i64) -> i64 {
    let p = i128::from(a) << SHIFT;
    let divisor = i128::from(b);
    if divisor == 0 || p % divisor != 0 {
        return i64::MIN;
    }
    i64::try_from(p / divisor).unwrap_or(i64::MIN)
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn ticks(&mut self, x: Value) -> (Value, Value) {
        self.counter_ticks(x, None)
    }

    pub(in crate::jit) fn counter_ticks(&mut self, x: Value, test: Option<I>) -> (Value, Value) {
        let unit = self.b.ins().f64const(UNIT as f64);
        let scaled = self.b.ins().fmul(x, unit);
        let scaled = self.round_limit(scaled, test);
        let n = self.b.ins().fcvt_to_sint_sat(I64, scaled);
        let back = self.b.ins().fcvt_from_sint(F64, n);
        let exact = self.b.ins().fcmp(F::Equal, back, scaled);
        let abs = self.b.ins().iabs(n);
        let fits = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, LIMIT);
        (n, self.b.ins().band(exact, fits))
    }

    pub(in crate::jit) fn tick_value(&mut self, x: Value) -> Value {
        let scale = self.b.ins().f64const(1.0 / UNIT as f64);
        let value = self.b.ins().fcvt_from_sint(F64, x);
        self.b.ins().fmul(value, scale)
    }

    // Each point is a multiple of the common power of two in the start
    // and difference. At the largest magnitude the remaining significant
    // bits must fit in a binary64 significand.
    pub(in crate::jit) fn exact_progression(
        &mut self,
        first: Value,
        last: Value,
        step: Value,
        fallback: Block,
    ) {
        let bits = self.b.ins().bor(first, step);
        let shift = self.b.ins().ctz(bits);
        let a = self.b.ins().iabs(first);
        let b = self.b.ins().iabs(last);
        let max = self.b.ins().umax(a, b);
        let bounded = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, max, LIMIT);
        self.loop_test(bounded, fallback);
        let magnitude = self.b.ins().ushr(max, shift);
        let exact = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThan, magnitude, 1_i64 << 53);
        self.loop_test(exact, fallback);
    }
}

impl Span {
    pub(super) fn scaled_by(
        self,
        e: &mut Emitter,
        factor: Value,
        divide: bool,
        tail: Block,
    ) -> Option<Self> {
        let f = if divide { quotient } else { product };
        let mut apply = |x| e.r_api(f as *const (), &[x, factor], Some(I64));
        let first = apply(self.first)?;
        let last = apply(self.last)?;
        let step = apply(self.step)?;
        let valid = e.b.ins().icmp_imm_s(I::NotEqual, step, i64::MIN);
        e.loop_test(valid, tail);
        Some(Self { first, last, step })
    }

    pub(super) fn positions(self, e: &mut Emitter, tail: Block) -> Self {
        let bits = e.b.ins().bor(self.first, self.step);
        let fraction = e.b.ins().band_imm_s(bits, UNIT - 1);
        let whole = e.b.ins().icmp_imm_s(I::Equal, fraction, 0);
        e.loop_test(whole, tail);
        Self {
            first: e.b.ins().sshr_imm_s(self.first, SHIFT),
            last: e.b.ins().sshr_imm_s(self.last, SHIFT),
            step: e.b.ins().sshr_imm_s(self.step, SHIFT),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_products_and_quotients() {
        assert_eq!(product(3 * UNIT, -UNIT / 2), -3 * UNIT / 2);
        assert_eq!(quotient(-UNIT / 2, UNIT / 4), -2 * UNIT);
        assert_eq!(product(LIMIT, UNIT), LIMIT);
        assert_eq!(quotient(-LIMIT, UNIT), -LIMIT);
    }

    #[test]
    fn invalid_ticks_cannot_wrap_into_a_valid_position() {
        assert_eq!(product(1, UNIT / 2), i64::MIN);
        assert_eq!(product(LIMIT, LIMIT), i64::MIN);
        assert_eq!(quotient(UNIT, 3 * UNIT), i64::MIN);
        assert_eq!(quotient(LIMIT, 1), i64::MIN);
        assert_eq!(quotient(-LIMIT, 0), i64::MIN);
    }
}
