//! Binary progressions for double arithmetic, scaled counters and
//! exact floor and remainder. Only counters and division use fixed
//! point. An unproved operation selects the checked native loop.
use super::{Block, Emitter, F64, I, I64, InstBuilder, Span, Value};
use crate::jit::{F, MEM};

pub(super) const SHIFT: i64 = 31;
const UNIT: i64 = 1 << SHIFT;
const LIMIT: i64 = (i32::MAX as i64) << SHIFT;

// The exponent of the lowest set bit of a finite binary64 value.
// Zero is divisible by every power of two.
fn quantum(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    if bits == 0 {
        return 2048;
    }
    let exponent = (bits >> 52) as i32;
    let mut fraction = bits & ((1_u64 << 52) - 1);
    if exponent != 0 {
        fraction |= 1_u64 << 52;
    }
    exponent.max(1) - 1075 + fraction.trailing_zeros() as i32
}

fn exact_product(x: f64, y: f64, z: f64) -> bool {
    // An inexact product must have lost at least its lowest set bit.
    z.is_finite() && (x == 0. || y == 0. || (z != 0. && quantum(z) == quantum(x) + quantum(y)))
}

type Proof = extern "C" fn(f64, f64, f64, f64, f64, f64) -> i64;

// The first point and difference generate a binary grid. At its
// largest magnitude every point must fit in the significand. The
// first power of two at the next spacing is itself representable.
fn progression(first: f64, last: f64, step: f64) -> bool {
    let max = first.abs().max(last.abs());
    let exponent = (max.to_bits() >> 52) as i32 - 1023;
    let width = exponent - quantum(first).min(quantum(step));
    width <= 52 || (width == 53 && exponent == quantum(max))
}

extern "C" fn sum(x: f64, y: f64, step: f64, a: f64, b: f64, delta: f64) -> i64 {
    // FastTwoSum recovers the smaller operand exactly when the
    // leading addition did not round.
    let exact = |x: f64, y: f64| {
        let z = x + y;
        z.is_finite()
            && if x.abs() >= y.abs() {
                z - x == y
            } else {
                z - y == x
            }
    };
    i64::from(
        exact(x, a) && exact(y, b) && exact(step, delta) && progression(x + a, y + b, step + delta),
    )
}

extern "C" fn product(x: f64, y: f64, step: f64, n: f64, _: f64, _: f64) -> i64 {
    i64::from(
        n.is_finite()
            && [x, y, step].into_iter().all(|v| exact_product(v, n, v * n))
            && progression(x * n, y * n, step * n),
    )
}

extern "C" fn quotient(x: f64, y: f64, step: f64, n: f64, _: f64, _: f64) -> i64 {
    i64::from(
        n.is_finite()
            && n != 0.
            && [x, y, step].into_iter().all(|v| {
                let q = v / n;
                q.is_finite() && q * n == v && exact_product(q, n, v)
            })
            && progression(x / n, y / n, step / n),
    )
}

impl Emitter<'_, '_> {
    // Choose a power of two that puts the largest endpoint below
    // 2^60 ticks. Leave signed space for the span and terminal step.
    // The unit can be subnormal. Division by the unit preserves
    // such steps even when its reciprocal would overflow.
    pub(in crate::jit) fn counter_scale(&mut self, a: Value, b: Value) -> Value {
        let a = self.b.ins().fabs(a);
        let b = self.b.ins().fabs(b);
        let largest = self.b.ins().fmax(a, b);
        let bits = self.b.ins().bitcast(I64, MEM, largest);
        let power = self.b.ins().band_imm_s(bits, 0x7ff0_0000_0000_0000);
        let magnitude = self.b.ins().bitcast(F64, MEM, power);
        let fraction = self.b.ins().f64const(1.0 / (1_i64 << 59) as f64);
        let unit = self.b.ins().fmul(magnitude, fraction);
        let minimum = self.b.ins().f64const(f64::from_bits(1));
        self.b.ins().fmax(minimum, unit)
    }

    pub(in crate::jit) fn counter_ticks(
        &mut self,
        x: Value,
        test: Option<I>,
        unit: Value,
    ) -> (Value, Value) {
        let scaled = self.b.ins().fdiv(x, unit);
        let back = self.b.ins().fmul(scaled, unit);
        let reversible = self.b.ins().fcmp(F::Equal, x, back);
        let rounded = self.round_limit(scaled, test);
        let (n, valid) = self.limited_ticks(rounded, LIMIT);
        (n, self.b.ins().band(reversible, valid))
    }

    fn limited_ticks(&mut self, scaled: Value, limit: i64) -> (Value, Value) {
        let n = self.b.ins().fcvt_to_sint_sat(I64, scaled);
        let back = self.b.ins().fcvt_from_sint(F64, n);
        let exact = self.b.ins().fcmp(F::Equal, back, scaled);
        let abs = self.b.ins().iabs(n);
        let fits = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, limit);
        (n, self.b.ins().band(exact, fits))
    }

    pub(in crate::jit) fn tick_value(&mut self, x: Value, scale: Value) -> Value {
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
            .icmp_imm_s(I::UnsignedLessThanOrEqual, magnitude, 1_i64 << 53);
        self.loop_test(exact, fallback);
    }
}

impl Span {
    // Double arithmetic covers the full exponent range. Only induction
    // counters and the floor/remainder proof need fixed-point units.
    pub(super) fn doubles(self, e: &mut Emitter, scale: Value) -> Self {
        self.map(|v| e.tick_value(v, scale))
    }

    pub(super) fn ticks(self, e: &mut Emitter, tail: Block) -> Self {
        let unit = e.b.ins().f64const(UNIT as f64);
        let mut convert = |x, limit| {
            let scaled = e.b.ins().fmul(x, unit);
            let (n, valid) = e.limited_ticks(scaled, limit);
            e.loop_test(valid, tail);
            n
        };
        Self {
            first: convert(self.first, LIMIT),
            last: convert(self.last, LIMIT),
            step: convert(self.step, 2 * LIMIT),
        }
    }

    fn prove(self, e: &mut Emitter, rhs: Self, proof: Proof, tail: Block) -> Option<()> {
        let valid = e.r_api(
            proof as *const (),
            &[
                self.first, self.last, self.step, rhs.first, rhs.last, rhs.step,
            ],
            Some(I64),
        )?;
        e.loop_test(valid, tail);
        Some(())
    }

    pub(super) fn sum(self, e: &mut Emitter, rhs: Self, tail: Option<Block>) -> Option<Self> {
        if let Some(fallback) = tail {
            self.prove(e, rhs, sum, fallback)?;
        }
        Some(Self {
            first: e.b.ins().fadd(self.first, rhs.first),
            last: e.b.ins().fadd(self.last, rhs.last),
            step: e.b.ins().fadd(self.step, rhs.step),
        })
    }

    pub(super) fn scaled_by(
        self,
        e: &mut Emitter,
        rhs: Self,
        divide: bool,
        tail: Block,
    ) -> Option<Self> {
        self.prove(e, rhs, if divide { quotient } else { product }, tail)?;
        Some(self.map(|v| {
            if divide {
                e.b.ins().fdiv(v, rhs.first)
            } else {
                e.b.ins().fmul(v, rhs.first)
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_products_and_quotients() {
        assert_eq!(product(3., 9., 2., -0.5, 0., 0.), 1);
        assert_eq!(quotient(-0.5, 1.5, 0.5, 0.25, 0., 0.), 1);
        assert_eq!(product(1., 8., 1., 2_f64.powi(80), 0., 0.), 1);
        assert_eq!(quotient(3., 9., 3., 3., 0., 0.), 1);
        assert_eq!(product(10., 40., 10., 0.1, 0., 0.), 0);
        assert_eq!(quotient(1., 4., 1., 0.1, 0., 0.), 0);
    }

    #[test]
    fn rounded_products_and_translations_are_rejected() {
        let tiny = f64::from_bits(1);
        assert_eq!(quantum(tiny), -1074);
        assert_eq!(product(tiny, tiny, 0., 0.5, 0., 0.), 0);
        assert_eq!(product(1., 2., 1., f64::MAX, 0., 0.), 0);
        assert_eq!(quotient(1., 2., 1., 0., 0., 0.), 0);
        let offset = 2_f64.powi(53);
        assert_eq!(sum(-8., 0., 1., offset, offset, 0.), 1);
        assert_eq!(sum(0., 8., 1., offset, offset, 0.), 0);
        assert_eq!(sum(0., 8., 2., offset, offset, 0.), 1);
        assert_eq!(sum(1., 8., 1., offset, offset, 0.), 0);
    }
}
