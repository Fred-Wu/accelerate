//! Cache budgets are hints for loop scheduling. All row counts remain
//! powers of two and are independent of the bounds checks in generated code.
use std::sync::LazyLock;

pub(crate) struct Tuning {
    pub panel: i64,
    pub passes: i64,
    pub stream: i64,
    pub dots: i64,
    pub revisit: i64,
    pub transpose: i64,
}

pub(crate) static HOST: LazyLock<Tuning> = LazyLock::new(|| {
    unsafe extern "C" {
        fn accelerate_cache_bytes(level: i32) -> i64;
    }
    // SAFETY: the C shim returns byte counts only and never calls R.
    let (l1, l2) = unsafe { (accelerate_cache_bytes(1), accelerate_cache_bytes(2)) };
    Tuning::new(l1, l2)
});

impl Tuning {
    fn new(l1: i64, l2: i64) -> Self {
        // Reduce irregular or shared cache reports to conservative powers
        // of two. Unknown sizes preserve the portable traversal.
        let capacity = |bytes: i64, default: i64| {
            if (8192..=1 << 30).contains(&bytes) {
                1i64 << bytes.ilog2()
            } else {
                default
            }
        };
        let l1 = capacity(l1, 65536);
        let l2 = capacity(l2, 1 << 20);
        Self {
            // Four destination columns and room for the inputs.
            panel: (l1 / 64).clamp(128, 512),
            // Bound the working set of strided passes over a row pair.
            passes: (l1 / 1024).clamp(8, 32),
            // A full column sweep can reuse a vector in L2.
            stream: (l2 / 8).clamp(4096, 32768),
            // A 4 x 4 dot tile streams eight columns.
            dots: (l1 / 64).clamp(256, 2048),
            // Clamp the reverse traversal to a fraction of shared L2.
            revisit: (l2 / 128).clamp(1024, 8192),
            transpose: (l1 / 1024).clamp(16, 32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_budgets() {
        let small = Tuning::new(16384, 131072);
        assert_eq!(small.passes, 16);
        assert_eq!(
            (
                small.panel,
                small.stream,
                small.dots,
                small.revisit,
                small.transpose
            ),
            (256, 16384, 256, 1024, 16)
        );
        assert_eq!(Tuning::new(49152, 0).dots, 512);
        assert_eq!(Tuning::new(131072, 1 << 24).dots, 2048);
        let unknown = Tuning::new(-1, i64::MAX);
        assert_eq!(unknown.passes, 32);
        assert_eq!(
            (
                unknown.panel,
                unknown.stream,
                unknown.dots,
                unknown.revisit,
                unknown.transpose
            ),
            (512, 32768, 1024, 8192, 32)
        );
    }
}
