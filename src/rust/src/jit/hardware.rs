//! Cache budgets are hints for loop scheduling. All row counts remain
//! powers of two and are independent of the bounds checks in generated code.
use std::sync::LazyLock;

pub(super) const MAX_BAND: i64 = 64;

pub(crate) struct Tuning {
    pub panel: i64,
    pub passes: i64,
    pub band: i64,
    pub depth: i64,
    pub dense_depth: usize,
    pub packed_cells: usize,
    pub columns: i64,
    pub shared_cells: Option<i64>,
    pub stream: i64,
    pub dots: i64,
    pub revisit: i64,
    pub transpose: i64,
}

pub(crate) static HOST: LazyLock<Tuning> = LazyLock::new(|| {
    let [l1, l2, l3] = cache_sizes();
    Tuning::new(l1, l2, l3)
});

#[cfg(target_os = "macos")]
fn cache_sizes() -> [i64; 3] {
    [c"hw.l1dcachesize", c"hw.l2cachesize", c"hw.l3cachesize"].map(|key| {
        let mut bytes = 0u64;
        let mut size = size_of::<u64>();
        // SAFETY: the key is NUL terminated and the output buffer has
        // the supplied capacity. A null new value makes this a read.
        let ok = unsafe {
            libc::sysctlbyname(
                key.as_ptr(),
                (&raw mut bytes).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if ok == 0 { bytes as i64 } else { 0 }
    })
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cache_sizes() -> [i64; 3] {
    [
        libc::_SC_LEVEL1_DCACHE_SIZE,
        libc::_SC_LEVEL2_CACHE_SIZE,
        libc::_SC_LEVEL3_CACHE_SIZE,
    ]
    // SAFETY: sysconf takes only a platform-defined integer selector.
    .map(|key| unsafe { libc::sysconf(key) })
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn cache_sizes() -> [i64; 3] {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    let mut sizes = [0; 3];
    // Use the extended deterministic cache leaf on AMD.
    let leaf = if __cpuid(0x8000_0000).eax >= 0x8000_001d {
        0x8000_001d
    } else if __cpuid(0).eax >= 4 {
        4
    } else {
        return sizes;
    };
    for index in 0..32 {
        let info = __cpuid_count(leaf, index);
        let level = (info.eax >> 5) & 7;
        match info.eax & 31 {
            0 => break,
            1 | 3 if (1..=3).contains(&level) && info.ecx < 1 << 20 => {
                let line = (info.ebx & 4095) + 1;
                let partitions = ((info.ebx >> 12) & 1023) + 1;
                let ways = (info.ebx >> 22) + 1;
                sizes[level as usize - 1] =
                    i64::from(line * partitions) * i64::from(ways) * i64::from(info.ecx + 1);
            }
            _ => {}
        }
    }
    sizes
}

#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", target_env = "gnu"),
    all(windows, target_arch = "x86_64")
)))]
fn cache_sizes() -> [i64; 3] {
    [0; 3]
}

impl Tuning {
    fn new(l1: i64, l2: i64, l3: i64) -> Self {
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
        let panel = (l1 / 64).clamp(128, 512);
        Self {
            panel,
            // Reserve one quarter of L2 for output and one eighth of
            // shared L3 for the pass input. A missing L3 adds no cap.
            columns: (l2 / (32 * panel)).clamp(16, 512),
            shared_cells: (l3 > l2 && l3 <= 1 << 30).then_some(capacity(l3, 0) / 64),
            // Bound the working set of strided passes over a row pair.
            passes: (l1 / 1024).clamp(8, 32),
            // Keep the square coefficient band within half the L1 cache.
            band: (1 << ((l1 / 16).ilog2() / 2)).clamp(8, MAX_BAND),
            // A tile streams at most 128 bytes per pass. Independent
            // dense products can use the full L1 strip budget. Leave
            // room for auxiliary data on the other packed schedules.
            depth: (l1 / 256).min(l2 / 1024).clamp(32, 256),
            dense_depth: (l1 / 128).min(l2 / 1024).clamp(32, 512) as usize,
            // Reserve half of L2 for packed coefficients and share it
            // between jobs on machines reporting a shared cache.
            packed_cells: (l2 / 16).clamp(4096, 1 << 18) as usize,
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
        let small = Tuning::new(16384, 131072, 0);
        assert_eq!(small.passes, 16);
        assert_eq!(small.dense_depth, 128);
        assert_eq!(Tuning::new(65536, 1 << 18, 0).dense_depth, 256);
        assert_eq!(Tuning::new(131072, 1 << 22, 0).dense_depth, 512);
        for (l1, band) in [
            (8192, 16),
            (16384, 32),
            (49152, 32),
            (65536, 64),
            (131072, 64),
        ] {
            let tuning = Tuning::new(l1, 0, 0);
            assert_eq!(tuning.band, band);
            assert!(tuning.band * tuning.band * 8 <= l1 / 2);
        }
        assert_eq!((small.columns, small.shared_cells), (16, None));
        let shared = Tuning::new(32768, 1 << 20, 12 << 20);
        assert_eq!((shared.columns, shared.shared_cells), (64, Some(131072)));
        assert_eq!(Tuning::new(32768, 1 << 20, 1 << 20).shared_cells, None);
        assert_eq!(Tuning::new(8192, 1 << 28, i64::MAX).columns, 512);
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
        assert_eq!(Tuning::new(49152, 0, 0).dots, 512);
        assert_eq!(Tuning::new(131072, 1 << 24, 0).dots, 2048);
        let unknown = Tuning::new(-1, i64::MAX, i64::MAX);
        assert_eq!(unknown.passes, 32);
        assert_eq!((unknown.columns, unknown.shared_cells), (64, None));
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
