#include <cstdint>
#include <cstddef>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32) && defined(__x86_64__)
#include <cpuid.h>
#endif

// Read once when a numerical traversal first needs a cache budget.
extern "C" std::int64_t accelerate_cache_bytes(int level) {
#if defined(__APPLE__)
    std::uint64_t bytes = 0;
    std::size_t size = sizeof(bytes);
    const char* key = level == 1 ? "hw.l1dcachesize" : "hw.l2cachesize";
    if (sysctlbyname(key, &bytes, &size, nullptr, 0) == 0) return bytes;
#elif defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE) && defined(_SC_LEVEL2_CACHE_SIZE)
    return sysconf(level == 1 ? _SC_LEVEL1_DCACHE_SIZE : _SC_LEVEL2_CACHE_SIZE);
#elif defined(_WIN32) && defined(__x86_64__)
    // Rtools GNU x86-64. Prefer AMD's extended deterministic cache leaf.
    unsigned leaf = __get_cpuid_max(0x80000000, nullptr) >= 0x8000001d ? 0x8000001d : 4;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned a, b, c, d;
        if (!__get_cpuid_count(leaf, i, &a, &b, &c, &d) || !(a & 31)) break;
        if (((a >> 5) & 7) != unsigned(level) || (a & 31) == 2) continue;
        if (c >= (1u << 20)) break;
        return std::int64_t(c + 1) * ((b & 4095) + 1) *
            (((b >> 12) & 1023) + 1) * ((b >> 22) + 1);
    }
#endif
    return 0;
}
