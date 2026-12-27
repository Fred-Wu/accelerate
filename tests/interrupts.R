library(accelerate)

# R checks time limits at the same points as user interrupts. Use bounded
# inputs so a missing check fails the test without hanging the R process.
limited <- function(f, n) {
    on.exit(setTimeLimit(transient = TRUE))
    setTimeLimit(elapsed = 0.05, transient = TRUE)
    tryCatch(f(n), error = identity)
}

check <- function(f, n) {
    g <- accelerate(f)
    set.seed(42)
    expected <- f(10L)
    set.seed(42)
    stopifnot(identical(g(10L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    seed <- .Random.seed
    result <- limited(g, n)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              before["runs"] == 1,
              identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(.Random.seed, seed))
    set.seed(42)
    stopifnot(identical(g(10L), expected),
              accelerate:::loop_stats(g)[[1L]]["runs"] == 2)
}

check(function(n) {
    s <- 0
    for (i in seq_len(n)) s <- s + i
    s
}, 1000000000L)

check(function(n) {
    s <- 0
    repeat {
        s <- s + 1
        if (s < n) next
        break
    }
    s
}, 1000000000L)

# Interrupt a repeated update with a partial panel and a column remainder.
# The caller keeps the original matrix and the next call reuses the kernel.
local({
    update <- function(a, x, y, n) {
        for (k in seq_len(n))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[i] * y[j]
        a
    }
    a <- matrix(1, 1025L, 7L)
    x <- seq_len(nrow(a)) / 7
    y <- seq_len(ncol(a)) / 3
    g <- accelerate(update)
    run <- function(n) {
        force(n)
        g(a, x, y, n)
    }
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    expected <- update(a, x, y, 8L)
    stopifnot(identical(run(8L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(before["simd_elements"] == 1024 * 7 * 8,
                  before["reduction_tiles"] == if (R.version$arch == "x86_64") 512 else 128)
    result <- limited(run, 200000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              all(a == 1), before["runs"] == 1,
              identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(run(8L), expected))
    after <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(after["runs"] == 2, after["kernels"] == 1, after["retries"] == 0)

    # The register path can spend the entire time limit in one column.
    # Its pass loop must also poll, and discard all work on interruption.
    a <- matrix(1, 2L, 3L)
    x <- c(1, 2)
    y <- c(2, 3, 4)
    result <- limited(run, 300000000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              all(a == 1), identical(accelerate:::loop_stats(g)[[1L]], after),
              identical(run(3L), update(a, x, y, 3L)))
    # The successful retry uses the register path with pass-invariant inputs.
    recovered <- accelerate:::loop_stats(g)[[1L]]
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(after["register_columns"] == 0, recovered["register_columns"] == 3)
})

# The outer Rmath handler must propagate the timeout without retrying in R.
check(function(n) {
    s <- 0
    for (i in seq_len(n)) s <- s + runif(1)
    s
}, 100000000L)

# Interrupt a specialized update in a full group and in the remainder.
# With two columns, one outer header plus 65,535 passes places each
# interrupt poll on the final single step of a four-copy traversal.
# Even completed inner rectangles must not contribute to the failed call.
local(for (cols in c(5L, 2L)) {
    a <- matrix(1, 1L, cols)
    x <- matrix(1, 1L, if (cols == 2L) 65535L else 65538L)
    y <- matrix(1, cols, ncol(x))
    g <- accelerate(function(a, x, y, n) {
        for (batch in seq_len(n))
            for (k in seq_len(ncol(x)))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[j, k]
        a
    })
    run <- function(n) {
        force(n)
        g(a, x, y, n)
    }
    expected <- a + ncol(x)
    stopifnot(identical(run(1L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(before["fixed_updates"] == 1,
                  before["unrolled_by_4"] == as.integer(cols == 2L),
                  before["unrolled_by_2"] == as.integer(cols == 5L))
    result <- limited(run, 100000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              all(a == 1), identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(run(1L), expected), accelerate:::loop_stats(g)[[1L]]["kernels"] == 1)
})

# Interrupt a blocked triangular sweep after it has written pivot rows.
local({
    sweep <- function(a, b, passes) {
        for (s in seq_len(passes))
            for (k in nrow(a):1L)
                for (j in seq_len(ncol(b))) {
                    u <- b[k, j] / a[k, k]
                    b[k, j] <- u
                    if (k > 1L)
                        for (i in 1L:(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
                }
        b
    }
    a <- diag(385L) + 0.00001
    b <- matrix(1, 385L, 5L)
    g <- accelerate(sweep)
    run <- function(n) {
        force(n)
        g(a, b, n)
    }
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    expected <- sweep(a, b, 1L)
    for (trial in 1:3) stopifnot(identical(run(1L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(before["reduction_tiles"] > 0)
    result <- limited(run, 10000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              all(b == 1), identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(run(1L), expected), accelerate:::loop_stats(g)[[1L]]["kernels"] == 1)
})

# Interrupt overlapping reads and writes in both a range and a counted
# loop with a computed limit. Preserve the input and the cached kernel.
local(for (f in list(
    function(x, passes) {
        for (k in seq_len(passes))
            for (i in 1L:(length(x) - 1L)) x[i] <- x[i + 1L] * 0.5 + x[i]
        x
    },
    function(x, passes) {
        for (k in seq_len(passes)) {
            i <- 1L
            while (i <= length(x) - 1L) {
                j <- i + 1L
                x[i] <- x[j] * 0.5 + x[i]
                i <- i + 1L
            }
        }
        list(x, i, j)
    }
)) {
    x <- seq_len(4097L) / 7
    g <- accelerate(f)
    run <- function(n) {
        force(n)
        g(x, n)
    }
    expected <- f(x, 3L)
    # Warm the R wrapper and cached kernel before starting the short timer.
    warmups <- 3L
    for (i in seq_len(warmups)) stopifnot(identical(run(3L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(before["runs"] == warmups, before["kernels"] == 1, before["retries"] == 0)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(before["simd_elements"] == warmups * 4096 * 3)
    result <- limited(run, 500000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              identical(x, seq_len(4097L) / 7),
              identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(run(3L), expected))
    after <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(after["runs"] == warmups + 1L, after["kernels"] == 1, after["retries"] == 0)
})

# Interrupt a shared traversal after earlier column groups have written.
local({
    f <- function(a, x, n) {
        for (k in seq_len(n))
            for (j in 1L:ncol(a))
                for (i in 1L:nrow(a)) a[i, j] <- a[i, j] + sqrt(x[i])
        a
    }
    a <- matrix(1, 4097L, 9L)
    x <- seq_len(nrow(a)) / 7
    g <- accelerate(f)
    run <- function(n) {
        force(n)
        g(a, x, n)
    }
    expected <- f(a, x, 2L)
    for (warmup in 1:3) stopifnot(identical(run(2L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(before["jammed_by_4"] == 12, before["runs"] == 3)
    result <- limited(run, 100000L)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              all(a == 1), identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(run(2L), expected))
    after <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(after["kernels"] == 1, after["runs"] == 4, after["retries"] == 0)
})

# Interrupt a repeated row strip after warming the same kernel.
local({
    f <- function(x, n) {
        for (k in seq_len(n))
            for (i in seq_along(x)) x[i] <- x[i] * 0.99 + 1
        x
    }
    g <- accelerate(f)
    x <- numeric(1025L)
    run <- function(n) {
        force(n)
        g(x, n)
    }
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    expected <- f(x, 4L)
    for (trial in 1:3) stopifnot(identical(run(4L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    # R can report a short elapsed limit on a later poll. Keep the
    # bounded workload well beyond that interval on fast SIMD hosts.
    result <- limited(run, 5000000L)
    panels <- 3 * ceiling(length(x) / attr(before, "block_rows")$panel)
    stopifnot(before["update_panels"] == panels, inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              identical(x, numeric(1025L)), identical(before, accelerate:::loop_stats(g)[[1L]]),
              identical(run(4L), expected), accelerate:::loop_stats(g)[[1L]]["kernels"] == 1)
})

# Interrupt a repeated matrix update and a scaled product. Both
# must join every worker, discard partial writes and reuse the same kernel.
local({
    saved <- options(accelerate.threads = 2L)
    on.exit(options(saved))
    update <- function(a, x, y, n) {
        for (k in seq_len(n))
            for (j in seq_len(n))
                for (i in seq_len(n)) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        a
    }
    scaled <- function(a, x, y, n) {
        for (j in seq_len(n))
            for (i in seq_len(n)) {
                s <- 0
                for (k in seq_len(n)) s <- s + x[i, k] * y[k, j]
                a[i, j] <- (s + a[i, j]) / 2
            }
        a
    }
    # Keep enough work for multiple polls after the 50 ms deadline,
    # even on fast SIMD hosts where R reports a time limit later.
    n <- 2560L
    a <- matrix(1, n, n)
    x <- matrix(2, n, n)
    y <- matrix(3, n, n)
    small <- 193L
    a0 <- matrix(1, small, small)
    x0 <- matrix(2, small, small)
    y0 <- matrix(3, small, small)
    for (f in list(update, scaled)) {
        g <- accelerate(f)
        run <- function(m) g(a, x, y, m)
        expected <- g(a0, x0, y0, small)
        stopifnot(identical(g(a0, x0, y0, small), expected))
        before <- accelerate:::loop_stats(g)[[1L]]
        if (R.version$arch %in% c("aarch64", "arm64", "x86_64"))
            stopifnot(before["packed_panels"] > 0)
        interrupted <- limited(run, n)
        stopifnot(inherits(interrupted, "error"),
                  conditionMessage(interrupted) == gettext("reached elapsed time limit", domain = "R"),
                  identical(before, accelerate:::loop_stats(g)[[1L]]),
                  all(a == 1), all(x == 2), all(y == 3), identical(g(a0, x0, y0, small), expected))
    }
})

# The guard reads both axes, so the scan visits 65536 * 8192 pairs
# before the first output store.
# A caught condition must leave the kernel before the ordinary traversal.
local({
    f <- function(a, x, y, flags, n) {
        for (j in seq_len(n))
            for (k in seq_along(y))
                if (flags[j] > 0 && y[k] > 0) {
                    v <- 2 * y[k]
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k] * v
                }
        a
    }
    g <- accelerate(f)
    a <- matrix(1, 16L, 65536L)
    x <- matrix(1, 16L, 8192L)
    y <- rep(1, ncol(x))
    flags <- rep(1, ncol(a))
    run <- function(n) g(a, x, y, flags, n)
    expected <- run(17L)
    stopifnot(all(expected[, 1:17] == 1 + 2 * length(y)))
    before <- accelerate:::loop_stats(g)[[1L]]
    if (R.version$arch %in% c("aarch64", "arm64", "x86_64"))
        stopifnot(before["packed_panels"] > 0)
    result <- limited(run, ncol(a))
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              identical(before, accelerate:::loop_stats(g)[[1L]]), all(a == 1),
              identical(run(17L), expected))
})
