library(accelerate)

# R's JIT can compile a wrapper on its second call and catch the elapsed
# time error during compilation. Compile the wrapper before warming the
# native kernel so the timer measures interruption of the running kernel.
interrupt_target <- function(f) compiler::cmpfun(accelerate(f))

# R checks time limits at the same points as user interrupts. Use bounded
# inputs so a missing check fails the test without hanging the R process.
limited <- function(f, n) {
    on.exit(setTimeLimit(transient = TRUE))
    setTimeLimit(elapsed = 0.05, transient = TRUE)
    tryCatch(f(n), error = identity)
}

check <- function(f, n) {
    g <- interrupt_target(f)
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
    g <- interrupt_target(update)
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
    g <- interrupt_target(function(a, x, y, n) {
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
    g <- interrupt_target(sweep)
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
    g <- interrupt_target(f)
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
    g <- interrupt_target(f)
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
    g <- interrupt_target(f)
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
    n <- 1536L
    a <- matrix(1, n, n)
    x <- matrix(2, n, n)
    y <- matrix(3, n, n)
    small <- 193L
    a0 <- matrix(1, small, small)
    x0 <- matrix(2, small, small)
    y0 <- matrix(3, small, small)
    for (f in list(update, scaled)) {
        g <- interrupt_target(f)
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

    # Only the guarded path can pack this conditional reduction. Descending
    # columns leave one cell for the original loop, too little work for
    # its own interrupt check to hide a missing check between batches.
    guarded <- function(a, x, y, add) {
        for (j in ncol(a):1L)
            for (i in seq_len(j)) {
                s <- a[i, j]
                for (k in seq_len(ncol(x)))
                    if (add) s <- s + y[k, j] / x[i, k] else s <- s - y[k, j] / x[i, k]
                a[i, j] <- s
            }
        a
    }
    g <- interrupt_target(guarded)
    run <- function(add, large = TRUE) {
        force(add)  # An unevaluated flag would keep the ordinary loop.
        if (large) g(a, x, y, add) else g(a0, x0, y0, add)
    }
    change <- upper.tri(a0, diag = TRUE) * (small * 3 / 2)
    stopifnot(identical(run(TRUE, large = FALSE), a0 + change))
    before <- accelerate:::loop_stats(g)[[1L]]
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    stopifnot(before["runs"] == 1, before["retries"] == 0,
              (before["packed_panels"] > 0) == paired)
    interrupted <- limited(run, TRUE)
    stopifnot(inherits(interrupted, "error"),
              conditionMessage(interrupted) == gettext("reached elapsed time limit", domain = "R"),
              identical(before, accelerate:::loop_stats(g)[[1L]]),
              all(a == 1), all(x == 2), all(y == 3),
              identical(run(FALSE, large = FALSE), a0 - change))
    after <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(after["runs"] == 2, after["kernels"] == 1, after["retries"] == 0,
              (after["packed_panels"] > before["packed_panels"]) == paired)
})
