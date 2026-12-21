library(accelerate)

local({
    counts <- function(g) accelerate:::loop_stats(g)[[1L]]
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    paired <- function(n) if (packed) n - n %% 2L else 0
    equal <- function(a, b) identical(a, b, num.eq = FALSE)

    # Reuse one kernel across changing lengths. Even lengths have no scalar
    # tail, so the packed loop must preserve the final R counter by itself.
    linear <- function(x, scale) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- x[i] * scale + 1
        list(out, i)
    }
    g <- accelerate(linear)
    total <- 0
    # The long case keeps packed values live across two interrupt checks.
    for (n in c(1L, 2L, 7L, 8L, 0L, 9L, 262145L)) {
        x <- as.double(seq_len(n))
        stopifnot(equal(g(x, 2), linear(x, 2)))
        total <- total + paired(n)
        stopifnot(counts(g)["simd_elements"] == total)
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == 6,
              counts(g)["retries"] == 1)

    # Fully paired, odd and reverse traversals retain the last scalar local.
    # An intermediate array read sees the assignment from the same iteration.
    reverse <- function(x, y) {
        a <- numeric(length(x))
        b <- numeric(length(x))
        for (i in length(x):1L) {
            delta <- x[i] - y[i]
            a[i] <- delta ^ 2
            b[i] <- -(a[i] + x[i]) / 2
            a[i] <- a[i] + 1
        }
        list(a, b, delta, i)
    }
    g <- accelerate(reverse)
    for (n in c(6L, 7L)) {
        x <- seq(-1, 2, length.out = n)
        y <- rev(x)
        stopifnot(equal(g(x, y), reverse(x, y)))
    }
    stopifnot(counts(g)["runs"] == 2, counts(g)["simd_elements"] == 2 * paired(6))

    # A shift on a separate input is safe. An aliased R argument retains its
    # initial value while the destination updates its own elements in place.
    shifted <- function(x, y) {
        for (i in 2L:length(x)) y[i] <- y[i] + x[i - 1L]
        y
    }
    g <- accelerate(shifted)
    x <- c(0, -0, 3, .Machine$double.xmin, 5, 6, 7)
    snapshot <- serialize(x, NULL)
    stopifnot(equal(g(x, x), shifted(x, x)), identical(serialize(x, NULL), snapshot),
              counts(g)["runs"] == 1, counts(g)["simd_elements"] == paired(6))

    columns <- function(x) {
        y <- matrix(0, nrow(x), ncol(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) y[i, j] <- x[i, j] * 2 - 1
        }
        list(y, i, j)
    }
    g <- accelerate(columns)
    x <- matrix(seq(-1, 1, length.out = 15L), 5L, 3L)
    stopifnot(equal(g(x), columns(x)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == 3 * paired(5))

    # The leading and trailing update forms have different exit counters.
    descending <- function(x) {
        y <- numeric(length(x))
        i <- length(x)
        while (i >= 1L) {
            y[i] <- x[i] / 2
            i <- i - 1L
        }
        list(y, i)
    }
    leading <- function(x) {
        y <- numeric(length(x))
        i <- 0
        repeat {
            i <- i + 1
            y[i] <- x[i] / 2
            if (i >= length(x)) break
        }
        list(y, i)
    }
    for (f in list(leading, descending)) {
        g <- accelerate(f)
        for (n in c(5L, 6L)) {
            x <- c(0, -0, Inf, -Inf, .Machine$double.xmin, 3)[seq_len(n)]
            stopifnot(equal(g(x), f(x)))
        }
        stopifnot(counts(g)["runs"] == 2,
                  counts(g)["simd_elements"] == paired(5) + paired(6))
    }

    # Failures in either lane or in the odd tail restore all outputs.
    ratio <- function(x) {
        y <- numeric(length(x))
        z <- numeric(length(x))
        for (i in seq_along(x)) {
            y[i] <- y[i] + 1
            z[i] <- x[i] / x[i]
            z[i] <- 2
        }
        list(y, z, i)
    }
    g <- accelerate(ratio)
    for (i in seq_len(5L)) {
        x <- rep(1, 5L)
        x[i] <- c(NA_real_, NaN, 0, Inf, 0)[i]
        stopifnot(equal(g(x), ratio(x)), counts(g)["retries"] == i,
                  counts(g)["simd_elements"] == 0)
    }

    # Dependence, skipped positions, calls, control flow and integer input
    # stay on the checked scalar path. Require actual native completion.
    x <- as.double(1:9)
    for (f in list(
        function(x) {
            for (i in 2L:length(x)) x[i] <- x[i - 1L] + x[i]
            x
        },
        function(x) {
            s <- 0
            for (i in seq_along(x)) {
                s <- s + x[i]
                x[i] <- s
            }
            x
        },
        function(x) {
            for (i in seq.int(1L, length(x), by = 2L)) x[i] <- x[i] * 2
            x
        },
        function(x) {
            for (i in seq_along(x)) x[i] <- sqrt(x[i])
            x
        },
        function(x) {
            for (i in seq_along(x)) {
                if (x[i] > 4) break
                x[i] <- x[i] - 1
            }
            list(x, i)
        }
    )) {
        g <- accelerate(f)
        stopifnot(equal(g(x), f(x)), counts(g)["runs"] == 1,
                  counts(g)["simd_elements"] == 0)
    }
    g <- accelerate(linear)
    x <- 1:8
    stopifnot(equal(g(x, 2), linear(x, 2)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == 0)

    # Direct console loops share the same compiler and caller assignments.
    x <- as.double(1:8)
    y <- numeric(length(x))
    accelerate(for (i in seq_along(x)) y[i] <- x[i] * 2 + 1)
    stopifnot(equal(y, x * 2 + 1), identical(i, length(x)))
})
