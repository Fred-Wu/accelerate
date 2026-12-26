library(accelerate)

# Check R's result, including storage types and the final counter, and
# require a completed native invocation even for the shorter inputs.
check <- function(f, ...) {
    g <- accelerate(f)
    args <- list(...)
    expected <- do.call(f, args)
    actual <- do.call(g, args)
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(identical(expected, actual, num.eq = FALSE, single.NA = FALSE,
                        attrib.as.set = FALSE),
              counts["runs"] == 1, counts["retries"] == 0)
    invisible(g)
}

# The last visited position differs from the declared endpoint.
offset <- function(x, a, b, by) {
    s <- 0
    for (i in seq.int(a, b, by = by)) {
        s <- s + x[i - 1L] + x[1L + i]
    }
    list(s, i)
}
check(offset, as.double(1:8), 2L, 8L, 4L)
check(offset, as.double(1:8), 7L, 2L, -2L)
check(offset, as.double(1:8), 2, 7, 2)

check(function(x) {
    s <- 0
    for (i in seq.int(6, 1, by = -1)) s <- s + x[i]
    list(s, i)
}, as.double(1:6))

check(function(x) {
    s <- 0
    for (i in seq(0, 3, by = 0.5)) {
        if (i == 1 || i == 2) s <- s + x[i]
    }
    list(s, i)
}, c(2, 3))

# A single cached kernel chooses between the two paths for each new shape.
local({
    f <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) {
            if (i == 1L) next
            if (i > length(y)) break
            s <- s + y[i] - y[i - 1L]
        }
        list(s, i)
    }
    x <- 1:7
    g <- check(f, x, as.double(x))
    for (y in list(c(2, 7), numeric(), rep(2, 8))) {
        stopifnot(identical(g(x, y), f(x, y)))
    }
    stats <- accelerate:::loop_stats(g)[[1]]
    stopifnot(stats["kernels"] == 1, stats["runs"] == 4, stats["retries"] == 0)
})

check(function(x) {
    s <- 0
    for (j in seq_len(ncol(x) - 1L)) {
        for (i in seq.int(2L, nrow(x), by = 2L)) {
            s <- s + x[i - 1L, j + 1L] - x[i, j]
        }
    }
    s
}, matrix(1:24, 6L))

# A leading update runs before next or break. A trailing update is skipped
# if execution transfers first.
check(function(x) {
    k <- 0L
    s <- 0
    while (k < length(x)) {
        k <- k + 1L
        if (k == 2L) next
        if (k == 4L) break
        s <- s + x[k]
    }
    list(s, k)
}, 1:6)

check(function(x) {
    k <- 1L
    s <- 0
    skip <- TRUE
    while (k <= length(x)) {
        if (skip) {
            skip <- FALSE
            next
        }
        s <- s + x[k]
        k <- k + 2L
    }
    list(s, k)
}, 1:6)

check(function(x) {
    k <- 0
    s <- 0
    while (k < length(x)) {
        k <- k + 2
        s <- s + x[k]
    }
    list(s, k)
}, 1:6)

check(function(x) {
    k <- length(x) + 1L
    s <- 0
    repeat {
        k <- k - 1L
        s <- s + x[k]
        if (k == 1L) break
    }
    list(s, k)
}, 1:6)

check(function(x) {
    k <- 1L
    s <- 0
    repeat {
        if (k > length(x)) break
        s <- s + x[k]
        k <- k + 2L
    }
    list(s, k)
}, 1:8)

check(function(x) {
    k <- 1L
    s <- 0
    repeat {
        s <- s + x[k]
        k <- k + 2L
        if (k >= length(x)) break
    }
    list(s, k)
}, 1L)

# Changing the selector, an index vector or a branch invalidates a saved offset.
check(function(x, idx) {
    s <- 0
    for (i in seq_along(idx)) {
        s <- s + x[idx[i]] + x[idx[i]]
        idx[i] <- 1L
        s <- s + x[idx[i]]
    }
    list(s, idx)
}, c(10, 20, 30), c(3L, 2L, 1L))

check(function(x, idx) {
    s <- 0
    for (i in idx) {
        if (i < 1L || i > length(x)) next
        s <- s + x[i] + x[i]
    }
    s
}, c(4, 6), c(1L, 0L, 3L, 2L))

check(function(x, link) {
    i <- 1L
    s <- 0
    while (i > 0L && i <= length(x)) {
        s <- s + x[i]
        i <- link[i]
        if (i >= 1L && i <= length(x)) s <- s + x[i]
    }
    s
}, c(1, 2, 3), c(3L, 0L, 2L))

# Out-of-bounds reads that are reached still retry in R. Partially
# accumulated results must not leak into that retry.
local({
    f <- function(x, idx) {
        y <- numeric(length(idx))
        for (i in seq_along(idx)) {
            y[i] <- y[i] + x[idx[i]]
            idx[i] <- idx[i] + 1L
            y[i] <- y[i] + x[idx[i]]
        }
        y
    }
    g <- accelerate(f)
    x <- c(1, 3, 7)
    idx <- c(1L, 2L, 3L)
    stopifnot(identical(g(x, idx), f(x, idx)), accelerate:::loop_stats(g)[[1]]["retries"] == 1)
})

# A missing integer and an overflowing sum must both fail the combined
# position test, even with the largest positive integer offset.
local({
    f <- function(x, idx) {
        s <- 0
        for (i in seq_along(idx)) s <- s + x[idx[i] + 2147483647L]
        s
    }
    x <- c(3, 5)
    g <- check(f, x, c(-2147483646L, -2147483645L))
    observe <- function(fun, idx) {
        warnings <- character()
        value <- withCallingHandlers(fun(x, idx), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, warnings)
    }
    for (idx in list(NA_integer_, 1L, -2147483647L)) {
        stopifnot(identical(observe(f, idx), observe(g, idx)))
    }
    stopifnot(accelerate:::loop_stats(g)[[1L]]["retries"] == 3)
})

check(function(x, start, end) {
    s <- 0
    for (j in seq_along(start)) {
        for (k in start[j]:end[j]) s <- s + x[k]
    }
    list(s, j, k)
}, 1:8, c(1L, 6L), c(4L, 5L))

# Updating the limit changes the number of iterations.
check(function(x, end) {
    k <- 1L
    s <- 0
    while (k <= end) {
        s <- s + x[k]
        end <- end - 1L
        k <- k + 1L
    }
    list(s, k, end)
}, as.double(1:5), 9L)

# A double signature can move between the counted and general native loops.
local({
    f <- function(x, i, limit) {
        s <- 0
        while (i < limit) {
            if (i == 1 || i == 3) s <- s + x[i]
            i <- i + 1
        }
        list(s, i)
    }
    x <- c(6, 5, 4)
    g <- check(f, x, 1, 4)
    for (i in c(1.5, 1)) {
        stopifnot(identical(f(x, i, 4.5), g(x, i, 4.5)))
    }
    stats <- accelerate:::loop_stats(g)[[1]]
    stopifnot(stats["kernels"] == 1, stats["runs"] == 3, stats["retries"] == 0)
})

# Equal floating-point zeros have different reciprocals. A step reaching
# the endpoint keeps its computed sign. Two zero endpoints return 'to'.
local({
    walk <- function(a, b, by) {
        for (i in seq(a, b, by = by)) v <- 1 / i
        list(i, v)
    }
    walk_int <- function(a, b, by) {
        for (i in seq.int(a, b, by = by)) v <- 1 / i
        list(i, v)
    }
    zeros <- 1 / c(-Inf, Inf)
    for (f in list(walk, walk_int)) {
        g <- accelerate(f)
        for (b in zeros) {
            for (a in c(-1, 1, zeros)) {
                by <- if (a > 0) -0.5 else 0.5
                stopifnot(identical(f(a, b, by), g(a, b, by), num.eq = FALSE))
            }
        }
        stats <- accelerate:::loop_stats(g)[[1L]]
        stopifnot(stats["runs"] == 8, stats["retries"] == 0)
    }
})

local({
    old <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old))
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    # Duplicate destinations in one pair need source order. A duplicate
    # across pairs can consume the preceding pair's committed result.
    scatter <- function(x, y, r) {
        for (i in seq_along(r)) y[r[i]] <- y[r[i]] + x[i] * 2L
        list(y, i)
    }
    x <- 1:9
    for (y in list(x, x / 2)) {
        g <- accelerate(scatter)
        for (r in list(9:1, c(1:4, 3L, 3L, 2:4), rep(1:3, 3L), as.double(9:1))) {
            before <- stats(g)
            stopifnot(identical(g(x, y, r), scatter(x, y, r)))
            d <- stats(g) - before
            expected <- if (!packed) 0 else if (r[5L] == r[6L]) 4 else 8
            stopifnot(d["runs"] == 1, d["retries"] == 0, d["simd_elements"] == expected)
        }
    }
    # Both coordinates are indirect. Check reverse order, shifted reads,
    # missing indices and a bad row that still lies in the flat storage.
    matrix_update <- function(x, y, r, h) {
        i <- length(h)
        while (i >= 1L) {
            y[r[i + 1L], h[i]] <- y[r[i + 1L], h[i]] + x[i]
            i <- i - 1L
        }
        list(y, i)
    }
    y <- matrix(1:18, 3L)
    r <- rep(1:3, length.out = 10L)
    h <- rep(c(1, 2, 3), 3L)
    g <- check(matrix_update, x, y, r, h)
    if (packed) stopifnot(stats(g)["simd_elements"] == 8)
    for (bad in list(NA_integer_, 4L, 0L, -1L, 1.5)) {
        v <- r
        v[4L] <- bad
        expected <- try(matrix_update(x, y, v, h), silent = TRUE)
        actual <- try(g(x, y, v, h), silent = TRUE)
        if (inherits(expected, "try-error")) stopifnot(inherits(actual, "try-error"))
        else stopifnot(identical(actual, expected))
        stopifnot(identical(y, matrix(1:18, 3L)))
    }
    stopifnot(identical(g(x, y, r, h), matrix_update(x, y, r, h)))
    # A fixed cell and a gathered input use different registers.
    gather <- function(x, y, r) {
        for (i in seq_along(r)) y[1L] <- y[1L] + x[r[i]]
        y
    }
    g <- check(gather, x, numeric(2L), 9:1)
    if (packed) stopifnot(stats(g)["simd_elements"] == 8)
    # Changing index data and mixed reads of a destination may depend
    # on earlier stores in the same pair.
    change <- function(y, r) {
        for (i in seq_len(length(r) - 1L)) {
            r[i + 1L] <- r[i]
            y[r[i]] <- y[i] + 1
        }
        list(r, y)
    }
    g <- check(change, as.double(x), 9:1)
    stopifnot(stats(g)["simd_elements"] == 0)
})
