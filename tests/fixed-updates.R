library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    stats <- function(f) accelerate:::loop_stats(f)[[1L]]
    equal <- function(a, b) identical(a, b, num.eq = FALSE)
    updates <- list(
        function(a, x, y, n, p) {
            for (k in seq_len(ncol(x)))
                for (j in seq_len(p))
                    for (i in seq_len(n)) a[i, j] <- a[i, j] + x[i, k] * y[j, k]
            list(a, i, j, k)
        },
        function(a, x, y, n, p) {
            for (k in seq_len(ncol(x)))
                for (j in seq_len(p))
                    for (i in seq_len(n)) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
            list(a, i, j, k)
        }
    )

    for (layout in seq_along(updates)) {
        f <- updates[[layout]]
        for (n in 1:4) for (p in 1:16) {
            g <- accelerate(f)
            # Change dimensions and physical strides, then return to the
            # original shape with a different pass count. Reuse one kernel.
            run <- function(r, cols, passes, pad = 0L) {
                force(r)
                force(cols)
                a <- matrix(seq_len((r + pad) * cols) / 5, r + pad)
                x <- matrix(seq_len((r + pad) * passes) / 7, r + pad)
                y <- matrix(seq_len((cols + pad) * passes) / 11, cols + pad)
                if (layout == 2L) y <- t(y)
                before <- stats(g)
                stopifnot(equal(g(a, x, y, r, cols), f(a, x, y, r, cols)))
                delta <- stats(g) - before
                fixed <- packed && cols == p && r == n && pad == 0L
                grouped <- packed && r <= 2L && (cols <= 16L || layout == 2L)
                cells <- (r - r %% 2L) * cols
                if (r %% 2L && fixed) cells <- cells + cols - cols %% 2L
                if (r == 1L && grouped && !fixed) cells <- cols - cols %% 4L
                stopifnot(delta["fixed_updates"] == as.integer(fixed),
                          delta["simd_elements"] == if (packed) cells * passes else 0,
                          delta["register_columns"] == if (fixed || grouped) cols else 0)
            }
            run(n, p, 7L)
            run(n, p + 1L, 9L)
            run(5L - n, p, 11L)
            run(n, p, 7L, 1L)
            run(n, p, 1L)
            stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 5,
                      stats(g)["retries"] == 0)
        }

        # Both complete pass groups and every remainder share one kernel.
        # A cancellation across group boundaries exposes any regrouping.
        g <- accelerate(f)
        a <- matrix(c(-1, -0), 1L)
        for (passes in 1:12) {
            x <- matrix(rep(c(1e16, 1, -1e16, 1), length.out = passes), 1L)
            y <- matrix(rep(c(1, -1), passes), 2L)
            if (layout == 2L) y <- t(y)
            stopifnot(equal(g(a, x, y, 1L, 2L), f(a, x, y, 1L, 2L)))
        }
        stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 12,
                  stats(g)["unrolled_by_4"] == as.integer(packed),
                  stats(g)["unrolled_by_2"] == 0,
                  stats(g)["fixed_updates"] == if (packed) 12 else 0,
                  stats(g)["simd_elements"] == if (packed) 2 * sum(1:12) else 0)

        # Fail in each remaining pass, with and without a full group.
        before <- stats(g)
        for (passes in c(3L, 7L)) {
            x <- matrix(seq_len(passes) / 7, 1L)
            y <- matrix(seq_len(2L * passes) / 11, 2L)
            if (layout == 2L) y <- t(y)
            for (k in (passes - 2L):passes) {
                bad <- x
                bad[1L, k] <- NA_real_
                stopifnot(equal(g(a, bad, y, 1L, 2L), f(a, bad, y, 1L, 2L)))
            }
        }
        delta <- stats(g) - before
        stopifnot(delta["retries"] == 6, delta["runs"] == 0,
                  delta["simd_elements"] == 0, delta["fixed_updates"] == 0)

        # A three-row update pairs the third row across columns and spans
        # several tiles. A late NaN must discard the earlier stores. The
        # stride of y[k,j] may exceed the pass count even on the fast path.
        g <- accelerate(f)
        a <- matrix(seq_len(33L) / 7, 3L)
        keep <- a + 0
        x <- matrix(seq_len(21L) / 9, 3L)
        y <- matrix(seq_len(77L) / 13, 11L)
        if (layout == 2L) y <- rbind(t(y), rep(NA_real_, 11L))
        stopifnot(equal(g(a, x, y, 3L, 11L), f(a, x, y, 3L, 11L)))
        before <- stats(g)
        bad <- x
        bad[3L, 7L] <- NaN
        late <- y
        if (layout == 1L) late[11L, 7L] <- NA_real_ else late[7L, 11L] <- NA_real_
        stopifnot(equal(g(a, bad, y, 3L, 11L), f(a, bad, y, 3L, 11L)),
                  equal(g(a, x, late, 3L, 11L), f(a, x, late, 3L, 11L)),
                  equal(keep, a), stats(g)["retries"] == 2,
                  stats(g)["fixed_updates"] == before["fixed_updates"],
                  before["fixed_updates"] == as.integer(packed),
                  equal(g(a, x, y, 3L, 11L), f(a, x, y, 3L, 11L)))

        # Cancellation crosses an interrupt poll. A fused multiply-add would
        # give a different first column in the one-pass case.
        g <- accelerate(f)
        a <- matrix(0, 1L, 5L)
        x <- matrix(1, 1L, 65538L)
        y <- matrix(1, 5L, ncol(x))
        y[, 65536L] <- 1e16
        y[, 65537L] <- -1e16
        if (layout == 2L) y <- t(y)
        stopifnot(equal(g(a, x, y, 1L, 5L), f(a, x, y, 1L, 5L)))
        a <- matrix(c(-1, -0, -1, -0, -1), 1L)
        x <- matrix(1 + 2^-27, 1L)
        y <- matrix(c(1 - 2^-27, -0, 1 - 2^-27, -0, 1 - 2^-27), 5L)
        if (layout == 2L) y <- t(y)
        # Five packed columns fit two copies. The strided layout needs
        # more loads and retains the original single pass body.
        stopifnot(equal(g(a, x, y, 1L, 5L), f(a, x, y, 1L, 5L)),
                  stats(g)["unrolled_by_2"] == as.integer(packed && layout == 1L),
                  stats(g)["unrolled_by_4"] == 0,
                  stats(g)["fixed_updates"] == if (packed) 2 else 0)

        # Fail in a vector lane and in the final scalar column. No partial
        # result or work counts may escape the retry.
        keep <- a
        before <- stats(g)
        for (j in c(2L, 5L)) {
            bad <- y
            bad[j] <- if (j == 2L) NaN else NA_real_
            stopifnot(equal(g(a, x, bad, 1L, 5L), f(a, x, bad, 1L, 5L)), equal(keep, a))
        }
        delta <- stats(g) - before
        stopifnot(delta["retries"] == 2, delta["runs"] == 0,
                  delta["fixed_updates"] == 0, delta["register_columns"] == 0,
                  delta["simd_elements"] == 0, equal(g(a, x, y, 1L, 5L), f(a, x, y, 1L, 5L)))

        # x may alias the original destination. It must be read from the
        # snapshot even after the private output has changed.
        y <- matrix(seq_len(25L) / 11, 5L)
        stopifnot(equal(g(a, a, y, 1L, 5L), f(a, a, y, 1L, 5L)), equal(keep, a))
    }
})

# Exercise the general register groups and a partial final group with
# different physical strides in each input, including both layouts at once.
local({
    update <- function(a, b, x, y, z, u, v, n) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(7L))
                for (i in seq_len(n))
                    a[i, j] <- a[i, j] * x[i, k] + y[j, k] - z[k, j] * u[i] + b[i, j] * v[j]
        list(a, b, i, j, k)
    }
    g <- accelerate(update)
    a <- matrix(seq_len(24L) / 13, 3L)
    x <- matrix(seq_len(36L) / 37, 4L)
    y <- matrix(seq_len(81L) / 11, 9L)
    z <- matrix(seq_len(70L) / 17, 10L)
    u <- c(1, 2)
    v <- seq_len(7L) / 7
    for (n in 1:2)
        stopifnot(identical(g(a, a, x, y, z, u, v, n), update(a, a, x, y, z, u, v, n),
                            num.eq = FALSE))
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(counts["kernels"] == 1, counts["runs"] == 2, counts["fixed_updates"] == 0)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(counts["register_columns"] == 14)
})

options(old_mode)
