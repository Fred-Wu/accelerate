library(accelerate)

local({
    saved <- options(accelerate.threads = 2L, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    stats <- function(f) Reduce(`+`, accelerate:::loop_stats(f))
    check <- function(f, g, args, panels = TRUE) {
        expected <- do.call(f, args)
        before <- stats(g)
        result <- do.call(g, args)
        delta <- stats(g) - before
        stopifnot(same(result, expected), delta["runs"] == 1, delta["retries"] == 0,
                  (delta["packed_panels"] > 0) == (paired && panels))
        delta
    }
    # Reuse one kernel across short and empty reductions, register tails,
    # in-place reads, and the transition to a deeper reduction.
    product <- function(a, x, y, alpha) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- -0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                v <- alpha * s
                a[i, j] <- v - a[i, j] / (1 + abs(s))
            }
        list(a, i, j, k, s, v)
    }
    m <- 131L
    n <- 129L
    a <- matrix(cos(seq_len(m * n)), m)
    g <- accelerate(product)
    for (p in c(1L, 0L, 3L, 5L, 7L, 8L, 12L, 2L)) {
        x <- matrix(sin(seq_len(m * p)), m, p)
        y <- matrix(cos(seq_len(p * n)), p, n)
        check(product, g, list(a, x, y, 0.5), p > 0L)
    }
    # Cross the shared panel threshold on the same kernel. The input changes
    # between calls and both the final row strip and column group have tails.
    local({
        host <- attr(accelerate:::loop_stats(g)[[1L]], "block_rows")
        lanes <- if (R.version$arch == "x86_64") 8L else 12L
        rows <- 16L * lanes + 1L
        cols <- 257L
        out <- matrix(1, rows, cols)
        for (depth in c(128L, 127L, 259L, 128L)) {
            lhs <- matrix(sin(seq_len(rows * depth) + out[1L]), rows)
            rhs <- matrix(cos(seq_len(cols * depth)), depth)
            delta <- check(product, g, list(out, lhs, rhs, 0.5))
            if (depth < 128L) stopifnot(delta["shared_panels"] == 0)
            if (paired && host$dense_depth >= 128L && depth == 128L &&
                17L * lanes * depth <= host$packed_cells)
                stopifnot(delta["shared_panels"] == 1)
            out <- out + 1
        }
        bad <- lhs
        bad[rows, depth] <- NA_real_
        before <- stats(g)
        stopifnot(same(g(out, bad, rhs, 0.5), product(out, bad, rhs, 0.5)),
                  stats(g)["retries"] == before["retries"] + 1,
                  stats(g)["shared_panels"] == before["shared_panels"])
        check(product, g, list(out, -lhs, rhs, 0.5))
    })
    # A wide, shallow rectangle can fit more than 1,024 columns per
    # batch. Reuse the transposed kernel for a deeper, multi-panel fold.
    local({
        saved <- options("accelerate.numeric.mode")
        on.exit(options(saved))
        transposed <- function(a, x, y) {
            for (i in seq_len(nrow(a)))
                for (j in seq_len(ncol(a))) {
                    s <- 0
                    for (k in seq_len(nrow(x))) s <- s - y[j, k] * x[k, i]
                    a[i, j] <- 2 * s + a[i, j]
                }
            list(a, i, j, k, s)
        }
        run <- accelerate(transposed)
        for (depth in c(16L, 259L)) {
            rows <- 193L
            cols <- if (depth == 16L) 2049L else 257L
            lhs <- matrix(seq_len(rows * depth) %% 3L != 0L, depth)
            rhs <- matrix(as.double(seq_len(cols * depth) %% 5L), cols)
            out <- matrix(3, rows, cols)
            z <- t(lhs) %*% t(rhs)
            expected <- list(3 - 2 * z, rows, cols, depth, -z[rows, cols])
            for (mode in c("strict", "ordered", "relaxed")) {
                options(accelerate.numeric.mode = mode)
                before <- stats(run)
                stopifnot(identical(run(out, lhs, rhs), expected))
                delta <- stats(run) - before
                stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                          (delta["packed_panels"] > 0) == paired)
                host <- attr(accelerate:::loop_stats(run)[[1L]], "block_rows")
                if (depth == 16L && host$packed_cells >= 32768L && delta["workers"] > 0)
                    stopifnot(delta["packed_panels"] == 2)
            }
        }
    })
    # seq.int returns an endpoint on a tie. Its type matters both to
    # arithmetic using the counter and to bindings visible after the loop.
    for (first in list(1, 1L)) {
        f <- eval(bquote(function(a, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 0
                    for (k in seq.int(.(first), ncol(x), by = 1)) s <- s + x[i, k]
                    v <- k + 1L
                    a[i, j] <- s / v
                }
            list(a, k, v)
        }))
        h <- accelerate(f)
        for (width in c(1L, 3L, 1L)) {
            data <- matrix(1, m, width)
            before <- stats(h)
            stopifnot(same(h(a, data), f(a, data)))
            delta <- stats(h) - before
            stopifnot((delta["packed_panels"] > 0) == (paired && (width > 1L || is.integer(first))))
        }
    }
    zero <- function(a, x, end) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq.int(0L, end, by = 1L)) s <- s + x[i, k + 1L]
                a[i, j] <- s
            }
        list(a, k)
    }
    h <- accelerate(zero)
    stopifnot(same(h(a, x, 0), zero(a, x, 0)), same(h(a, x, 1), zero(a, x, 1)))

    # Widen integers and logical values only for a double product.
    for (w in list(matrix(seq_len(m * p), m), x > 0)) {
        check(product, g, list(a, w, y, 2))
        check(product, g, list(a, x, matrix(w[seq_len(p * n)], p), -0.25))
    }
    bad <- matrix(seq_len(m * p), m)
    bad[5L, 1L] <- NA_integer_
    before <- stats(g)
    stopifnot(same(g(a, bad, y, 1), product(a, bad, y, 1)),
              stats(g)["retries"] == before["retries"] + 1)
    check(product, g, list(a, x, y, 1))

    # One axis is absent from the reduction. The value after the fold
    # may still depend on both counters, the old cell, and other inputs.
    for (term in alist(x[i, k], u[k] * x[i, k], y[j, k], y[j, k] * u[k], u[k])) {
        f <- eval(bquote(function(a, x, y, u, b) {
            for (i in seq_len(nrow(a)))
                for (j in seq_len(ncol(a))) {
                    s <- 1
                    for (k in seq_along(u)) s <- s - .(term)
                    v <- s + b[i] / (j + k)
                    a[i, j] <- a[i, j] + v
                }
            list(a, s, i, j, k, v)
        }))
        h <- accelerate(f)
        check(f, h, list(a, x, t(y), c(2, -3), seq_len(m)))
    }

    # A repeated indexed update has a separate seed at each destination.
    update <- function(a, x, u) {
        for (k in seq_along(u))
            for (i in seq_len(nrow(a)))
                for (j in seq_len(ncol(a)))
                    a[i, j] <- a[i, j] - x[i, k] * u[k]
        list(a, i, j, k)
    }
    h <- accelerate(update)
    check(update, h, list(a, x, c(2, -3)), FALSE)
    wide <- matrix(sin(seq_len(m * 9L)), m)
    check(update, h, list(a, wide, cos(1:9)))

    # Physical axes can have different origins from the R counters.
    # Every loop order must pack the same shifted rectangle.
    for (order in list(c("i", "j", "k"), c("i", "k", "j"), c("j", "i", "k"),
                       c("j", "k", "i"), c("k", "i", "j"), c("k", "j", "i"))) {
        expr <- quote(a[i + 1L, j + 1L] <- a[i + 1L, j + 1L] +
                          x[i + 1L, k + 1L] * y[k + 1L, j + 1L])
        for (index in rev(order)) {
            expr <- substitute(for (counter in 0:39) body, list(counter = as.name(index), body = expr))
        }
        f <- eval(bquote(function(a, x, y) {
            .(expr)
            list(a, i, j, k)
        }))
        h <- accelerate(f)
        block <- a[1:40, 1:40]
        check(f, h, list(block, block, t(block)))
        check(f, h, list(block, matrix(seq_along(block), 40L), t(block)))
    }
    saved_input <- function(a, x, y) {
        for (k in 0:(ncol(x) - 1L))
            for (j in 0:(ncol(a) - 1L)) {
                u <- y[k + 1L, j + 1L]
                for (i in 0:(nrow(a) - 1L))
                    a[i + 1L, j + 1L] <- a[i + 1L, j + 1L] - u * x[i + 1L, k + 1L]
            }
        list(a, i, j, k, u)
    }
    h <- accelerate(saved_input)
    check(saved_input, h, list(a, x, y), FALSE)
    rhs <- matrix(cos(seq_len(n * 9L)), 9L)
    check(saved_input, h, list(a, wide, rhs))
    window <- function(a, x, y) {
        for (k in 1:ncol(x))
            for (j in 2:ncol(a))
                for (i in 2:nrow(a)) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    }
    h <- accelerate(window)
    check(window, h, list(a, x, y), FALSE)
    check(window, h, list(a, wide, rhs))

    # A grouped traversal uses physical row and column bounds, including
    # through a scalar tail and after a change in direction on a cached call.
    for (range in alist(1:nrow(x), seq.int(1, nrow(x), by = 1), seq(1L, nrow(x), by = 1L))) {
        f <- eval(bquote(function(a, x) {
            for (j in seq_along(a)) {
                s <- 0
                for (k in .(range)) s <- s + x[k, j]
                a[j] <- s / 2
            }
            list(a, s, j, k)
        }))
        delta <- check(f, accelerate(f), list(double(128L), a[1:7, 1:128]), FALSE)
        if (paired) stopifnot(delta["simd_elements"] == 128L * 7L)
    }
    columns <- function(a, x, first, last, lo, hi) {
        for (j in first:last) {
            s <- 0
            for (k in lo:hi) s <- s + x[k, j]
            v <- s / k + j
            a[j] <- v
        }
        list(a, s, v, j, k)
    }
    h <- accelerate(columns)
    args <- list(double(n), a)
    for (limits in list(c(2L, n, 3L, 9L), c(n, 2L, 3L, 9L), c(2L, n, 9L, 3L), c(3L, n, 2L, 8L))) {
        delta <- check(columns, h, c(args, as.list(limits)), FALSE)
        if (paired && limits[1L] == 2L && limits[3L] == 3L)
            stopifnot(delta["simd_elements"] == 128L * 7L)
    }

    # Compare with a larger control to account for single-core hosts.
    simple <- function(x, y) x + y
    more <- function(x, y) (x + y) / (1 + abs(x))
    small <- as.double(seq_len(530001L))
    big <- rep(small, 2L)
    control <- accelerate(simple)
    weighted <- accelerate(more)
    stopifnot(same(control(small, small), simple(small, small)), stats(control)["workers"] == 0,
              same(control(big, big), simple(big, big)),
              same(weighted(small, small), more(small, small)),
              (stats(weighted)["workers"] > 0) == (stats(control)["workers"] > 0))
    # Recheck the active bands on every call, including negative zero.
    plain <- function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) {
                s <- -0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                a[i, j] <- s
            }
        list(a, i, j, k, s)
    }
    h <- accelerate(plain)
    local({
        # The finite check of a left strip is shared across coefficient
        # groups. A later call must see a newly non-finite entry even
        # when an identity factor would otherwise skip that product.
        eye <- diag(192L)
        x <- matrix(1, 192L, 192L)
        out <- x - 1
        check(plain, h, list(out, x, eye))
        bad <- x
        bad[192L, 1L] <- Inf
        before <- stats(h)
        stopifnot(same(h(out, bad, eye), plain(out, bad, eye)),
                  stats(h)["retries"] == before["retries"] + 1)
        check(plain, h, list(out, eye, -x))

        # Worker boundaries must preserve all five complete column groups.
        lanes <- if (R.version$arch == "x86_64") 8L else 12L
        tall <- matrix(1, 1009L, 20L)
        lhs <- matrix(as.double(seq_len(1009L * 217L) %% 13L), 1009L)
        rhs <- matrix(as.integer(seq_len(217L * 20L) %% 5L), 217L)
        delta <- check(plain, h, list(tall, lhs, rhs))
        if (paired) stopifnot(delta["shared_panels"] == 0,
            delta["reduction_tiles"] == 5L * ceiling(nrow(tall) / lanes) * delta["packed_panels"])

        # Both rectangles qualify for shared packing when split by columns.
        # Removing one column makes the block taller than wide, so each
        # worker packs disjoint rows and the shared panel disappears.
        host <- attr(accelerate:::loop_stats(h)[[1L]], "block_rows")
        if (paired && host$dense_depth >= 128L && host$packed_cells >= 65536L) {
            lhs <- matrix(as.double(seq_len(257L * 128L) %% 13L), 257L)
            rhs <- matrix(seq_len(128L * 257L) %% 5L, 128L)
            for (cols in c(257L, 256L)) {
                delta <- check(plain, h, list(matrix(0, 257L, cols), lhs, rhs[, seq_len(cols)]))
                stopifnot(delta["packed_panels"] == 1,
                          delta["shared_panels"] == as.integer(cols == 257L))
            }
        }
    })
    size <- 43L
    d <- diag(size)
    z <- matrix(0, size, size)
    x <- matrix(sin(seq_along(z)), size)
    y <- matrix(cos(seq_along(z)), size)
    for (value in list(d, diag(seq_len(size) / 3), x * upper.tri(x), y * lower.tri(y),
                       x * (abs(row(x) - col(x)) <= 2), z, -z, x)) {
        check(plain, h, list(z, value, y))
        check(plain, h, list(z, x, value))
    }
    for (special in c(Inf, -Inf, NA_real_, NaN)) {
        bad <- y
        bad[1L, 2L] <- special
        before <- stats(h)
        stopifnot(same(h(z, d, bad), plain(z, d, bad)), same(h(z, bad, d), plain(z, bad, d)),
                  stats(h)["retries"] == before["retries"] + 2)
    }
    dense <- check(plain, h, list(z, x, t(x)))

    # Independent shifts change both the physical bounds and the proof
    # of symmetry. A shifted read of the destination can overlap a write.
    for (term in alist(x[i, k] * x[k + 1L, j], x[i, k] * x[j, k + 1L],
                       x[k + 1L, i - 1L] * y[j - 1L, k], x[i + 1L, k + 1L] * u[k],
                       u[k + 1L] * x[k, j + 1L], x[i - 1L, k] * y[k + 1L, j - 1L])) {
        f <- eval(bquote(function(a, x, y, u) {
            for (j in 2:42)
                for (i in 2:42) {
                    s <- 0
                    for (k in 1:42) s <- s + .(term)
                    a[i, j] <- s
                }
            list(a, s, i, j, k)
        }))
        check(f, accelerate(f), list(z, x, matrix(seq_along(x), size), seq_len(size)))
    }
    overlap <- function(a, x) {
        for (j in 2:42)
            for (i in 2:42) {
                s <- 0
                for (k in 1:42) s <- s + a[i - 1L, k + 1L] * x[k, j]
                a[i, j] <- s / 42
            }
        a
    }
    check(overlap, accelerate(overlap), list(x, y), FALSE)

    # The full square Gram product can mirror a completed triangle.
    # Different row and column limits must keep the rectangular product.
    gram <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- -0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * x[j, k]
                a[i, j] <- s
            }
        list(a, i, j, k, s)
    }
    h <- accelerate(gram)
    triangular <- check(gram, h, list(z, x))
    if (paired) stopifnot(triangular["reduction_tiles"] < dense["reduction_tiles"])
    check(gram, h, list(z[, -1L], x))
    deep <- matrix(sin(seq_len(size * 517L)), size)
    check(gram, h, list(z, deep))
    # A changed seed makes the two halves independent.
    different <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- a[i, j]
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * x[j, k]
                a[i, j] <- s
            }
        a
    }
    check(different, accelerate(different), list(y, x))
    invisible(NULL)
})
