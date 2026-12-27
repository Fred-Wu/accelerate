library(accelerate)

local({
    saved <- options(accelerate.numeric.mode = "strict", accelerate.threads = 1L)
    on.exit(options(saved))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)
    verify <- function(f, args, packed = TRUE) {
        g <- accelerate(f)
        expected <- do.call(f, args)
        result <- do.call(g, args)
        st <- stats(g)
        stopifnot(same(result, expected), st["runs"] == 1, st["retries"] == 0,
                  (st["packed_panels"] > 0) == (paired && packed))
        g
    }

    data <- function(m, n, k) {
        list(matrix(cos(seq_len(m * n)), m, n), matrix(sin(seq_len(m * k)), m, k),
             matrix(cos(seq_len(n * k)), k, n), 1.25, -0.25)
    }
    args <- data(39L, 41L, 37L)
    # The fast path must compute the same expression whether its result
    # is assigned to a temporary or used directly in the indexed store.
    for (rhs in alist(s, alpha * s, s + beta * a[i, j], alpha * s + beta * a[i, j],
                      alpha - s / beta, s * s - (s + i) / (j + k), s / (1 + abs(s)))) {
        for (named in c(FALSE, TRUE)) {
            result <- if (named) bquote({ v <- .(rhs); a[i, j] <- v }) else bquote(a[i, j] <- .(rhs))
            bindings <- if (named) quote(list(a, i, j, k, s, v)) else quote(list(a, i, j, k, s))
            f <- eval(bquote(function(a, x, y, alpha, beta) {
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) {
                        s <- 0
                        for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                        .(result)
                    }
                .(bindings)
            }))
            h <- verify(f, args)
            if (paired) stopifnot(stats(h)["simd_elements"] == 39 * 41 * 37)
        }
    }

    # Preserve the previous destination until the final depth panel.
    # The final running sum, named intermediates and all counters escape.
    product <- function(a, x, y, alpha, beta) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- a[i, j]
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                v <- alpha * s
                w <- v + beta * a[i, j]
                a[i, j] <- w
            }
        list(a, i, j, k, s, v, w)
    }
    deep <- data(69L, 43L, 517L)
    options(accelerate.threads = 2L)
    g <- verify(product, deep)
    if (paired) stopifnot(stats(g)["packed_panels"] > 1)
    # A narrow rectangle can reuse its coefficients past both row limits.
    # Crossing the depth limit also switches on partial sums. Check the
    # original destination, local values and panel counts on the same plan.
    if (paired) {
        host <- attr(accelerate:::loop_stats(g)[[1L]], "block_rows")
        boundary <- function(m, k, panels) {
            args <- data(m, 29L, k)
            before <- stats(g)
            stopifnot(same(do.call(g, args), do.call(product, args)))
            delta <- stats(g) - before
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      delta["packed_panels"] == panels)
        }
        boundary(257L, host$dense_depth, 1L)
        boundary(257L, host$dense_depth + 1L,
                 if (host$packed_cells >= 257L * 29L) 2L else 4L)
        boundary(2049L, 16L, if (host$packed_cells >= 2049L * 29L) 1L else 2L)
    }
    for (case in list(data(5L, 3L, 0L), data(39L, 41L, 1L), data(8L, 17L, 9L), args)) {
        before <- stats(g)
        stopifnot(same(do.call(g, case), do.call(product, case)))
        delta <- stats(g) - before
        stopifnot(delta["runs"] == 1, delta["retries"] == 0, delta["kernels"] == 0,
                  (delta["packed_panels"] > 0) == (paired && identical(case, args)))
    }
    bad <- args
    bad[[1L]][39L, 41L] <- NA_real_
    before <- stats(g)
    stopifnot(same(do.call(g, bad), do.call(product, bad)),
              stats(g)["retries"] > before["retries"],
              same(do.call(g, args), do.call(product, args)))
    for (mode in c("ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        before <- stats(g)
        stopifnot(isTRUE(all.equal(do.call(g, args), do.call(product, args), tolerance = 1e-11)))
        delta <- stats(g) - before
        stopifnot(delta["runs"] == 1, delta["retries"] == 0, (delta["packed_panels"] > 0) == paired)
    }
    options(accelerate.numeric.mode = "strict")

    # Input axes, term order, index origins and output arithmetic are
    # independent. Scalar definitions remain visible on return.
    for (shift in list(1L, 1)) {
        shifted <- eval(bquote(function(a, x, y, scale, bias) {
            for (i in 0:(nrow(a) - 1L))
                for (j in 0:(ncol(a) - 1L)) {
                    s <- -0.5
                    for (k in 0:(nrow(x) - 1L)) {
                        p <- k + .(shift)
                        u <- x[p, i + 1L]
                        v <- y[j + 1L, p]
                        s <- s - v * u
                    }
                    z <- s * scale[i + 1L] + bias[j + 1L]
                    a[i + 1L, j + 1L] <- z + a[i + 1L, j + 1L]
                }
            list(a, i, j, k, s, p, u, v, z)
        }))
        verify(shifted, list(args[[1L]], t(args[[2L]]), t(args[[3L]]), 1:39, cos(1:41)))
    }
    triangle <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(j)) {
                s <- 0
                for (k in seq_len(ncol(x))) {
                    s <- s + x[i, k] * y[j, k]
                    s <- s + y[i, k] * x[j, k]
                }
                v <- s / 2
                a[i, j] <- v
                a[j, i] <- v
            }
        list(a, i, j, k, s, v)
    }
    square <- data(43L, 43L, 39L)
    verify(triangle, list(square[[1L]], square[[2L]], t(square[[3L]])))

    # Four adjacent column results, odd tails and a zero-trip inner loop.
    columns <- function(a, x, y, alpha) {
        for (j in seq_along(a)) {
            s <- 0
            for (i in seq_len(nrow(x))) s <- s + x[i, j] * y[i]
            v <- alpha * s - a[j]
            a[j] <- v / j
        }
        list(a, s, v, i, j)
    }
    for (n in c(8L, 9L)) {
        for (m in c(0L, 7L, 12L)) {
            x <- matrix(sin(seq_len(n * m)), m, n)
            h <- verify(columns, list(cos(seq_len(n)), x, sin(seq_len(m)), 1.25), FALSE)
            if (paired) stopifnot(stats(h)["simd_elements"] >= 8 * m)
        }
    }

    # Reading a different output cell creates a dependence. A scalar
    # carried from one output to the next has the same constraint.
    dependent <- function(a, x, y) {
        v <- 0
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                v <- v / 2 + s
                a[i, j] <- v
            }
        list(a, v, s)
    }
    verify(dependent, args[1:3], FALSE)
    cross <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                a[i, j] <- s + a[j, i]
            }
        a
    }
    verify(cross, square[1:3], FALSE)

    # A failed arithmetic check must retry in R with the original data.
    overflow <- function(a, x, y, n) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                v <- n + i + j
                a[i, j] <- v * s
            }
        list(a, s, v)
    }
    h <- verify(overflow, c(args[1:3], 1L))
    n <- .Machine$integer.max - 79L
    capture <- function(f) {
        messages <- character()
        result <- withCallingHandlers(do.call(f, c(args[1:3], n)), warning = function(w) {
            messages <<- c(messages, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(result, messages)
    }
    expected <- capture(overflow)
    stopifnot(length(expected[[2L]]) == 1L, same(capture(h), expected), stats(h)["retries"] == 1)

    a <- args[[1L]]
    x <- args[[2L]]
    y <- args[[3L]]
    alpha <- args[[4L]]
    beta <- args[[5L]]
    code <- accelerate:::prepare_loop(body(product)[[2L]], NULL, environment())
    eval(code, envir = environment())
    stopifnot(same(list(a, i, j, k, s, v, w), do.call(product, args)))
})
