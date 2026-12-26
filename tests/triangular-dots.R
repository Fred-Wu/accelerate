library(accelerate)

local({
    saved <- options(accelerate.threads = 2L, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    close <- function(x, y) isTRUE(all.equal(x, y, tolerance = 1e-11))
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")

    # The same matrix supplies the completed rows and the next diagonal.
    # A failed pivot exits with the partially filled matrix still visible.
    upper <- function(a) {
        n <- nrow(a)
        for (j in seq_len(n)) {
            for (k in seq_len(j)) {
                s <- a[k, j]
                for (i in seq_len(k - 1L)) s <- s - a[i, k] * a[i, j]
                if (k < j) {
                    a[k, j] <- s / a[k, k]
                } else {
                    if (s <= 0) break
                    a[j, j] <- sqrt(s)
                }
            }
            if (s <= 0) break
            if (j < n) for (i in (j + 1L):n) a[i, j] <- 0
        }
        list(a, i, j, k, s)
    }
    lower <- function(a) {
        n <- nrow(a)
        for (j in 1L:n) {
            for (k in 1L:j) {
                s <- a[j, k]
                if (k > 1L) for (i in 1L:(k - 1L)) s <- s - a[j, i] * a[k, i]
                # Within 1:j the inclusive comparison selects only k == j.
                if (k >= j) a[k, k] <- sqrt(s) else a[j, k] <- s / a[k, k]
            }
            if (j < n) for (i in (j + 1L):n) a[j, i] <- 0
        }
        list(a, i, j, k, s)
    }
    n <- 169L
    x <- matrix(sin(seq_len(n * n)), n)
    a <- crossprod(x) / n + diag(n)
    for (f in list(upper, lower)) {
        g <- accelerate(f)
        for (size in c(17L, 64L, 65L, 160L, 169L)) {
            b <- a[seq_len(size), seq_len(size)]
            before <- stats(g)
            stopifnot(same(g(b), f(b)), stats(g)["retries"] == 0,
                      (stats(g)["packed_panels"] > before["packed_panels"]) ==
                          (paired && size >= 64L))
        }
        for (mode in c("ordered", "relaxed")) {
            options(accelerate.numeric.mode = mode, accelerate.threads = 1L)
            before <- stats(g)
            y <- g(a)
            options(accelerate.threads = 2L)
            stopifnot(close(y, f(a)), same(y, g(a)),
                      close(y[[1L]], if (identical(f, upper)) chol(a) else t(chol(a))),
                      (stats(g)["packed_panels"] > before["packed_panels"]) == paired)
        }
        options(accelerate.numeric.mode = "strict")
    }

    g <- accelerate(upper)
    ref <- g(a)
    broken <- a
    broken[79L, 79L] <- -1
    original <- broken[, ]
    before <- stats(g)
    stopifnot(same(g(broken), upper(broken)), same(broken, original),
              stats(g)["packed_panels"] == before["packed_panels"],
              same(g(a), ref), stats(g)["kernels"] == 1)

    # The original diagonal remains the divisor even after folding the
    # contribution of earlier rows into the temporary sum.
    same_cell <- function(a) {
        for (j in seq_len(nrow(a)))
            for (k in seq_len(j)) {
                s <- a[k, j]
                for (i in seq_len(k - 1L)) s <- s - a[i, k] * a[i, j]
                a[k, j] <- s / a[k, k]
            }
        a
    }
    g <- accelerate(same_cell)
    b <- diag(96L) + 0.01
    stopifnot(same(g(b), same_cell(b)), stats(g)["packed_panels"] == 0,
              stats(g)["runs"] == 1, stats(g)["retries"] == 0)

    # The last group of right-hand sides publishes the R counters and sum.
    across <- function(a, b, d) {
        for (j in seq_len(nrow(b)))
            for (k in seq.int(1L, ncol(b), by = 1L)) {
                s <- b[j, k]
                for (i in seq_len(k - 1L)) s <- s + b[j, i] * a[k, i]
                b[j, k] <- s * d[k]
            }
        list(b, i, j, k, s)
    }
    b <- x[1:71, 1:83]
    d <- 1 / diag(a)
    g <- accelerate(across)
    stopifnot(same(g(a, b, d), across(a, b, d)), stats(g)["retries"] == 0,
              (stats(g)["packed_panels"] > 0) == paired)

    # Explicit unit steps in either direction preserve the pivot order.
    backward <- function(a, b) {
        n <- nrow(b)
        for (j in seq.int(ncol(b), 1L, by = -1L))
            for (k in seq.int(n, 1L, by = -1L)) {
                s <- b[k, j]
                if (k < n)
                    for (i in seq.int(n, k + 1L, by = -1L)) s <- s - a[k, i] * b[i, j]
                b[k, j] <- s / a[k, k]
            }
        list(b, i, j, k, s)
    }
    g <- accelerate(backward)
    u <- a[1:71, 1:71]
    stopifnot(same(g(u, b), backward(u, b)), close(g(u, b)[[1L]], backsolve(u, b)),
              stats(g)["retries"] == 0, (stats(g)["packed_panels"] > 0) == paired)

    # A reflected growing triangle includes a full block at the last pivot.
    reflected <- function(a) {
        n <- nrow(a)
        for (j in n:1L) {
            for (k in n:j) {
                s <- a[k, j]
                if (k < n) for (i in n:(k + 1L)) s <- s - a[i, k] * a[i, j]
                if (k <= j) a[j, k] <- sqrt(s) else a[k, j] <- s / a[k, k]
            }
            if (j > 1L) for (i in (j - 1L):1L) a[i, j] <- 0
        }
        list(a, i, j, k, s)
    }
    g <- accelerate(reflected)
    b <- a[160:1, 160:1]
    stopifnot(same(g(b), reflected(b)), stats(g)["retries"] == 0,
              (stats(g)["packed_panels"] > 0) == paired)

    # Reuse one kernel as the first right-hand side crosses the diagonal.
    solve_block <- function(a, n, left) {
        for (j in left:ncol(a))
            for (k in seq_len(n)) {
                s <- a[k, j]
                for (i in seq_len(k - 1L)) s <- s - a[k, i] * a[i, j]
                a[k, j] <- s / a[k, k]
            }
        list(a, i, j, k, s)
    }
    g <- accelerate(solve_block)
    for (left in c(81L, 80L, 81L)) {
        before <- stats(g)
        stopifnot(same(g(a, 80L, left), solve_block(a, 80L, left)),
                  (stats(g)["packed_panels"] > before["packed_panels"]) == (paired && left > 80L))
    }
    stopifnot(stats(g)["retries"] == 0, stats(g)["kernels"] == 1)
})
