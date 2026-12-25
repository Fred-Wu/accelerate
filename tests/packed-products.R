library(accelerate)

local({
    saved <- options(accelerate.threads = 2L, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    close <- function(x, y) isTRUE(all.equal(x, y, tolerance = 1e-11))
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    upper <- function(a, x) {
        for (j in seq_len(ncol(x)))
            for (i in seq_len(j)) {
                s <- -0.5
                for (k in seq_len(nrow(x))) s <- x[k, j] * x[k, i] + s
                a[i, j] <- s
                a[j, i] <- a[i, j]
            }
        list(a, i, j, k, s)
    }
    lower <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in j:nrow(a)) a[i, j] <- a[i, j] - x[i, k] * y[k, j]
        list(a, i, j, k)
    }
    symmetric <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in j:nrow(a)) {
                s <- 0
                for (k in seq_len(nrow(x)))
                    s <- s + x[k, i] * y[k, j] + y[k, i] * x[k, j]
                a[i, j] <- s
                a[j, i] <- s
            }
        a
    }
    rows <- function(a, x) {
        for (i in seq_len(nrow(a)))
            for (j in 1L:i)
                for (k in seq_len(ncol(x))) a[i, j] <- a[i, j] + x[i, k] * x[j, k]
        a
    }
    stepped <- function(a, x) {
        for (j in seq(1L, ncol(x), by = 1L))
            for (i in seq.int(1L, j, by = 1L)) {
                s <- 0
                for (k in seq.int(1L, nrow(x), by = 1L)) s <- s + x[k, i] * x[k, j]
                a[i, j] <- s
                a[j, i] <- s
            }
        list(a, i, j, k, s)
    }
    window <- function(a, x, y) {
        for (j in 2L:ncol(a))
            for (i in 3L:nrow(a))
                for (k in 2L:nrow(x)) a[i, j] <- a[i, j] + x[k, i] * y[k, j]
        list(a, i, j, k)
    }
    column_dots <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a)))
                for (k in seq_len(nrow(x))) a[i, j] <- x[k, i] * y[k, j] + a[i, j]
        a
    }
    row_dots <- function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a)))
                for (k in seq_len(nrow(x))) a[i, j] <- a[i, j] - y[k, j] * x[k, i]
        a
    }
    rect <- function(a, x) {
        for (k in seq_len(nrow(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[k, i] * x[k, j]
        a
    }

    n <- 131L
    x <- matrix(sin(seq_len(n * 17L)), 17L)
    a <- matrix(cos(seq_len(n * n)), n)
    b <- a
    b[upper.tri(b)] <- NA_real_
    for (case in list(list(upper, list(a, x)), list(lower, list(b, t(x), x)),
                      list(symmetric, list(a, x, x + 1)),
                      list(stepped, list(a, x)), list(window, list(a, x, x + 1)),
                      list(column_dots, list(a[, 1:127], x, x + 1)),
                      list(row_dots, list(a[, 1:127], x, x + 1)),
                      list(rows, list(b, t(x))), list(rect, list(a[, 1:127], x)))) {
        g <- accelerate(case[[1L]])
        ref <- do.call(case[[1L]], case[[2L]])
        actual <- do.call(g, case[[2L]])
        stopifnot(same(actual, ref), stats(g)["runs"] == 1, stats(g)["retries"] == 0,
                  (stats(g)["packed_panels"] > 0) == paired)
    }

    # Seed each output only once across depth panels. Exercise the last
    # partial tile, mirrored stores, worker ownership and the small path.
    g <- accelerate(upper)
    small <- x[, 1:7]
    stopifnot(same(g(diag(7), small), upper(diag(7), small)), stats(g)["packed_panels"] == 0)
    x <- matrix(sin(seq_len(517L * n)), 517L)
    ref <- crossprod(x) - 0.5
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode, accelerate.threads = 1L)
        value <- g(a, x)
        options(accelerate.threads = 2L)
        stopifnot(close(value[[1L]], ref), same(value, g(a, x)),
                  same(value[2:5], list(n, n, nrow(x), value[[1L]][n, n])))
    }
    stopifnot(stats(g)["retries"] == 0)
    if (paired) stopifnot(stats(g)["packed_panels"] >= 18)
    input <- a + 0
    bad <- x
    bad[nrow(x), n] <- NaN
    before <- stats(g)
    failed <- g(a, bad)
    stopifnot(all(is.nan(failed[[1L]][n, ])), same(input, a),
              stats(g)["packed_panels"] == before["packed_panels"],
              stats(g)["retries"] == before["retries"] + 1, same(value, g(a, x)))

    # The output can also be an input. A write changes later factors.
    dependent <- function(a) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(j)) {
                s <- 0
                for (k in seq_len(8L)) s <- s + a[k, i] * a[k, j]
                a[i, j] <- s
            }
        a
    }
    options(accelerate.numeric.mode = "strict")
    g <- accelerate(dependent)
    stopifnot(same(g(a / n), dependent(a / n)), stats(g)["packed_panels"] == 0)
})
