# Select each installed build with R_LIBS. Run in separate R processes.
# Rscript --vanilla tools/benchmark-arithmetic-reductions.R [results.csv]
library(accelerate)
args <- commandArgs(trailingOnly = TRUE)
options(accelerate.threads = 1L)
time <- function() as.numeric(Sys.time())
bench <- function(shape, update, term, f, a, x, y) {
    expected <- f(a, x, y)
    start <- time()
    g <- accelerate(f)
    result <- g(a, x, y)
    first <- (time() - start) * 1000
    mode <- getOption("accelerate.numeric.mode")
    if (mode == "strict") {
        stopifnot(identical(result, expected, num.eq = FALSE))
    } else {
        stopifnot(isTRUE(all.equal(result, expected, tolerance = 1e-11)))
    }
    stats <- function() Reduce(`+`, accelerate:::loop_stats(g))
    before <- stats()
    start <- time()
    invisible(g(a, x, y))
    batch <- min(250L, ceiling(0.008 / max(1e-6, time() - start)))
    d <- stats() - before
    elapsed <- replicate(9L, {
        start <- time()
        for (i in seq_len(batch)) g(a, x, y)
        1000 * (time() - start) / batch
    })
    stopifnot(d["runs"] == 1, stats()["retries"] == 0)
    data.frame(mode, shape, update, term, first_ms = first,
               compile_ms = 1000 * before[["compile_seconds"]], median_ms = median(elapsed),
               simd = d[["simd_elements"]], tiles = d[["reduction_tiles"]],
               panels = d[["packed_panels"]], fixed = d[["fixed_updates"]],
               workers = d[["workers"]])
}

run <- function(shape, update, term) {
    n <- switch(shape, columns = 512L, tile = 15L, matrix = 113L, vector = 512L)
    k <- switch(shape, columns = 513L, tile = 257L, matrix = 113L, vector = 513L)
    x <- matrix(1 + (seq_len(n * k) %% 7) / 32, k)
    y <- matrix(0.5 + (seq_len(n * k) %% 5) / 32, k)
    a <- matrix(1, n, n)
    step <- function(x, y) call(update, quote(s), call(term, x, y))
    if (shape == "vector") {
        x <- c(x)
        y <- c(y)
        f <- eval(bquote(function(a, x, y) {
            s <- 1
            for (i in seq_along(x)) s <- .(step(quote(x[i]), quote(y[i])))
            s
        }))
    } else if (shape == "columns") {
        a <- numeric(n)
        f <- eval(bquote(function(a, x, y) {
            for (j in seq_along(a)) {
                s <- 1
                for (k in seq_len(nrow(x))) s <- .(step(quote(x[k, j]), quote(y[k, j])))
                a[j] <- s
            }
            a
        }))
    } else {
        left <- quote(x[k, i])
        if (shape == "matrix") {
            x <- t(x)
            left <- quote(x[i, k])
        }
        f <- eval(bquote(function(a, x, y) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 1
                    for (k in seq_len(nrow(y))) s <- .(step(left, quote(y[k, j])))
                    a[i, j] <- s
                }
            a
        }))
    }
    bench(shape, update, term, f, a, x, y)
}

fixed <- function(a, x, y) {
    for (k in seq_len(ncol(x)))
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- y[j, k] / x[i, k] - a[i, j]
    a
}
prefix <- function(a, x, y) {
    for (j in seq_len(nrow(a)))
        for (k in seq_len(ncol(a))) {
            s <- a[j, k]
            for (i in seq_len(k - 1L)) s <- s - a[j, i] / x[k, i]
            a[j, k] <- s
        }
    a
}
shallow <- function(a, x, y) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a)))
            for (k in seq_len(ncol(x))) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
    a
}
pivot <- function(a, x, y) {
    for (k in seq_len(nrow(a) - 1L))
        for (j in seq_len(ncol(a))) {
            u <- a[k, j]
            for (i in (k + 1L):nrow(a)) a[i, j] <- a[i, j] + u / x[i, k]
        }
    a
}
# Share the input between a reduction and independent stores in both
# contiguous and strided layouts. Exercise nonuniform lengths and odd tails.
mixed <- function(a,x,y) {
    s <- 0
    for (i in seq_along(a)) {
        a[i] <- a[i] + 2*x[i]
        s <- s + x[i]*y[i]
    }
    list(a,s)
}
strided <- function(a,x,y) {
    for (j in seq_len(nrow(a))) {
        s <- 0
        for (i in seq_len(j)) {
            a[j,i] <- a[j,i] + x[j,i]
            s <- s - x[j,i]*y[j,i]
        }
        a[j,j] <- s
    }
    a
}
ops <- c("+", "-", "*", "/")
cases <- expand.grid(update = ops, term = ops, shape = "matrix", stringsAsFactors = FALSE)
cases <- rbind(cases, expand.grid(update = "+", term = "/", shape = c("vector", "columns", "tile"),
                                  stringsAsFactors = FALSE))
results <- do.call(rbind, lapply(c("strict", "relaxed"), function(mode) {
    options(accelerate.numeric.mode = mode)
    options(accelerate.threads = 4L)
    short <- bench("shallow_integer", "+", "*", shallow, matrix(1, 1024L, 1024L),
                   matrix(2L, 1024L, 7L), matrix(3, 7L, 1024L))
    options(accelerate.threads = 1L)
    v <- rep(1, 524289L)
    a <- matrix(1, 513L, 513L)
    rbind(do.call(rbind, Map(run, cases$shape, cases$update, cases$term)), short,
          bench("mixed_contiguous", "+", "*", mixed, v, v, v),
          bench("mixed_strided", "-", "*", strided, a, a, a),
          bench("fixed", "-", "/", fixed, matrix(1, 3L, 7L),
                matrix(1 + seq_len(3L * 4097L) %% 7, 3L), matrix(1, 7L, 4097L)),
          bench("fixed_integer", "-", "/", fixed, matrix(1, 3L, 7L),
                matrix(1L + seq_len(3L * 4097L) %% 7L, 3L), matrix(1, 7L, 4097L)),
          bench("prefix_integer", "-", "/", prefix, matrix(1, 113L, 161L),
                matrix(16L + seq_len(161L * 161L) %% 7L, 161L), NULL),
          bench("mixed", "-", "/", fixed, matrix(1, 129L, 131L),
                matrix(1L + seq_len(129L * 95L) %% 7L, 129L), matrix(TRUE, 131L, 95L)),
          bench("pivot", "+", "/", pivot, matrix(1, 161L, 113L),
                matrix(16 + seq_len(161L * 161L) %% 7, 161L), NULL))
}))
print(results, row.names = FALSE, digits = 4L)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
