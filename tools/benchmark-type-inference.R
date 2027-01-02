# R_LIBS selects the installed revision. Run with Rscript --vanilla tools/benchmark-type-inference.R
library(accelerate)
options(accelerate.threads = 1L, accelerate.numeric.mode = "strict")

measure <- function(name, f, ...) {
    args <- list(...)
    g <- accelerate(f)
    expected <- do.call(f, args)
    cold <- system.time(actual <- do.call(g, args), gcFirst = FALSE)[["elapsed"]]
    stopifnot(identical(actual, expected, num.eq = FALSE))
    time <- function(fn) {
        median(replicate(7L, {
            start <- proc.time()[["elapsed"]]
            for (k in seq_len(3L)) do.call(fn, args)
            (proc.time()[["elapsed"]] - start) * 1000 / 3
        }))
    }
    native <- time(g)
    plain <- time(f)
    stats <- Reduce(`+`, accelerate:::loop_stats(g))
    data.frame(workload = name, first_ms = cold * 1000, cached_ms = native,
               r_ms = plain, runs = stats[["runs"]], retries = stats[["retries"]])
}

x <- seq_len(1000000L)
total <- function(x, s) {
    for (i in seq_along(x)) s <- s + x[i] / 2
    s
}
half <- function(x) {
    y <- integer(length(x))
    for (i in seq_along(x)) y[i] <- x[i] / 2
    y
}
conditional <- function(x) {
    s <- 0L
    for (i in seq_along(x)) {
        if (x[i] > 2L) s <- s + x[i] / 2 else s <- s + 1L
    }
    s
}
matrix_update <- function(a, x) {
    for (j in seq_len(ncol(a))) {
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] / 2
    }
    a
}
print(rbind(
    measure("integer seed", total, x, 0L),
    measure("double seed", total, x, 0),
    measure("integer destination", half, x),
    measure("conditional sum", conditional, x),
    measure("matrix update", matrix_update, matrix(x, 1000L), seq_len(1000L))
), row.names = FALSE)
