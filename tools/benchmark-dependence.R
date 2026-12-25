# Run against each installed release with the same R and machine.
# Rscript --vanilla tools/benchmark-dependence.R [results.csv]
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

# Repeat inside the compiled loop to separate traversal costs from R calls.
# Return the updated arrays and final counters so every store is observable.
cases <- list(
    contiguous = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i] <- x[i] * 0.5 + y[i]
        list(y, k, i)
    },
    neighbours = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in 2L:(n + 1L)) y[i] <- y[i] + (x[i + 1L] - x[i - 1L]) * 0.5
        list(y, k, i)
    },
    reverse = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in n:1L) y[i] <- y[i + 1L] * 0.25 + x[i]
        list(y, k, i)
    },
    distance_two = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in 3L:(n + 2L)) y[i] <- y[i - 2L] * 0.25 + x[i]
        list(y, k, i)
    },
    overlap = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i] <- y[i + 1L] * 0.25 + x[i]
        list(y, k, i)
    },
    split = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                y[i] <- y[i] + x[i] * 0.5
                y[i + n] <- y[i] - x[i + n]
            }
        list(y, k, i)
    },
    stride = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq.int(1L, 2L * n, by = 2L)) y[i] <- x[i] + y[i] * 0.5
        list(y, k, i)
    },
    columns = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i, 2L] <- y[i, 1L] * 0.5 + x[i, 2L]
        list(y, k, i)
    },
    selector = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i, 2L] <- y[i, y[1L, 1L]] + 1
        list(y, k, i)
    },
    rows = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(n)) y[2L, j] <- y[1L, j] * 0.5 + x[2L, j]
        list(y, k, j)
    },
    local_index = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                j <- 2L * i
                y[i] <- x[j] - x[j - 1L]
            }
        list(y, k, i, j)
    },
    grouped = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (i in seq_len(nrow(x) - 1L)) s <- s + x[i, j]
                y[j] <- s
            }
        list(y, k, j, i, s)
    },
    tiles = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(x)))
                for (h in seq_len(ncol(x))) {
                    s <- 0
                    for (i in seq_len(nrow(x) - 1L)) s <- s + x[i, h] * x[i, j]
                    y[h, j] <- s
                }
        list(y, k, j, h, i, s)
    },
    panels = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(y)))
                for (i in seq_len(nrow(y) - 1L)) y[i, j] <- y[i, j] + x[i]
        list(y, k, i, j)
    },
    recurrence = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            s <- 0
            for (i in 2L:n) s <- s + x[i] * y[i]
        }
        list(s, k, i)
    },
    counted = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 2L
            while (i <= n - 1L) {
                y[i] <- x[i - 1L] + x[i + 1L]
                i <- i + 1L
            }
        }
        list(y, k, i)
    },
    post_test = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- n + 1L
            repeat {
                i <- i - 1L
                y[i] <- x[i] + x[i + 1L]
                if (i <= 1L) break
            }
        }
        list(y, k, i)
    }
)

measure <- function(name, n, trials = 9L, repeats = 5L) {
    passes <- as.integer(2^20 / n)
    x <- seq_len(2L * n) / 11
    y <- seq_len(2L * n) / 7
    if (name %in% c("columns", "rows", "selector")) {
        rows <- if (name == "rows") 2L else n
        if (name == "selector") y[1L] <- 1
        dim(x) <- dim(y) <- c(rows, length(x) %/% rows)
    }
    if (name %in% c("grouped", "tiles", "panels")) {
        x <- matrix(x[seq_len(n)], ncol = 8L)
        if (name == "tiles") passes <- passes %/% 8L
        y <- switch(name, grouped = numeric(8L), tiles = matrix(0, 8L, 8L), panels = x)
        if (name == "panels") x <- x[, 1L]
    }
    f <- cases[[name]]
    expected <- f(x, y, n, passes)
    start <- Sys.time()
    g <- accelerate(f)
    first <- g(x, y, n, passes)
    first_ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    stopifnot(identical(first, expected, num.eq = FALSE))
    samples <- numeric(trials)
    for (trial in seq_len(trials)) {
        start <- Sys.time()
        for (i in seq_len(repeats)) result <- g(x, y, n, passes)
        samples[trial] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000 / repeats
        stopifnot(identical(result, expected, num.eq = FALSE))
    }
    s <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(s["kernels"] == 1, s["runs"] == 1 + trials * repeats, s["retries"] == 0)
    data.frame(name, n, passes, paired = s[["simd_elements"]] / s[["runs"]],
               panels = s[["update_panels"]] / s[["runs"]],
               tiles = unname(s["reduction_tiles"] / s["runs"]),
               jit_ms = s[["compile_seconds"]] * 1000, first_ms,
               cached_ms = median(samples), iqr_ms = IQR(samples))
}

args <- commandArgs(trailingOnly = TRUE)
results <- do.call(rbind, lapply(c(64L, 32768L), function(n)
    do.call(rbind, lapply(names(cases), measure, n = n))))
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)

options(old_mode)
