# Rscript --vanilla tools/benchmark-jam.R [results.csv] [--sweeps]
# Use separate release installations and identical inputs on the same host.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

sweep_columns <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a)) a[i, j] <- a[i, j] + x[i]
    list(a, i, j)
}
math_columns <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- a[i, j] + exp(x[i])
    list(a, i, j)
}
composed <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- a[i, j] + exp(sqrt(x[i]))
    list(a, i, j)
}
private_math <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- sqrt(x[i] + a[i, j])
    list(a, i, j)
}
guarded_private <- function(a, x, passes) {
    b <- a
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a))
                if (b[i, j] > 0.25) a[i, j] <- sqrt(b[i, j] + a[i, j])
    list(a, i, j)
}
multiple <- function(a, x, passes) {
    b <- a
    for (k in seq_len(passes))
        for (j in ncol(a):1L)
            for (i in seq_along(x)) {
                a[i, j] <- a[i, j] - x[i] * 0.25
                b[i, j] <- b[i, j] + x[i]
            }
    list(a, b, i, j)
}
blocks <- function(a, x, passes) {
    p <- ncol(a)
    a <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(p))
            for (i in seq_along(x))
                a[(j - 1L) * length(x) + i] <- a[(j - 1L) * length(x) + i] + x[i]
    list(a, i, j)
}
counted_blocks <- function(a, x, passes) {
    p <- ncol(a)
    n <- length(x)
    a <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(p)) {
            i <- 1L
            while (i <= n) {
                a[(j - 1L) * n + i] <- a[(j - 1L) * n + i] + sqrt(x[i])
                i <- i + 1L
            }
        }
    list(a, i, j)
}
interleaved <- function(a, x, passes) {
    p <- ncol(a)
    a <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(p))
            for (i in seq_along(x))
                a[(i - 1L) * p + j] <- a[(i - 1L) * p + j] + sqrt(x[i])
    list(a, i, j)
}
suffix <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            i <- j
            while (i <= nrow(a)) {
                a[i, j] <- a[i, j] + sqrt(x[i])
                i <- i + 1L
            }
        }
    list(a, i, j)
}
skip <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                if (x[i] <= 0.25) next
                a[i, j] <- sqrt(x[i]) + a[i, j]
            }
    list(a, i, j)
}
diagonal <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            t <- a[j, j]
            for (i in seq_along(x)) a[i, j] <- a[i, j] + t * sqrt(x[i])
        }
    list(a, t, i, j)
}
outputs <- function(a, x, passes) {
    b <- a
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                a[i, j] <- a[i, j] - x[i] * 0.25
                b[i, j] <- a[i, j] + x[i]
            }
    list(a, b, i, j)
}
four_sums <- function(a, x, passes) {
    out <- numeric(ncol(a))
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            s <- 0
            t <- 0
            u <- 0
            v <- 0
            for (i in seq_along(x)) {
                s <- s + a[i, j] * x[i]
                t <- t + a[i, j] * x[i] * x[i]
                u <- u + a[i, j] * (x[i] + 1)
                v <- v + a[i, j] * (x[i] - 1)
            }
            out[j] <- s + t + u + v
        }
    list(out, s, t, u, v)
}
multi_dots <- function(a, x, passes) {
    left <- right <- numeric(ncol(a))
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            s <- 0
            t <- 0
            for (i in seq_along(x)) {
                s <- s + a[i, j] * x[i]
                t <- t + a[i, j] * (x[i] * x[i])
            }
            left[j] <- s
            right[j] <- t
        }
    list(left, right, i, j, s, t)
}
dots <- function(a, x, passes) {
    out <- numeric(ncol(a))
    for (k in seq_len(passes))
        for (j in seq_along(out)) {
            s <- 0
            for (i in 1L:nrow(a)) s <- s + a[i, j] * x[i]
            out[j] <- s
        }
    list(out, s, i, j)
}
varying <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a)))
            for (i in j:nrow(a)) a[i, j] <- a[i, j] - x[i]
    list(a, i, j)
}
varying_limit <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            i <- 1L
            while (i <= length(x) - j) {
                a[i, j] <- a[i, j] + x[i]
                i <- i + 1L
            }
        }
    list(a, i, j)
}
short_overlap <- function(a, x, passes) {
    rows <- rep(c(length(x), 1L, 1L, 1L), length.out = ncol(a))
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a)))
            for (i in rows[j]:length(x)) a[i, j] <- a[i, j] + x[i]
    list(a, i, j)
}
double_steps <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a)))
            for (i in seq(1, length(x) - j, by = 1)) a[i, j] <- a[i, j] + x[i]
    list(a, i, j)
}
equality_exit <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            i <- j
            while (i != length(x) + 1L) {
                a[i, j] <- a[i, j] + exp(x[i])
                i <- i + 1L
            }
        }
    list(a, i, j)
}
counted_window <- function(a, x, passes) {
    width <- nrow(a) - ncol(a)
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            i <- j
            while (i <= j + width) {
                a[i, j] <- a[i, j] + exp(x[i])
                i <- i + 1L
            }
        }
    list(a, i, j)
}
flat_suffix <- function(a, x, passes) {
    p <- ncol(a)
    n <- length(x)
    y <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(p))
            for (i in j:n)
                y[(j - 1L) * n + i] <- y[(j - 1L) * n + i] + exp(x[i])
    list(y, i, j)
}
padded <- function(a, x, passes) {
    y <- numeric(length(a) + ncol(a))
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            d <- length(x) + 1L
            for (i in seq_along(x)) y[(j - 1L) * d + i] <- exp(x[i])
        }
    list(y, i, j, d)
}
saved_index <- function(a, x, passes) {
    y <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            start <- (j - 1L) * length(x)
            for (i in seq_along(x)) {
                idx <- start + i
                y[idx] <- exp(x[i])
            }
        }
    list(y, i, j, start, idx)
}
leading_step <- function(a, x, passes) {
    y <- as.numeric(a)
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            i <- j - 1L
            while (i < length(x)) {
                i <- i + 1L
                y[(j - 1L) * length(x) + i] <- exp(x[i])
            }
        }
    list(y, i, j)
}
guarded <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in seq_len(ncol(a))) {
            col <- ncol(a) - j + 1L
            for (i in j:nrow(a))
                if (x[i] > 0.25) a[i, col] <- sqrt(x[i]) + a[i, col]
        }
    list(a, i, j, col)
}
no_reuse <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a)) a[i, j] <- a[i, j] * 0.75
    list(a, i, j)
}
single <- function(a, x, passes) {
    for (k in seq_len(passes))
        for (i in seq_along(a)) a[i] <- a[i] * 0.75
    list(a, i)
}

args <- commandArgs(trailingOnly = TRUE)
sweeps <- "--sweeps" %in% args
work <- if (sweeps) 2^27 else 2^24
measure <- function(name, f, p = 16L, n = 8193L) {
    make <- function(n, passes) {
        a <- matrix(seq_len(n * p) / (n * p), n)
        x <- seq_len(n) / n
        list(a, x, passes)
    }
    # Check small cases separately so the timed kernel starts cold.
    small <- make(37L, 3L)
    stopifnot(identical(do.call(f, small), do.call(accelerate(f), small), num.eq = FALSE))
    args <- make(n, as.integer(ceiling(work / (n * p))))
    g <- accelerate(f)
    run <- function() {
        start <- proc.time()[["elapsed"]]
        invisible(do.call(g, args))
        proc.time()[["elapsed"]] - start
    }
    gc()
    first <- run()
    # A scalar setup expression can have a kernel of its own.
    initial <- Reduce(`+`, accelerate:::loop_stats(g))
    cached <- replicate(9L, run())
    for (counts in accelerate:::loop_stats(g))
        stopifnot(counts[["runs"]] == 10, counts[["retries"]] == 0)
    count <- function(key) if (key %in% names(initial)) initial[[key]] else 0
    data.frame(name, n, p, first, median = median(cached), min = min(cached), max = max(cached),
               groups2 = count("jammed_by_2"), groups4 = count("jammed_by_4"),
               groups8 = count("jammed_by_8"), simd = count("simd_elements"), unroll4 = count("unrolled_by_4"))
}

results <- if (sweeps) {
    rbind(measure("blocks", blocks, 16L, 1025L), measure("blocks", blocks),
          measure("blocks", blocks, 16L, 32769L), measure("wide", sweep_columns, 32L, 1025L),
          measure("single", single), measure("varying_limit", varying_limit),
          measure("short_overlap", short_overlap), measure("double_steps", double_steps))
} else rbind(measure("narrow", sweep_columns, 2L), measure("wide", sweep_columns, 32L),
                 measure("narrow_math", math_columns, 2L), measure("wide_math", math_columns, 32L),
                 measure("composed", composed), measure("private_math", private_math),
                 measure("guarded_private", guarded_private),
                 measure("short", sweep_columns, 17L, 7L), measure("multiple", multiple),
                 measure("outputs", outputs), measure("blocks", blocks),
                 measure("counted", counted_blocks), measure("diagonal", diagonal),
                 measure("interleaved", interleaved), measure("suffix", suffix), measure("skip", skip),
                 measure("pressure", four_sums), measure("multi_dots", multi_dots), measure("dots", dots, 17L), measure("varying", varying),
                 measure("varying_limit", varying_limit), measure("short_overlap", short_overlap),
                 measure("double_steps", double_steps), measure("equality_exit", equality_exit), measure("padded", padded),
                 measure("counted_window", counted_window), measure("flat_suffix", flat_suffix),
                 measure("saved_index", saved_index), measure("leading_step", leading_step),
                 measure("guarded", guarded), measure("no_reuse", no_reuse), measure("single", single))
print(results, row.names = FALSE)
if (length(args) && grepl("\\.csv$", args[1L])) write.csv(results, args[1L], row.names = FALSE)

options(old_mode)
