# Rscript --vanilla tools/benchmark-locality.R [cached trials]
# Run in each package installation with the same arguments.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")
args <- commandArgs(trailingOnly = TRUE)
trials <- if (length(args)) as.integer(args[[1L]]) else 11L
set.seed(123L)

measure <- function(label, f, a, ...) {
    inputs <- list(a, ...)
    expected <- do.call(f, inputs)
    clock <- function() as.numeric(Sys.time())
    invisible(gc())
    start <- clock()
    g <- accelerate(f)
    result <- do.call(g, inputs)
    first <- clock() - start
    exact <- function(x) identical(x, expected, num.eq = FALSE, single.NA = FALSE)
    stopifnot(exact(result))
    elapsed <- replicate(trials, {
        invisible(gc())
        start <- clock()
        result <- do.call(g, inputs)
        time <- clock() - start
        stopifnot(exact(result))
        time
    })
    s <- Reduce(`+`, accelerate:::loop_stats(g))
    data.frame(case = label, rows = NROW(a), cols = NCOL(a),
               first_ms = first * 1000, jit_ms = unname(s["compile_seconds"]) * 1000,
               cached_ms = median(elapsed) * 1000, iqr_ms = IQR(elapsed) * 1000,
               runs = unname(s["runs"]), retries = unname(s["retries"]),
               panels = unname(s["update_panels"]) / (trials + 1L),
               simd = unname(s["simd_elements"]) / (trials + 1L))
}

rows_first <- function(a, x) {
    for (i in seq_len(nrow(a)))
        for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] - x[i] * 0.5
    a
}
flat <- function(a, x, pitch, columns) {
    for (i in seq_along(x))
        for (j in seq_len(columns))
            a[(j - 1L) * pitch + i] <- a[(j - 1L) * pitch + i] - x[i] * 0.5
    a
}
counted <- function(a, x) {
    i <- 1
    while (i <= nrow(a)) {
        j <- 1
        while (j <= ncol(a)) {
            a[i, j] <- a[i, j] - x[i]
            j <- j + 1
        }
        i <- i + 1
    }
    a
}
diagonal <- function(a) {
    for (i in 2L:nrow(a))
        for (j in 2L:ncol(a)) a[i, j] <- a[i - 1L, j - 1L] + 1
    a
}
transpose <- function(a, b) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i]
    a
}
shared <- function(a, b, x) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) a[i, j] <- x[i] + b[j, i]
    a
}
counted_columns <- function(a, b) {
    j <- 1L
    while (j <= ncol(a)) {
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i]
        j <- j + 1L
    }
    a
}
product <- function(a, b, x) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i] * x[j, i]
    a
}
offsets <- function(a, b) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a)))
            a[i, j] <- a[i, j] + b[j, i] * b[j + 257L, i] + b[j + 514L, i] * b[j + 771L, i]
    a
}
transpose_sum <- function(a, b) {
    for (j in seq_len(nrow(b)))
        for (i in seq_along(a)) a[i] <- a[i] + b[j, i]
    a
}
triangle <- function(a, x) {
    for (i in seq_len(nrow(a)))
        for (j in i:ncol(a)) a[i, j] <- a[i, j] - x[j]
    a
}
passes <- function(a, x) {
    for (k in seq_along(x))
        for (i in seq_along(a)) a[i] <- a[i] * 0.99 + x[k]
    a
}
project <- function(a, x) {
    for (j in seq_len(ncol(a))) {
        s <- 0
        for (t in seq_along(x)) s <- s + x[t] * a[t, j]
        for (i in seq_along(x)) a[i, j] <- a[i, j] - x[i] * s
    }
    a
}

jk <- function(a, x, y) {
    for (k in seq_len(ncol(x)))
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a)))
                a[i, j] <- a[i, j] + x[i, k] * y[j, k]
    a
}
kj <- function(a, x, y) {
    for (k in seq_len(ncol(x)))
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a)))
                a[i, j] <- a[i, j] + x[i, k] * y[k, j]
    a
}

update_panel <- function(a, lo, hi) {
    for (k in lo:hi)
        for (j in (hi + 1L):ncol(a)) {
            u <- a[k, j]
            for (i in (hi + 1L):nrow(a)) a[i, j] <- a[i, j] - a[i, k] * u
        }
    a
}

ki <- function(a, x, y) {
    for (i in seq_len(nrow(a)))
        for (k in seq_len(nrow(x)))
            for (j in seq_len(ncol(a)))
                a[i, j] <- a[i, j] + x[k, i] * y[k, j]
    a
}

broadcast <- function(a, y) {
    for (i in seq_len(nrow(a)))
        for (k in seq_len(nrow(y)))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + y[k, j]
    a
}
descending <- function(a, x, y) {
    for (i in seq_len(nrow(a)))
        for (k in nrow(y):1L)
            for (j in seq_len(ncol(a)))
                a[i, j] <- a[i, j] + x[i, k] * y[k, j]
    a
}
dots <- function(a, x, y) {
    for (i in seq_len(nrow(a)))
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (k in seq_len(nrow(x))) s <- s + x[k, i] * y[k, j]
            a[i, j] <- s
        }
    a
}

project_in_place <- function(a, k) {
    for (j in 2L:ncol(a)) {
        s <- 0
        for (r in seq_len(nrow(a))) s <- s + a[r, k] * a[r, j]
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - a[i, k] * s
    }
    a
}
eliminate <- function(a, k) {
    for (j in (k + 1L):ncol(a)) {
        u <- a[k, j]
        for (i in (k + 1L):nrow(a)) a[i, j] <- a[i, j] - a[i, k] * u
    }
    a
}
# Each pivot reads the result of the previous sweep. The reference
# uses the same R operations, including row and column swaps.
solve_r <- function(a) {
    n <- nrow(a)
    v <- numeric(n)
    swaps <- integer(n)
    for (k in seq_len(n)) {
        p <- k
        for (r in k:n) {
            if (abs(a[r, k]) > abs(a[p, k])) p <- r
        }
        pivot <- a[p, k]
        if (pivot == 0) break
        swaps[k] <- p
        if (p != k) {
            for (h in seq_len(n)) {
                tmp <- a[k, h]
                a[k, h] <- a[p, h]
                a[p, h] <- tmp
            }
        }
        for (q in seq_len(n)) {
            v[q] <- a[q, k] / pivot
            a[q, k] <- 0
        }
        v[k] <- 0
        a[k, k] <- 1
        for (j in seq_len(n)) {
            u <- a[k, j]
            a[k, j] <- u / pivot
            for (i in seq_len(n)) {
                a[i, j] <- a[i, j] - v[i] * u
            }
        }
    }
    if (pivot == 0) stop("Singular matrix.")
    for (k in n:1L) {
        p <- swaps[k]
        if (p != k) {
            for (i in seq_len(n)) {
                tmp <- a[i, k]
                a[i, k] <- a[i, p]
                a[i, p] <- tmp
            }
        }
    }
    a
}
permute <- function(b, piv) {
    for (j in seq_len(ncol(b))) {
        for (k in seq_len(nrow(b))) {
            p <- piv[k]
            if (p != k) {
                tmp <- b[k, j]
                b[k, j] <- b[p, j]
                b[p, j] <- tmp
            }
        }
    }
    b
}
forward <- function(b, a) {
    n <- nrow(a)
    for (k in 1L:(n - 1L)) {
        for (j in seq_len(ncol(b))) {
            u <- b[k, j]
            if (u != 0) {
                for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[i, k] * u
            }
        }
    }
    b
}
backward <- function(b, a) {
    for (k in nrow(a):1L) {
        for (j in seq_len(ncol(b))) {
            u <- b[k, j] / a[k, k]
            b[k, j] <- u
            if (k > 1L) {
                for (i in 1L:(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
            }
        }
    }
    b
}
cumulative <- function(x, y) {
    z <- numeric(length(x))
    for (i in 2L:length(x))
        z[i] <- z[i - 1L] + (x[i] - x[i - 1L]) * (y[i] + y[i - 1L]) / 2
    z
}
chain <- function(a, b) {
    d <- a - b
    sq <- d * d
    sq + 1
}
in_place <- function(x) {
    for (i in seq_along(x)) x[i] <- x[i] * 2
    for (i in seq_along(x)) x[i] <- x[i] + 1
    x
}
two_passes <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- x[i] * 2
    for (i in seq_along(x)) y[i] <- y[i] + 1
    y
}
select <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) if (x[i] > 0) y[i] <- x[i]
    y
}
branch <- function(x, flag) {
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        if (flag) y[i] <- x[i] * 2 + 1 else y[i] <- x[i] - 2
    }
    y
}
gather <- function(x, ix) {
    y <- numeric(length(ix))
    for (i in seq_along(ix)) y[i] <- x[ix[i]]
    y
}
scale_shift <- function(x) x * 2 + 1

square <- matrix(rnorm(1024L^2), 1024L)
tall <- matrix(rnorm(131073L * 8L), 131073L)
wide <- matrix(rnorm(33L * 32768L), 33L)
a <- matrix(0, 513L, 17L)
x <- matrix(rnorm(513L * 256L), 513L)
y <- matrix(rnorm(17L * 256L), 17L)
panel <- square[1:512, 1:512]
input <- square[1:32, 1:512]
transposed <- matrix(runif(2049L * 4095L), 2049L)
v <- as.vector(square)
rows <- seq_len(nrow(square))
factors <- list(diag(nrow(square)) + square / nrow(square), pmax.int(rows, rev(rows)))
rhs <- square[, 1:8]
sparse_rhs <- matrix(0, nrow(rhs), ncol(rhs))
sparse_rhs[cbind(seq.int(1L, nrow(rhs), by = 128L), seq_len(ncol(rhs)))] <- 1
print(rbind(
    measure("in-place project", project_in_place, tall, 1L),
    measure("eliminate", eliminate, square, 1L),
    measure("pivoted inverse", solve_r, square[1:192, 1:192]),
    # Supply the pivot vector lazily, as in a call with an R factorisation.
    measure("row pivots", permute, square, quote(factors[[2L]])),
    measure("forward solve", forward, rhs, factors[[1L]]),
    measure("sparse RHS", forward, sparse_rhs, factors[[1L]]),
    measure("backward solve", backward, rhs, factors[[1L]]),
    measure("single RHS", backward, rhs[, 1L, drop = FALSE], factors[[1L]]),
    measure("cumulative", cumulative, seq_along(v) / length(v), v),
    measure("chain", chain, square, t(square)),
    measure("two passes", two_passes, v),
    measure("in-place passes", in_place, v),
    measure("integer", scale_shift, sample.int(100L, length(v), replace = TRUE)),
    measure("logical", scale_shift, v > 0),
    measure("recycled", function(a, x) a * x + 1, square, square[, 1L]),
    measure("missing", scale_shift, replace(v, length(v) - 1L, NA_real_)),
    measure("select", select, v),
    measure("branch", branch, v, TRUE),
    measure("gather", gather, v, sample.int(length(v))),
    measure("rows first", rows_first, square, square[, 1L]),
    measure("rows first", rows_first, tall, tall[, 1L]),
    measure("rows first", rows_first, wide, wide[, 1L]),
    measure("flat", flat, as.vector(square), square[, 1L], 1024L, 1024L),
    measure("counted", counted, square, square[, 1L]),
    measure("diagonal", diagonal, square),
    measure("transpose", transpose, square, square),
    measure("transpose", transpose, matrix(0, 2L, 500001L), matrix(1, 500001L, 2L)),
    measure("transpose", transpose, matrix(0, 512L, 384L), matrix(1, 384L, 512L)),
    measure("counted columns", counted_columns, matrix(0, 2L, 500001L), matrix(1, 500001L, 2L)),
    measure("two inputs", product, matrix(0, 768L, 129L), matrix(1, 129L, 768L), matrix(2, 129L, 768L)),
    measure("offset inputs", offsets, matrix(0, 768L, 257L), matrix(1, 1029L, 768L)),
    measure("transpose", transpose, matrix(0, 257L, 4097L), matrix(1, 4097L, 257L)),
    measure("transpose", transpose, matrix(0, 4095L, 2049L), transposed),
    measure("transpose sum", transpose_sum, numeric(4095L), transposed),
    measure("transpose", transpose, tall, t(tall)),
    measure("shared input", shared, matrix(0, 2L, 500001L), matrix(1, 500001L, 2L), c(1, 2)),
    measure("triangle", triangle, square, square[, 1L]),
    measure("passes", passes, as.vector(square), runif(16L)),
    measure("project", project, tall, tall[, 1L]),
    measure("y[j, k]", jk, a, x, y),
    measure("y[k, j]", kj, a, x, t(y)),
    measure("square product", kj, panel, t(input), input),
    measure("in-place panel", update_panel, panel, 1L, 32L),
    measure("x[k, i]", ki, a, t(x), t(y)),
    measure("broadcast", broadcast, panel, input),
    measure("descending", descending, panel, t(input), input),
    measure("dot products", dots, panel, input, input)
), digits = 4, row.names = FALSE)

options(old_mode)
