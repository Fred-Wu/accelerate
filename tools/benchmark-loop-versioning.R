# Run each installed version in a fresh session with R_LIBS set.
# Rscript --vanilla tools/benchmark-loop-versioning.R [results.csv]
library(accelerate)
options(accelerate.threads = 2L)
time <- function() as.numeric(Sys.time())
stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
measure <- function(label, f, args) {
    expected <- do.call(f, args)
    start <- time()
    g <- accelerate(f)
    value <- do.call(g, args)
    first <- 1000 * (time() - start)
    mode <- getOption("accelerate.numeric.mode")
    if (mode == "strict") {
        stopifnot(identical(value, expected, num.eq = FALSE))
    } else {
        stopifnot(isTRUE(all.equal(value, expected, tolerance = 1e-10)))
    }
    before <- stats(g)
    start <- time()
    invisible(do.call(g, args))
    batch <- min(100L, ceiling(0.005 / max(time() - start, 1e-6)))
    counts <- stats(g) - before
    times <- replicate(9L, {
        start <- time()
        for (r in seq_len(batch)) invisible(do.call(g, args))
        1000 * (time() - start) / batch
    })
    stopifnot(counts["runs"] > 0, stats(g)["retries"] == 0)
    data.frame(mode, label, first_ms = first, compile_ms = 1000 * before[["compile_seconds"]],
               median_ms = median(times), simd = counts[["simd_elements"]],
               panels = counts[["packed_panels"]], tiles = counts[["reduction_tiles"]],
               workers = counts[["workers"]])
}

grid <- function(update, combine) {
    step <- call(update, quote(s), call(combine, quote(x[i,k]), quote(y[k,j])))
    f <- eval(bquote(function(x, y, z) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 1
            for (k in seq_len(nrow(y))) s <- .(step)
            z[i,j] <- s
        }
        z
    }))
    measure(paste("matrix", update, combine), f, list(x, t(y), z))
}

masked <- function(x, y, z, upper, scale) {
    for (j in seq_len(ncol(z))) {
        lo <- 1L
        hi <- nrow(z)
        if (upper) hi <- j else lo <- j
        for (k in seq_len(ncol(x))) if (y[j,k] != 0) {
            a <- scale * y[j,k]
            for (i in lo:hi) z[i,j] <- z[i,j] + x[i,k] * a
        }
    }
    z
}

split <- function(x, y, z, a, b) {
    for (j in seq_len(ncol(z))) {
        t <- a * y[j,j]
        for (i in seq_len(nrow(z))) z[i,j] <- b * z[i,j] + t * x[i,j]
        for (k in seq_len(j - 1L)) {
            t <- a * y[j,k]
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
        }
        if (j < ncol(z)) for (k in (j + 1L):ncol(z)) {
            t <- a * y[k,j]
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
        }
    }
    z
}

two <- function(x, y, z) {
    for (j in seq_len(ncol(z))) for (i in seq_len(j)) {
        s <- 0
        r <- 0
        for (k in seq_len(nrow(x))) {
            s <- s + x[k,i] * y[k,j]
            r <- r + y[k,i] * x[k,j]
        }
        z[i,j] <- s + r
    }
    z
}

sweep <- function(a, b, z, alpha) {
    for (j in seq_len(ncol(z))) for (k in seq_len(nrow(z))) {
        t <- alpha * b[k,j]
        s <- 0
        for (i in seq_len(k - 1L)) {
            z[i,j] <- z[i,j] + t * a[i,k]
            s <- s + b[i,j] * a[i,k]
        }
        z[k,j] <- t * a[k,k] + alpha * s
    }
    z
}

pivot <- function(a, b) {
    for (j in seq_len(ncol(b))) for (k in nrow(b):1L) if (b[k,j] != 0) {
        b[k,j] <- b[k,j] / a[k,k]
        for (i in seq_len(k - 1L)) b[i,j] <- b[i,j] - b[k,j] * a[i,k]
    }
    b
}

columns <- function(a, b) {
    for (j in seq_len(ncol(b))) {
        lo <- 1L
        hi <- j - 1L
        if (lo <= hi) for (k in lo:hi) if (a[k,j] != 0)
            for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] - a[k,j] * b[i,k]
        t <- 1 / a[j,j]
        for (i in seq_len(nrow(b))) b[i,j] <- t * b[i,j]
    }
    b
}

narrow <- function(x, z, flip) {
    for (j in seq_len(ncol(z))) {
        if (flip) a <- x[1L,j] else a <- x[j,1L]
        for (i in seq_len(j)) z[i,j] <- z[i,j] + a * x[i,1L]
    }
    z
}

fold <- function(x, limit) {
    s <- 0
    for (i in seq_along(x)) {
        v <- abs(x[i])
        if (v < limit) s <- s + v * v
    }
    s
}

n <- 113L
x <- matrix(1 + seq_len(n * n) %% 7 / 32, n)
y <- matrix(0.5 + seq_len(n * n) %% 5 / 32, n)
z <- matrix(1, n, n)
a <- x / n + diag(n)
sparse <- y
sparse[17L,23L] <- 0
rhs <- y[,1:64]
v <- sin(seq_len(1048576L))
ops <- c("+", "-", "*", "/")
results <- do.call(rbind, lapply(c("strict", "ordered", "relaxed"), function(mode) {
    options(accelerate.numeric.mode = mode)
    cases <- expand.grid(ops, ops, stringsAsFactors = FALSE)
    rbind(do.call(rbind, Map(grid, cases[[1L]], cases[[2L]])),
          measure("dense", masked, list(x, y, z, TRUE, 0.7)),
          measure("masked", masked, list(x, sparse, z, TRUE, 0.7)),
          measure("split diagonal", split, list(x, y, z, 0.3, -0.7)),
          measure("two sums", two, list(x, y, z)),
          measure("mixed", sweep, list(a, x, z, 1.25)),
          measure("pivot", pivot, list(a, rhs)),
          measure("columns", columns, list(a, t(rhs))),
          measure("narrow", narrow, list(x[,1L,drop = FALSE], z, FALSE)),
          measure("uniform", fold, list(v, 2)),
          measure("mixed values", fold, list(v, 0.7)))
}))
print(results, row.names = FALSE, digits = 4L)
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
