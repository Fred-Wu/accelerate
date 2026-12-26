# Rscript --vanilla tools/benchmark-numerical-options.R [threads]
library(accelerate)

local({
    args <- commandArgs(TRUE)
    threads <- if (length(args)) as.integer(args[1L]) else 2L
    saved <- options(accelerate.threads = threads, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    measure <- function(label, f, reference, ...) {
        g <- accelerate(f)
        run <- function() g(...)
        now <- function() as.numeric(Sys.time()) * 1000
        start <- now()
        value <- run()
        first <- now() - start
        stopifnot(isTRUE(all.equal(value, reference, tolerance = 1e-9)))
        times <- replicate(7L, {
            start <- now()
            cached <- run()
            elapsed <- now() - start
            stopifnot(identical(cached, value, num.eq = FALSE))
            elapsed
        })
        s <- Reduce(`+`, accelerate:::loop_stats(g))
        data.frame(work = label, mode = getOption("accelerate.numeric.mode"),
                   threads, first_ms = first, jit_ms = 1000 * s[["compile_seconds"]],
                   cached_ms = median(times), max_error = max(abs(value - reference)),
                   retries = s[["retries"]], workers = unname(s["workers"]) / 8,
                   panels = unname(s["packed_panels"]) / 8)
    }

    indexed <- function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] * y[i] + 1
        y
    }
    conditional <- function(x, y, k) {
        for (i in seq_along(x)) if (x[i] > k) y[i] <- x[i] - k
        y
    }
    prefix <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) {
            s <- s + x[i]
            y[i] <- s * x[i]
        }
        y
    }
    scatter <- function(x, y, r) {
        for (i in seq_along(r)) y[r[i]] <- y[r[i]] + (x[i]^2 - 3) * x[i]
        y
    }
    absolute <- function(x) {
        s <- 0
        for (i in seq_along(x)) s <- s + abs(x[i])
        s
    }
    dot <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        s
    }
    subtract <- function(x, y) {
        s <- 1
        for (i in seq_along(x)) s <- s - x[i] * y[i]
        s
    }
    small <- function(a, x) {
        for (k in seq_len(nrow(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[k, i] * x[k, j]
        a
    }
    cholesky <- function(a) {
        n <- nrow(a)
        for (j in seq_len(n)) {
            for (k in seq_len(j)) {
                s <- a[k, j]
                for (i in seq_len(k - 1L)) s <- s - a[i, k] * a[i, j]
                if (k < j) a[k, j] <- s / a[k, k]
                else a[j, j] <- sqrt(s)
            }
            if (j < n) for (i in (j + 1L):n) a[i, j] <- 0
        }
        a
    }
    peak <- function(x) {
        j <- 1L
        for (i in seq_along(x)) if (abs(x[i]) > abs(x[j])) j <- i
        j
    }
    reverse_peak <- function(x) {
        j <- 1L
        for (i in length(x):1L) if (abs(x[i]) > abs(x[j])) j <- i
        j
    }
    magnitude <- function(x) {
        largest <- 0
        for (i in seq_along(x)) if (abs(x[i]) > largest) largest <- abs(x[i])
        largest
    }
    norm <- function(x) {
        scale <- 0
        ssq <- 1
        for (i in seq_along(x)) {
            v <- abs(x[i])
            if (v != 0) {
                if (scale < v) {
                    ssq <- 1 + ssq * (scale / v)^2
                    scale <- v
                } else ssq <- ssq + (v / scale)^2
            }
        }
        scale * sqrt(ssq)
    }
    gram <- function(a, x) {
        for (j in seq_len(ncol(x)))
            for (i in seq_len(j)) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, i] * x[k, j]
                a[i, j] <- s
                a[j, i] <- s
            }
        a
    }
    symmetric <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(j)) {
                s <- 0
                for (k in seq_len(nrow(x)))
                    s <- s + x[k, i] * y[k, j] + y[k, i] * x[k, j]
                a[i, j] <- s
                a[j, i] <- s
            }
        a
    }
    triangle <- function(a, x) {
        for (k in seq_len(nrow(x)))
            for (j in seq_len(ncol(x)))
                for (i in j:ncol(x)) a[i, j] <- a[i, j] + x[k, i] * x[k, j]
        a
    }
    diagonal <- function(a, lo, hi) {
        for (k in seq_len(lo - 1L))
            for (j in lo:hi)
                for (i in lo:j) a[i, j] <- a[i, j] - a[k, i] * a[k, j]
        a
    }
    project <- function(a, x) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(nrow(a))) s <- s + x[i] * a[i, j]
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[i] * s
        }
        a
    }
    update <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[i, k] * y[k, j]
        a
    }
    block <- function(a, n) {
        for (j in (n + 1L):ncol(a))
            for (k in seq_len(n - 1L)) {
                u <- a[k, j]
                for (i in (k + 1L):n) a[i, j] <- a[i, j] - a[i, k] * u
            }
        a
    }
    forward_dots <- function(a, b) {
        for (j in seq_len(ncol(b)))
            for (k in seq_len(nrow(b))) {
                s <- b[k, j]
                for (i in seq_len(k - 1L)) s <- s - a[k, i] * b[i, j]
                b[k, j] <- s / a[k, k]
            }
        b
    }
    backward_dots <- function(a, b) {
        n <- nrow(b)
        for (j in seq_len(ncol(b)))
            for (k in n:1L) {
                s <- b[k, j]
                if (k < n) for (i in n:(k + 1L)) s <- s - a[k, i] * b[i, j]
                b[k, j] <- s / a[k, k]
            }
        b
    }
    lower <- function(a, b) {
        n <- nrow(a)
        for (j in seq_len(ncol(b)))
            for (k in seq_len(n - 1L)) {
                u <- b[k, j]
                if (u != 0)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[i, k] * u
            }
        b
    }
    upper <- function(a, b) {
        for (j in seq_len(ncol(b)))
            for (k in nrow(a):1L) {
                u <- b[k, j] / a[k, k]
                b[k, j] <- u
                if (k > 1L)
                    for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
            }
        b
    }
    transposed <- function(a, b, scale) {
        n <- nrow(a)
        for (k in seq_len(n))
            for (j in seq_len(ncol(b))) {
                b[k, j] <- b[k, j] * scale[k]
                if (k < n)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[k, i] * b[k, j]
            }
        b
    }

    set.seed(135L)
    x <- rnorm(3000001L)
    y <- rnorm(length(x))
    a <- matrix(rnorm(2000000L), 100000L)
    v <- rnorm(nrow(a)) / sqrt(nrow(a))
    n <- 513L
    l <- diag(n)
    l[lower.tri(l)] <- rnorm(n * (n - 1L) / 2L) / n
    u <- t(l)
    scaled <- u
    diag(scaled) <- seq(1, 2, length.out = n)
    scale <- 1 / diag(scaled)
    m <- matrix(rnorm(n * n), n)
    z <- diag(n)
    d <- 64L
    panel <- l[seq_len(d), seq_len(d)]
    rhs <- m[seq_len(d), ]
    blocks <- cbind(panel, rhs)
    start <- n - d + 1L
    index <- start:n
    top <- t(panel)
    block_result <- m
    corner <- m[index, index] - crossprod(m[seq_len(n - d), index])
    corner[lower.tri(corner)] <- m[index, index][lower.tri(corner)]
    block_result[index, index] <- corner
    product <- crossprod(m)
    thin <- a[, 1:4]
    seed <- diag(4L)
    design <- matrix(rnorm(1000000L), 1000L)
    spd <- crossprod(design) / nrow(design) + diag(nrow(design))
    xy <- crossprod(m, l)
    half <- z + product
    half[upper.tri(half)] <- 0
    blank <- numeric(length(x))
    order <- sample.int(length(x))
    values <- as.double(order)
    indexed_result <- y
    indexed_result[order] <- y[order] + (x^2 - 3) * x
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        print(rbind(
            measure("element-wise", function(x, y) x * y + 1, x * y + 1, x, y),
            measure("indexed", indexed, x * y + 1, x, y),
            measure("conditional", conditional, pmax(x - 1, 0), x, blank, 1),
            measure("weighted prefix", prefix, cumsum(values) * values, values, blank),
            measure("indexed update", scatter, indexed_result, x, y, order),
            measure("absolute sum", absolute, sum(abs(x)), x),
            measure("dot product", dot, sum(x * y), x, y),
            measure("subtract dot", subtract, 1 - sum(x * y), x, y),
            measure("small update", small, seed - crossprod(thin), seed, thin),
            measure("Cholesky", cholesky, chol(spd), spd),
            measure("max index", peak, which.max(abs(x)), x),
            measure("reverse index", reverse_peak, which.max(abs(x)), x),
            measure("max magnitude", magnitude, max(abs(x)), x),
            measure("scaled norm", norm, sqrt(sum(x * x)), x),
            measure("Gram matrix", gram, product, z, m),
            measure("symmetric sum", symmetric, xy + t(xy), z, m, l),
            measure("lower update", triangle, half, z, m),
            measure("in-place diagonal", diagonal, block_result, m, start, n),
            measure("short back solve", upper, backsolve(top, rhs), top, rhs),
            measure("projection", project, a - v %*% crossprod(v, a), a, v),
            measure("panel", update, z - m %*% l, z, m, l),
            measure("block row", block, cbind(panel, forwardsolve(panel, rhs)), blocks, d),
            measure("forward dots", forward_dots, forwardsolve(l, m), l, m),
            measure("backward dots", backward_dots, backsolve(u, m), u, m),
            measure("forward solve", lower, forwardsolve(l, z), l, z),
            measure("transpose solve", transposed, backsolve(scaled, m, transpose = TRUE),
                    scaled, m, scale),
            measure("back solve", upper, backsolve(u, m), u, m)
        ), row.names = FALSE, digits = 5)
    }
})
