# Rscript --vanilla tools/benchmark-numerical-options.R [threads]
library(accelerate)

local({
    args <- commandArgs(TRUE)
    threads <- if (length(args)) as.integer(args[1L]) else 2L
    saved <- options(accelerate.threads = threads, accelerate.fastmath = FALSE)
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
        data.frame(work = label, mode = getOption("accelerate.fastmath"),
                   threads, first_ms = first, jit_ms = 1000 * s[["compile_seconds"]],
                   cached_ms = median(times), max_error = max(abs(value - reference)),
                   retries = s[["retries"]], workers = unname(s["workers"]) / 8,
                   panels = unname(s["packed_panels"]) / 8)
    }

    indexed <- function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] * y[i] + 1
        y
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

    set.seed(135L)
    x <- rnorm(3000001L)
    y <- rnorm(length(x))
    a <- matrix(rnorm(2000000L), 100000L)
    v <- rnorm(nrow(a)) / sqrt(nrow(a))
    n <- 513L
    l <- diag(n)
    l[lower.tri(l)] <- rnorm(n * (n - 1L) / 2L) / n
    m <- matrix(rnorm(n * n), n)
    z <- diag(n)
    for (mode in list(FALSE, "fma", TRUE)) {
        options(accelerate.fastmath = mode)
        print(rbind(
            measure("element-wise", function(x, y) x * y + 1, x * y + 1, x, y),
            measure("indexed", indexed, x * y + 1, x, y),
            measure("projection", project, a - v %*% crossprod(v, a), a, v),
            measure("panel", update, z - m %*% l, z, m, l),
            measure("triangular", lower, forwardsolve(l, z), l, z)
        ), row.names = FALSE, digits = 5)
    }
})
