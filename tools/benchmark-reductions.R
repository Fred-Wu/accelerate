# Rscript --vanilla tools/benchmark-reductions.R [results.csv]
# Use the same host and inputs for both installed versions.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

cases <- list(
    single = function(x, v, k) {
        s <- 0
        for (i in k:length(v)) s <- s + x[i] * v[i]
        s
    },
    multiple = function(x, v, k) {
        a <- b <- 0
        for (i in k:length(v)) {
            a <- a + v[i] * x[i]
            b <- b + v[i]^2
        }
        c(a, b)
    },
    values = function(x, v, k) {
        s <- 1
        for (a in v) s <- s * (1 + a * 1e-8)
        s
    },
    stride = function(x, v, k) {
        s <- 0
        for (i in seq.int(length(v), k, by = -2L)) s <- s + v[i] * x[i - 1L]
        s
    },
    counted = function(x, v, k) {
        s <- 0
        while (k <= length(v)) {
            s <- s + v[k] * x[k]
            k <- k + 1L
        }
        s
    },
    mixed = function(x, v, k) {
        s <- 0
        for (i in k:length(v)) s <- s + x[i] * (v[i] - 1L)
        s
    },
    indexed = function(x, v, k) {
        out <- numeric(ncol(x))
        for (j in 1L:ncol(x))
            for (i in k:nrow(x)) out[j] <- out[j] + x[i, j]
        out
    },
    columns = function(x, v, k) {
        out <- numeric(ncol(x))
        for (j in 1L:ncol(x)) {
            s <- 0
            for (i in k:nrow(x)) s <- s + v[i] * x[i, j]
            out[j] <- s
        }
        out
    },
    squares = function(x, v, k) {
        out <- numeric(ncol(x))
        for (j in 1L:ncol(x)) {
            s <- 0
            for (i in k:nrow(x)) s <- s + x[i, j] * x[i, j]
            out[j] <- s
        }
        out
    }
)

measure <- function(name, n, p = 1L) {
    f <- cases[[name]]
    x <- matrix(rnorm(n * p), n, p)
    v <- if (name == "mixed") seq_len(n) else rnorm(n)
    k <- 2L
    expected <- f(x, v, k)
    start <- Sys.time()
    g <- accelerate(f)
    first <- g(x, v, k)
    first_ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    stopifnot(identical(first, expected, num.eq = FALSE))
    repeats <- min(500L, max(1L, round(2e6 / (n * p))))
    samples <- replicate(5L, {
        start <- Sys.time()
        for (r in seq_len(repeats)) ans <- g(x, v, k)
        ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000 / repeats
        stopifnot(identical(ans, expected, num.eq = FALSE))
        ms
    })
    s <- accelerate:::loop_stats(g)[[1L]]
    data.frame(name, n, p, first_ms, jit_ms = s[["compile_seconds"]] * 1000,
               cached_ms = median(samples), iqr_ms = IQR(samples),
               runs = s[["runs"]], retries = s[["retries"]],
               paired = s[["simd_elements"]] / s[["runs"]],
               groups2 = s[["jammed_by_2"]] / s[["runs"]],
               groups4 = s[["jammed_by_4"]] / s[["runs"]],
               groups8 = unname(s["jammed_by_8"] / s["runs"]))
}

set.seed(123L)
results <- do.call(rbind, lapply(names(cases), function(name) {
    if (name %in% c("columns", "squares", "indexed"))
        rbind(measure(name, 32L, 8L), measure(name, 65536L, 7L),
              measure(name, 65536L, 32L), measure(name, 1000000L, 32L))
    else rbind(measure(name, 64L), measure(name, 1000000L))
}))
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)

options(old_mode)
