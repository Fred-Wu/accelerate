# Rscript --vanilla tools/benchmark-jit.R
# Compare the cost of compiling one standalone loop with a reusable function.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

measure <- function(label, expr, n) {
    x <- seq_len(n) / n
    y <- numeric(n)
    total <- 0
    f <- function(x, y, total) NULL
    body(f) <- substitute({ LOOP; list(y, total) }, list(LOOP = expr))
    expected <- f(x, y, total)
    clock <- function() as.numeric(Sys.time())
    trial <- function(x) {
        y <- numeric(n)
        total <- 0
        force(x)
        probe <- function() NULL
        start <- clock()
        body(probe) <- accelerate:::prepare_loop(expr, NULL, environment())
        eval(body(probe))
        elapsed <- clock() - start
        stopifnot(identical(list(y, total), expected, num.eq = FALSE))
        s <- accelerate:::loop_stats(probe)[[1L]]
        stopifnot(s["runs"] == 1, s["retries"] == 0)
        c(elapsed, s[["compile_seconds"]], s[["simd_elements"]])
    }
    once <- apply(replicate(7L, trial(x)), 1L, median)
    start <- clock()
    g <- accelerate(f)
    value <- g(x, y, total)
    first <- clock() - start
    stopifnot(identical(value, expected, num.eq = FALSE))
    cached <- replicate(9L, {
        start <- clock()
        value <- g(x, y, total)
        elapsed <- clock() - start
        stopifnot(identical(value, expected, num.eq = FALSE))
        elapsed
    })
    s <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(s["runs"] == 10, s["retries"] == 0)
    data.frame(case = label, n, once_ms = once[1L] * 1000, once_jit_ms = once[2L] * 1000,
               once_simd = once[3L], first_ms = first * 1000, jit_ms = s[["compile_seconds"]] * 1000,
               cached_ms = median(cached) * 1000, simd = s[["simd_elements"]] / s[["runs"]])
}

cases <- list(
    linear = quote(for (i in seq_along(x)) y[i] <- x[i] * 2 + 1),
    repeated = quote(for (j in 1L:4L) for (i in seq_along(x)) y[i] <- y[i] + x[i]),
    arithmetic = quote(for (i in seq_along(x)) y[i] <- x[i] / (1 + x[i] * x[i]) + x[i]^2),
    sum = quote(for (i in seq_along(x)) total <- total + x[i])
)
for (label in names(cases)) {
    sizes <- c(8L, 2048L, 2049L, 8192L, 32768L, 32770L, 65536L, 1048576L)
    print(do.call(rbind, lapply(sizes, function(n) measure(label, cases[[label]], n))),
          row.names = FALSE, digits = 4L)
}

options(old_mode)
