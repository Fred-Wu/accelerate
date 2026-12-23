# Rscript --vanilla tools/benchmark-unrolling.R [results.csv]
# Run with both installed release builds. Use the same total number of
# updates at each length to separate loop overhead from the working set.
library(accelerate)

updates <- list(
    forward = function(x, y, scale, passes) {
        for (k in seq_len(passes))
            for (i in seq_along(x)) y[i] <- y[i] - x[i] * scale
        y
    },
    backward = function(x, y, scale, passes) {
        for (k in seq_len(passes))
            for (i in length(x):1L) y[i] <- y[i] - x[i] * scale
        y
    }
)

measure <- function(n, direction, trials = 15L, repeats = 10L) {
    passes <- as.integer(2^20 / n)
    x <- seq_len(n) / 7
    y <- seq_len(n) / 11
    f <- updates[[direction]]
    expected <- f(x, y, 0.3, passes)
    g <- accelerate(f)
    stopifnot(identical(g(x, y, 0.3, passes), expected, num.eq = FALSE))
    samples <- numeric(trials)
    for (trial in seq_len(trials)) {
        start <- Sys.time()
        for (i in seq_len(repeats)) result <- g(x, y, 0.3, passes)
        seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))
        samples[trial] <- seconds * 1000 / repeats
        stopifnot(identical(result, expected, num.eq = FALSE))
    }
    stats <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(stats["kernels"] == 1, stats["runs"] == 1 + trials * repeats,
              stats["retries"] == 0)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(stats["simd_elements"] == stats["runs"] * n * passes)
    data.frame(version = as.character(packageVersion("accelerate")), n, passes, direction,
               jit_ms = stats[["compile_seconds"]] * 1000, cached_ms = median(samples))
}

args <- commandArgs(trailingOnly = TRUE)
results <- do.call(rbind, lapply(c(1024L, 32768L, 262144L), function(n)
    do.call(rbind, lapply(names(updates), function(direction) measure(n, direction)))))
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)
