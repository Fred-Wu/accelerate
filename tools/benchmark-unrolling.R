# Rscript --vanilla tools/benchmark-unrolling.R [results.csv]
# Run with each installed release build. Keep each call near 2^20 cell
# updates, including spans shorter than a full unrolled group.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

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
    },
    jk = function(a, x, y, batches) {
        for (b in seq_len(batches))
            for (k in seq_len(ncol(x)))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[j, k]
        a
    },
    kj = function(a, x, y, batches) {
        for (b in seq_len(batches))
            for (k in seq_len(ncol(x)))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        a
    }
)

measure <- function(n, direction, passes = as.integer(2^20 / n), trials = 15L, repeats = 10L) {
    fixed <- direction %in% c("jk", "kj")
    if (fixed) {
        batches <- as.integer(2^20 / (n * passes))
        a <- matrix(0, 1L, n)
        x <- matrix(seq_len(passes) / 7, 1L)
        y <- matrix(seq_len(n * passes) / 11, n)
        if (direction == "kj") y <- t(y)
        run <- function(fun) fun(a, x, y, batches)
    } else {
        batches <- 1L
        x <- seq_len(n) / 7
        y <- seq_len(n) / 11
        run <- function(fun) fun(x, y, 0.3, passes)
    }
    f <- updates[[direction]]
    expected <- run(f)
    g <- accelerate(f)
    stopifnot(identical(run(g), expected, num.eq = FALSE))
    samples <- numeric(trials)
    for (trial in seq_len(trials)) {
        start <- Sys.time()
        for (i in seq_len(repeats)) result <- run(g)
        seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))
        samples[trial] <- seconds * 1000 / repeats
        stopifnot(identical(result, expected, num.eq = FALSE))
    }
    stats <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(stats["kernels"] == 1, stats["runs"] == 1 + trials * repeats,
              stats["retries"] == 0)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64")) {
        stopifnot(stats["simd_elements"] == stats["runs"] * (n - n %% 2L) * passes * batches)
        if (fixed) stopifnot(stats["fixed_updates"] == stats["runs"] * batches)
    }
    data.frame(version = as.character(packageVersion("accelerate")), n, passes, batches, direction,
               jit_ms = stats[["compile_seconds"]] * 1000, cached_ms = median(samples))
}

args <- commandArgs(trailingOnly = TRUE)
sizes <- c(2L, 4L, 6:9, 1024L, 32768L, 262144L)
results <- rbind(
    do.call(rbind, lapply(sizes, function(n)
        rbind(measure(n, "forward"), measure(n, "backward")))),
    do.call(rbind, lapply(1:5, function(k)
        rbind(measure(2L, "jk", k), measure(2L, "kj", k))))
)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)

options(old_mode)
