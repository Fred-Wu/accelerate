# Rscript --vanilla tools/benchmark-update-width.R [results.csv]
# For the 0.0.5 comparison run this file with each installed release and
# compare the direct rows by shape and layout. The general rows measure
# the same version's fallback. JIT time is separate from cached execution.
library(accelerate)
version <- as.character(packageVersion("accelerate"))

updates <- list(
    jk = function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a)))
                    a[i, j] <- a[i, j] + x[i, k] * y[j, k]
        list(a, i, j, k)
    },
    kj = function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a)))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    }
)

counts <- function(g) accelerate:::loop_stats(g)[[1L]]
packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
measure <- function(rows, columns, passes = 100000L, trials = 15L, repeats = 2L) {
    # Dyadic fractions keep the reference product exact for these inputs.
    a <- matrix(((seq_len(rows * columns) %% 17L) - 8) / 16, rows)
    x <- matrix(((seq_len(rows * passes) %% 23L) - 11) / 16, rows)
    y <- matrix(((seq_len(columns * passes) %% 43L) - 19) / 32, columns)
    inputs <- list(jk = y, kj = t(y))
    expected <- list(a + x %*% inputs$kj, rows, columns, passes)
    do.call(rbind, lapply(names(updates), function(layout) {
        right <- inputs[[layout]]
        f <- updates[[layout]]
        direct <- accelerate(f)
        stopifnot(identical(direct(a, x, right), expected, num.eq = FALSE))
        specialized <- "fixed_updates" %in% names(counts(direct)) && packed &&
            rows <= 4L && columns <= 16L
        paths <- list(direct = direct)
        if (specialized) {
            # Compile the same loop on a 5 x 1 input so the cached kernel
            # has no specialization. It uses the general path on the real data.
            general <- accelerate(f)
            tall <- matrix(1, 5L, 1L)
            one <- matrix(1, 1L, 1L)
            invisible(general(tall, tall, one))
            paths$general <- general
        }
        samples <- matrix(NA_real_, trials, length(paths))
        for (trial in 0:trials) {
            order <- seq_along(paths)
            if (trial %% 2L) order <- rev(order)
            for (j in order) {
                g <- paths[[j]]
                start <- Sys.time()
                for (r in seq_len(repeats)) result <- g(a, x, right)
                ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
                if (trial > 0L) samples[trial, j] <- ms / repeats
                stopifnot(identical(result, expected, num.eq = FALSE))
            }
        }
        do.call(rbind, lapply(seq_along(paths), function(j) {
            stats <- counts(paths[[j]])
            stopifnot(stats["kernels"] == 1, stats["retries"] == 0,
                      stats["runs"] == 1 + (trials + 1) * repeats)
            if ("fixed_updates" %in% names(stats))
                stopifnot(stats["fixed_updates"] == if (specialized && j == 1L) stats["runs"] else 0)
            data.frame(version, rows, columns, layout, passes, path = names(paths)[j],
                       jit_ms = stats[["compile_seconds"]] * 1000,
                       cached_ms = median(samples[, j]))
        }))
    }))
}

args <- commandArgs(trailingOnly = TRUE)
set.seed(7459)
shapes <- expand.grid(rows = 1:4, columns = 1:16)
results <- do.call(rbind, lapply(sample(nrow(shapes)), function(i)
    measure(shapes$rows[i], shapes$columns[i])))
results <- results[order(results$rows, results$columns, results$layout, results$path), ]
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)
