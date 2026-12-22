# Rscript --vanilla tools/benchmark-update-threshold.R after installing accelerate.
# Each timing includes preparation, compilation and one standalone execution.
library(accelerate)

measure <- function(rows, columns, passes) {
    a <- matrix(0, rows, columns)
    x <- matrix(1, rows, passes)
    y <- matrix(2, passes, columns)
    start <- Sys.time()
    accelerate(for (k in seq_len(ncol(x)))
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a)))
                a[i, j] <- a[i, j] + x[i, k] * y[k, j])
    elapsed <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    stopifnot(all(a == 2 * passes))
    elapsed
}

# Vary one dimension on either side of 2^20 assignments. Preserve row
# parity and column grouping so a scalar tail cannot explain the difference.
offset <- -1:1
cases <- rbind(
    cbind(rows = 256L, columns = 512L + 4L * offset, passes = 8L),
    cbind(32L, 1024L + 4L * offset, 32L),
    cbind(32768L + 2L * offset, 2L, 16L),
    cbind(2L, 2L, 262144L + offset)
)
run <- function(i) measure(cases[i, 1L], cases[i, 2L], cases[i, 3L])
indices <- seq_len(nrow(cases))
invisible(vapply(indices, run, numeric(1L)))
timings <- matrix(NA_real_, nrow(cases), 10L)
for (trial in seq_len(ncol(timings))) {
    ids <- if (trial %% 2L) indices else rev(indices)
    timings[ids, trial] <- vapply(ids, run, numeric(1L))
}
cat(R.version.string, R.version$platform, "\n")
print(data.frame(cases, assignments = apply(cases, 1L, prod),
                 median_ms = round(apply(timings, 1L, median), 3)), row.names = FALSE)
