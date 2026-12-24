# Rscript --vanilla tools/benchmark-update-threshold.R after installing accelerate.
library(accelerate)

updates <- lapply(list("y[k,j]" = quote(y[k, j]), "y[j,k]" = quote(y[j, k])), function(rhs) {
    substitute(for (k in seq_len(ncol(x)))
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a)))
                a[i, j] <- a[i, j] + x[i, k] * Y, list(Y = rhs))
})

# Only the forced indexed kernel needs a warm-up above the SIMD threshold
# and below the compact limit. Adaptive code specialises on its first shape.
measure <- function(expr, left, right, expected, mode) {
    automatic <- mode == "auto"
    indexed <- mode == "indexed"
    if (!automatic) {
        ptr <- accelerate:::plan(expr, single_use = indexed)
        code <- accelerate:::loop_call(ptr, expr)
    }
    if (indexed) {
        a <- matrix(0, 64L, 64L)
        x <- matrix(1, 64L, 64L)
        y <- matrix(2, 64L, 64L)
        eval(code)
        warm <- length(a) * ncol(x)
    }
    a <- matrix(0, nrow(expected), ncol(expected))
    x <- left
    y <- right
    start <- Sys.time()
    if (automatic) code <- accelerate:::prepare_loop(expr, NULL, environment())
    eval(code)
    ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000

    probe <- function() NULL
    body(probe) <- code
    counts <- accelerate:::loop_stats(probe)[[1L]]
    stopifnot(identical(a, expected), counts["kernels"] == 1, counts["retries"] == 0,
              counts["runs"] == 1L + indexed)
    compact <- counts["compact_kernels"] == 1
    if (!automatic) stopifnot(compact == indexed)
    if (indexed) {
        if (R.version$arch %in% c("x86_64", "aarch64", "arm64")) {
            paired <- nrow(a) - nrow(a) %% 2L
            stopifnot(counts["simd_elements"] - warm == paired * ncol(a) * ncol(x))
        }
        ms <- ms + counts[["compile_seconds"]] * 1000
    }
    list(ms = ms, policy = if (compact) "indexed" else "adaptive")
}

# The auto column times a fresh standalone plan on the real input, including
# preparation and compilation. Both layouts use the same values, with
# distinct entries for each column and pass. All sums are exact doubles.
compare <- function(rows, columns, passes, trials = 8L) {
    x <- matrix(1, rows, passes)
    y <- matrix(seq_len(columns * passes) + 0, columns, passes)
    inputs <- list("y[k,j]" = t(y), "y[j,k]" = y)
    expected <- matrix(rowSums(y), rows, columns, byrow = TRUE)
    layouts <- names(updates)
    methods <- c("indexed", "adaptive", "auto")
    times <- array(NA_real_, c(trials, length(layouts), length(methods)),
                   dimnames = list(NULL, layouts, methods))
    policy <- setNames(character(length(layouts)), layouts)
    for (trial in seq_len(trials)) {
        # Pair the layouts within each method and reverse both orders.
        for (mode in if (trial %% 2L) methods else rev(methods)) {
            for (layout in if (trial %% 2L) layouts else rev(layouts)) {
                result <- measure(updates[[layout]], x, inputs[[layout]], expected, mode)
                times[trial, layout, mode] <- result$ms
                if (mode == "auto") policy[layout] <- result$policy
            }
        }
    }
    data.frame(layout = layouts, rows, columns, passes,
               assignments = as.double(rows) * columns * passes, policy,
               round(apply(times, 2:3, median), 3), row.names = NULL)
}

# Sample both architectures' boundaries on every runner for direct comparison.
cases <- rbind(
    cbind(256L, 512L, c(8L, 13:16, 23:25, 32L, 40L)),
    cbind(32L, 1024L, c(32L, 55:57, 64L, 95:97, 128L, 160L)),
    cbind(32768L, 2L, c(16L, 32L, 39:41, 48L, 63:65, 80L, 96L)),
    cbind(4L, 128L, c(2048L, 3071:3073, 4095:4097, 5120L, 6144L)),
    cbind(1L, 1L, c(524288L, 786431:786433, 1048576L, 1310720L)),
    cbind(1L, 2L, c(393216L, 524288L, 589823:589825, 655359:655361, 786432L, 1048576L)),
    cbind(1L, 3L, c(349525L, 393215:393217, 436906L, 524288L, 611668:611670, 699050L, 786432L)),
    cbind(2L, 1L, c(393216L, 524287:524289, 655360L)),
    cbind(2L, 2L, c(196608L, 262144L, 294911:294913, 327679:327681, 393216L, 524288L)),
    cbind(2L, 3L, c(174762L, 196607:196609, 218453L, 262144L, 305833:305835, 349525L, 393216L))
)
invisible(compare(128L, 64L, 2L, trials = 2L))
results <- lapply(seq_len(nrow(cases)), function(i) compare(cases[i, 1L], cases[i, 2L], cases[i, 3L]))
cat(R.version.string, R.version$platform, "\n")
if (.Platform$OS.type == "windows") cat(Sys.getenv("PROCESSOR_IDENTIFIER"), "\n")
cat("Median milliseconds\n")
print(do.call(rbind, results), row.names = FALSE)

# Compare standalone column and pass loops with the row loops above.
orders <- list(
    columns = quote(for (i in 1L:nrow(a)) for (k in 1L:ncol(x)) for (j in 1L:ncol(a))
        a[i, j] <- a[i, j] + x[i, k] * y[j, k]),
    passes = quote(for (i in seq_len(nrow(a))) for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
        a[i, j] <- a[i, j] + x[i, k] * y[j, k])
)
for (passes in c(8L, 9L, 48L)) {
    x <- matrix(1, 512L, passes)
    y <- matrix(2, 128L, passes)
    expected <- matrix(2 * passes, 512L, 128L)
    for (axis in names(orders)) {
        trials <- replicate(8L, measure(orders[[axis]], x, y, expected, "auto"), simplify = FALSE)
        cat("Inner", axis, length(expected) * passes, "assignments,", trials[[1L]]$policy,
            median(vapply(trials, `[[`, numeric(1), "ms")), "ms\n")
    }
}
