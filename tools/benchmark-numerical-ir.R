# Run with Rscript --vanilla tools/benchmark-numerical-ir.R [results.csv]
# Select the installed revision with R_LIBS and keep the hardware fixed.
library(accelerate)
set.seed(24L)
args <- commandArgs(trailingOnly = TRUE)
options(accelerate.numeric.mode = "relaxed")
matrix_data <- function(m, n) matrix(runif(m * n, -1, 1), m, n)

plain <- function(a, x, y) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
            a[i, j] <- s
        }
    a
}
scaled <- function(a, x, y) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
            a[i, j] <- 1.5 * s + 0.5 * a[i, j]
        }
    a
}
transposed <- function(a, x, y) {
    for (i in seq_len(nrow(a)))
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (k in seq_len(nrow(x))) s <- s - y[j, k] * x[k, i]
            a[i, j] <- s / (1 + abs(s))
        }
    a
}
shifted <- function(a, x, y) {
    for (k in 0:(ncol(x) - 1L))
        for (j in 0:(ncol(a) - 1L))
            for (i in 0:(nrow(a) - 1L))
                a[i + 1L, j + 1L] <- a[i + 1L, j + 1L] + x[i + 1L, k + 1L] * y[k + 1L, j + 1L]
    a
}
offset_product <- function(a, x) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in 1:(nrow(x) - 1L)) s <- s + x[i, k] * x[k + 1L, j]
            a[i, j] <- s / 2
        }
    a
}
range_columns <- function(a, x) {
    for (j in 1:length(a)) {
        s <- 0
        for (k in 1:nrow(x)) s <- s + x[k, j]
        a[j] <- s / 2
    }
    a
}
shifted_columns <- function(a, x) {
    for (j in 1:length(a)) {
        s <- 0
        for (k in 1:nrow(x)) s <- s + x[k, j + 1L]
        a[j] <- s / 2
    }
    a
}
gram <- function(a, x) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k] * x[j, k]
            a[i, j] <- s
        }
    a
}
columns <- function(a, x, y) {
    for (j in seq_along(a)) {
        s <- 0
        for (k in seq_len(nrow(x))) s <- s + x[k, j] * y[k]
        a[j] <- (s + a[j]) / 2
    }
    a
}
shallow <- function(a, x) {
    for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k]
            a[i, j] <- s + a[i, j]
        }
    a
}
vector <- function(x, y) 2 * x - y / (1 + abs(x))
scan <- function(x, y) {
    s <- 0
    for (i in seq_along(x)) {
        s <- s + x[i] * y[i]
        y[i] <- s
    }
    y
}
bench <- function(name, fun, inputs, expected, threads) {
    force(inputs)
    force(expected)
    options(accelerate.threads = threads)
    start <- as.numeric(Sys.time())
    g <- accelerate(fun)
    run <- function() do.call(g, inputs)
    first <- run()
    first_ms <- 1000 * (as.numeric(Sys.time()) - start)
    stopifnot(isTRUE(all.equal(first, expected, tolerance = 1e-10)))
    counters <- function() Reduce(`+`, accelerate:::loop_stats(g))
    before <- counters()
    invisible(run())
    delta <- counters() - before
    stopifnot(delta["runs"] > 0, delta["retries"] == 0)
    # Batch short calls for systems with millisecond clocks.
    start <- as.numeric(Sys.time())
    invisible(run())
    batch <- max(1L, min(100L, ceiling(0.01 / max(1e-6, as.numeric(Sys.time()) - start))))
    elapsed <- replicate(9L, {
        start <- as.numeric(Sys.time())
        for (i in seq_len(batch)) run()
        1000 * (as.numeric(Sys.time()) - start) / batch
    })
    stopifnot(counters()["retries"] == 0)
    data.frame(case = name, threads = threads, first_ms = first_ms, median_ms = median(elapsed),
               compilation_ms = 1000 * before[["compile_seconds"]],
               packed_panels = delta[["packed_panels"]], simd = delta[["simd_elements"]],
               shared_panels = unname(delta["shared_panels"]), workers = delta[["workers"]])
}
# Changing the aspect ratio changes how often a packed operand can be reused.
# Report M x K x N for an M x K matrix multiplied by a K x N matrix.
dense <- function(m, k, n) {
    a <- matrix_data(m, n)
    x <- matrix_data(m, k)
    y <- matrix_data(k, n)
    z <- x %*% y
    size <- paste(m, k, n, sep = "x")
    do.call(rbind, lapply(c(1L, 2L), function(threads) {
        rbind(bench(paste0("plain_", size), plain, list(a, x, y), z, threads),
              bench(paste0("scaled_", size), scaled, list(a, x, y), 1.5 * z + 0.5 * a, threads),
              bench(paste0("transposed_", size), transposed, list(a, t(x), t(y)),
                    -z / (1 + abs(z)), threads))
    }))
}
a <- matrix_data(512L, 512L)
x <- matrix_data(512L, 512L)
y <- matrix_data(512L, 512L)
z <- x %*% y
eye <- diag(nrow(x))
diagonal <- diag(diag(x))
band <- x * (abs(row(x) - col(x)) <= 2)
block <- x[1:192, 1:192]
block_eye <- diag(192L)
block_band <- band[1:192, 1:192]
triangle <- y * upper.tri(y, diag = TRUE)
one_x <- x[, 1, drop = FALSE]
one_y <- y[1, , drop = FALSE]
small <- x[1:128, 1:128]
short_x <- x[, 1:4]
short_y <- y[1:4, ]
short_z <- short_x %*% short_y
two <- x[, 1:2]
window_x <- x[, 1:128]
window_y <- y[1:128, ]
v <- matrix_data(1537L, 439L)
w <- runif(nrow(v))
b <- runif(ncol(v))
u <- runif(1000000L)
r <- runif(length(u))
thin <- matrix_data(7L, 32768L)
results <- do.call(rbind, lapply(c(1L, 2L), function(n) {
    rbind(bench("plain", plain, list(a, x, y), z, n),
          bench("scaled", scaled, list(a, x, y), 1.5 * z + 0.5 * a, n),
          bench("short", scaled, list(a, short_x, short_y), 1.5 * short_z + 0.5 * a, n),
          bench("shallow", shallow, list(a, two), a + rowSums(two), n),
          bench("transposed", transposed, list(a, t(x), t(y)), -z / (1 + abs(z)), n),
          bench("columns", columns, list(b, v, w), (drop(crossprod(v, w)) + b) / 2, n),
          bench("elementwise", vector, list(u, r), vector(u, r), n),
          bench("scan", scan, list(u, r), scan(u, r), n),
          bench("small", plain, list(small, small, small), small %*% small, n),
          bench("rank_one", plain, list(a, one_x, one_y), one_x %*% one_y, n),
          bench("identity", plain, list(a, x, eye), x, n),
          bench("right_identity_192", plain, list(block, block, block_eye), block, n),
          bench("right_band_192", plain, list(block, block, block_band), block %*% block_band, n),
          bench("diagonal", plain, list(a, diagonal, y), diagonal %*% y, n),
          bench("band", plain, list(a, band, y), band %*% y, n),
          bench("triangle", plain, list(a, x, triangle), x %*% triangle, n),
          bench("gram", gram, list(a, x), tcrossprod(x), n),
          bench("shifted_short", shifted, list(a, two, y[1:2, ]), a + two %*% y[1:2, ], n),
          bench("shifted", shifted, list(a, window_x, window_y), a + window_x %*% window_y, n),
          bench("offset_product", offset_product, list(small, small),
                (small[, -128L] %*% small[-1L, ]) / 2, n),
          bench("shifted_columns", shifted_columns, list(double(ncol(thin)), cbind(0, thin)),
                colSums(thin) / 2, n),
          bench("range_columns", range_columns, list(double(ncol(thin)), thin),
                colSums(thin) / 2, n))
}))
results <- rbind(results, dense(192L, 16L, 4096L), dense(4032L, 1536L, 20L), dense(4032L, 512L, 63L),
                 dense(129L, 321L, 2051L), dense(10080L, 64L, 20L), dense(4603L, 288L, 27L),
                 dense(2453L, 513L, 25L), dense(1024L, 1024L, 1024L), dense(1536L, 1536L, 1536L))
print(results, row.names = FALSE)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)

# Fresh standalone plans include compilation in every call.
one_shot <- function() {
    a <- x <- y <- matrix(1, 5L, 5L)
    accelerate(for (j in seq_len(ncol(a)))
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
            a[i, j] <- s + a[i, j]
        })
    stopifnot(all(a == 6))
}
options(accelerate.threads = 1L)
one_shot()
elapsed <- replicate(9L, {
    start <- as.numeric(Sys.time())
    for (i in seq_len(10L)) one_shot()
    100 * (as.numeric(Sys.time()) - start)
})
cat("Standalone 5x5 product including compilation (ms)", median(elapsed), "\n")
