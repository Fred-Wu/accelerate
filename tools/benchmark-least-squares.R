# Rscript --vanilla tools/benchmark-least-squares.R [rows columns]
# Use an installed release build. The README uses 1000000 50.
library(accelerate)

# Unpivoted Householder QR for well-scaled, full-rank double matrices.
ols <- function(x, y) {
    n <- nrow(x)
    p <- ncol(x)
    if (p < 1L || n < p || length(y) != n) stop("Incompatible dimensions")
    a <- cbind(x, y, deparse.level = 0L)
    last <- p + 1L
    v <- numeric(n)
    singular <- FALSE

    for (k in seq_len(p)) {
        # Choose the sign to avoid cancellation in the first entry of v.
        norm2 <- 0
        for (i in k:n) {
            v[i] <- a[i, k]
            norm2 <- norm2 + v[i] * v[i]
        }
        upper2 <- 0
        if (k > 1L) {
            for (h in seq_len(k - 1L)) upper2 <- upper2 + a[h, k] * a[h, k]
        }
        # Reject a remaining norm at most 1e-7 of the leading norm.
        if (norm2 <= 1e-14 * upper2) {
            singular <- TRUE
            break
        }
        diagonal <- sqrt(norm2)
        if (v[k] >= 0) diagonal <- -diagonal
        v[k] <- v[k] - diagonal
        tau <- -1 / (diagonal * v[k])
        a[k, k] <- diagonal

        # Apply I - tau * v %*% t(v) to the trailing columns, including y.
        for (j in (k + 1L):last) {
            dot <- 0
            for (r in k:n) dot <- dot + v[r] * a[r, j]
            scale <- tau * dot
            for (row in k:n) a[row, j] <- a[row, j] - v[row] * scale
        }
    }
    if (singular) stop("Rank-deficient design")

    # Solve R beta = (Q' y)[1:p] by back substitution.
    beta <- a[seq_len(p), last]
    for (j in p:1L) {
        beta[j] <- beta[j] / a[j, j]
        if (j > 1L) {
            for (i in seq_len(j - 1L)) beta[i] <- beta[i] - a[i, j] * beta[j]
        }
    }
    beta
}

local({
    args <- if (interactive()) character() else commandArgs(trailingOnly = TRUE)
    dims <- if (length(args)) as.numeric(args) else c(100000, 10)
    stopifnot(length(dims) == 2L, all(is.finite(dims)), all(dims == floor(dims)),
              dims[2L] >= 1, dims[1L] > dims[2L],
              dims[1L] * (dims[2L] + 1) <= .Machine$integer.max)
    n <- as.integer(dims[1L])
    p <- as.integer(dims[2L])
    set.seed(123L)
    x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
    y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

    cat(sprintf("accelerate %s, %s, %s, %d rows, %d columns\n",
                packageVersion("accelerate"), R.version.string, R.version$platform, n, p))
    elapsed <- function(expr) system.time(expr)[["elapsed"]]
    times <- c(
        "Plain R Householder QR" = elapsed(beta_loop <- ols(x, y)),
        "Accelerated QR, first call" = elapsed({
            ols_fast <- accelerate(ols)
            beta_fast <- ols_fast(x, y)
        }),
        "Accelerated QR, cached median" = median(replicate(5L, {
            seconds <- elapsed(beta_cached <- ols_fast(x, y))
            stopifnot(identical(beta_cached, beta_fast, num.eq = FALSE))
            seconds
        })),
        "Base R qr.solve" = elapsed(beta_base <- qr.solve(x, y)),
        "stats::lm.fit" = elapsed(beta_qr <- stats::lm.fit(x, y)$coefficients)
    )

    estimates <- list(beta_loop, beta_fast, beta_fast, beta_base, beta_qr)
    names(estimates) <- names(times)
    stopifnot(all(lengths(estimates) == p), identical(beta_loop, beta_fast, num.eq = FALSE))
    errors <- vapply(estimates, function(b) max(abs(b - beta_qr)), numeric(1L))
    normal_error <- max(abs(crossprod(x, y - x %*% beta_fast))) / n
    stopifnot(all(errors < 1e-9), normal_error < 1e-9)

    plans <- accelerate:::loop_stats(ols_fast)
    total <- function(field) sum(vapply(plans, `[[`, numeric(1L), field))
    stopifnot(total("runs") >= 6, total("retries") == 0)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(total("simd_elements") > 0)
    result <- data.frame(method = names(times), elapsed_s = unname(times),
                         max_abs_diff_vs_lm = unname(errors))
    print(result, row.names = FALSE)
    cat(sprintf("Plain R / accelerated first call = %.2fx\n", times[1L] / times[2L]))
    cat(sprintf("Plans = %d, kernels = %d, native runs = %d, retries = %d\n",
                length(plans), total("kernels"), total("runs"), total("retries")))
    cat(sprintf("Max absolute X'residual / n = %.3g\n", normal_error))

    # Exercise both signs, a zero leading element and a dependent column.
    design <- cbind(c(0, 2, 1, -1), c(1, -3, 2, 1))
    response <- c(3, 1, 4, 2)
    stopifnot(max(abs(ols_fast(design, response) - qr.solve(design, response))) < 1e-12,
              inherits(try(ols_fast(cbind(design, design[, 1L]), response),
                           silent = TRUE), "try-error"))
    attr(result, "plans") <- plans
    attr(result, "estimates") <- estimates
    invisible(result)
})
