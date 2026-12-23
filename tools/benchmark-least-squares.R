# Rscript --vanilla tools/benchmark-least-squares.R [rows columns]
# Use an installed release build. The README uses 1000000 50.
library(accelerate)

# Unpivoted Householder QR for well-scaled, full-rank double matrices.
qr_factor <- function(x) {
    n <- nrow(x)
    p <- ncol(x)
    if (p < 1L || n < p) stop("Expected at least as many rows as columns")
    v <- numeric(n)
    tau <- numeric(p)
    singular <- FALSE

    for (k in seq_len(p)) {
        norm2 <- 0
        for (i in k:n) norm2 <- norm2 + x[i, k] * x[i, k]
        upper2 <- 0
        if (k > 1L) {
            for (h in seq_len(k - 1L)) upper2 <- upper2 + x[h, k] * x[h, k]
        }
        if (norm2 <= 1e-14 * upper2) {
            singular <- TRUE
            break
        }

        # Choose the opposite sign to avoid cancellation in the reflector.
        diagonal <- sqrt(norm2)
        if (x[k, k] >= 0) diagonal <- -diagonal
        leading <- x[k, k] - diagonal
        tau[k] <- -leading / diagonal
        x[k, k] <- diagonal
        v[k] <- 1
        if (k < n) {
            for (r in (k + 1L):n) {
                v[r] <- x[r, k] / leading
                x[r, k] <- v[r]
            }
        }

        # Apply the reflector to the remaining columns of x.
        if (k < p) {
            for (j in (k + 1L):p) {
                dot <- 0
                for (t in k:n) dot <- dot + v[t] * x[t, j]
                scale <- tau[k] * dot
                for (row in k:n) x[row, j] <- x[row, j] - v[row] * scale
            }
        }
    }
    if (singular) stop("Rank-deficient design")
    # R occupies the upper triangle. Reflector tails are stored below it.
    list(qr = x, tau = tau)
}

ols <- function(x, y, factorise) {
    n <- nrow(x)
    p <- ncol(x)
    if (length(y) != n) stop("Incompatible dimensions")
    factors <- factorise(x)
    a <- factors$qr
    tau <- factors$tau

    # Apply the stored reflectors in order to compute Q' y.
    for (k in seq_len(p)) {
        dot <- y[k]
        if (k < n) {
            for (i in (k + 1L):n) dot <- dot + a[i, k] * y[i]
        }
        scale <- tau[k] * dot
        y[k] <- y[k] - scale
        if (k < n) {
            for (r in (k + 1L):n) y[r] <- y[r] - a[r, k] * scale
        }
    }

    # Solve R beta = (Q' y)[1:p] by back substitution.
    beta <- y[seq_len(p)]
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
              prod(dims) <= .Machine$integer.max)
    n <- as.integer(dims[1L])
    p <- as.integer(dims[2L])
    set.seed(123L)
    x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
    y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

    cat(sprintf("accelerate %s, %s, %s, %d rows, %d columns\n",
                packageVersion("accelerate"), R.version.string, R.version$platform, n, p))
    elapsed <- function(expr) system.time(expr)[["elapsed"]]
    times <- c(
        "Plain R Householder QR" = elapsed(beta_loop <- ols(x, y, qr_factor)),
        "Accelerated OLS and QR, first call" = elapsed({
            qr_fast <- accelerate(qr_factor)
            ols_fast <- accelerate(ols)
            beta_fast <- ols_fast(x, y, qr_fast)
        }),
        "Accelerated OLS and QR, cached median" = median(replicate(5L, {
            seconds <- elapsed(beta_cached <- ols_fast(x, y, qr_fast))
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

    qr_plans <- accelerate:::loop_stats(qr_fast)
    ols_plans <- accelerate:::loop_stats(ols_fast)
    plans <- c(qr_plans, ols_plans)
    runs <- function(plans) sum(vapply(plans, `[[`, numeric(1L), "runs"))
    total <- function(field) sum(vapply(plans, `[[`, numeric(1L), field))
    stopifnot(runs(qr_plans) >= 6, runs(ols_plans) >= 6, total("retries") == 0)
    # The first reflector tail needs two entries to use a SIMD pair.
    if (n >= 3L && R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(total("simd_elements") > 0)
    result <- data.frame(method = names(times), elapsed_s = unname(times),
                         max_abs_diff_vs_lm = unname(errors))
    print(result, row.names = FALSE)
    cat(sprintf("Plain R / accelerated first call = %.2fx\n", times[1L] / times[2L]))
    cat(sprintf("Plans = %d, kernels = %d, native runs = %d, retries = %d\n",
                length(plans), total("kernels"), total("runs"), total("retries")))
    cat(sprintf("QR native runs = %d, OLS native runs = %d\n", runs(qr_plans), runs(ols_plans)))
    cat(sprintf("Max absolute X'residual / n = %.3g\n", normal_error))

    # Recover the design by applying the stored reflectors to R in reverse.
    design <- cbind(c(0, 2, 1, -1), c(1, -3, 2, 1))
    response <- c(3, 1, 4, 2)
    factors <- qr_fast(design)
    reconstructed <- factors$qr
    reconstructed[lower.tri(reconstructed)] <- 0
    for (k in ncol(design):1L) {
        v <- numeric(nrow(design))
        v[k] <- 1
        below <- (k + 1L):nrow(design)
        v[below] <- factors$qr[below, k]
        reconstructed <- reconstructed - factors$tau[k] * v %*% crossprod(v, reconstructed)
    }
    stopifnot(identical(factors, qr_factor(design), num.eq = FALSE),
              max(abs(reconstructed - design)) < 1e-12,
              max(abs(ols_fast(design, response, qr_fast) - qr.solve(design, response))) < 1e-12,
              inherits(try(qr_fast(cbind(design, design[, 1L])), silent = TRUE), "try-error"))
    attr(result, "plans") <- plans
    attr(result, "estimates") <- estimates
    invisible(result)
})
