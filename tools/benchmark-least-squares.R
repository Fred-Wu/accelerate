# Rscript --vanilla tools/benchmark-least-squares.R [rows columns]
# Or source("tools/benchmark-least-squares.R") from the project root.
# The loop solver assumes a well-conditioned, full-rank design.

local({
    args <- if (interactive()) character() else commandArgs(trailingOnly = TRUE)
    dims <- if (length(args)) as.numeric(args) else c(100000, 10)
    stopifnot(length(dims) == 2L, all(is.finite(dims)), all(dims == floor(dims)),
              dims[2L] >= 1, dims[1L] > dims[2L], prod(dims) <= .Machine$integer.max)
    n <- as.integer(dims[1L])
    p <- as.integer(dims[2L])
    if (file.exists("inst/include/accelerate.h")) {
        devtools::load_all(".", quiet = TRUE, export_all = FALSE)
    } else {
        library(accelerate)
    }
    if (!requireNamespace("Matrix", quietly = TRUE)) stop("Install Matrix to run this benchmark")

    lu_factor <- function(a) {
        n <- nrow(a)
        if (!is.matrix(a) || n < 1L || ncol(a) != n) stop("Expected a square matrix")
        if (!is.numeric(a) || any(!is.finite(a))) stop("Expected finite numeric entries")
        perm <- seq_len(n)
        singular <- FALSE

        for (k in seq_len(n)) {
            # Pivot on the largest absolute entry and swap whole rows.
            pivot <- k
            for (r in k:n) {
                if (abs(a[r, k]) > abs(a[pivot, k])) pivot <- r
            }
            if (a[pivot, k] == 0) {
                singular <- TRUE
                break
            }
            if (pivot != k) {
                for (col in seq_len(n)) {
                    tmp <- a[k, col]
                    a[k, col] <- a[pivot, col]
                    a[pivot, col] <- tmp
                }
                old <- perm[k]
                perm[k] <- perm[pivot]
                perm[pivot] <- old
            }

            # Scale the column and apply a rank-one update, one column at a time.
            if (k < n) {
                for (i in (k + 1L):n) a[i, k] <- a[i, k] / a[k, k]
                for (j in (k + 1L):n) {
                    u <- a[k, j]
                    for (row in (k + 1L):n) a[row, j] <- a[row, j] - a[row, k] * u
                }
            }
        }
        if (singular) stop("Singular matrix")
        list(lu = a, perm = perm)
    }

    ols <- function(x, y, factorise) {
        n <- nrow(x)
        p <- ncol(x)
        if (p < 1L || n < p || length(y) != n) stop("Incompatible dimensions")
        a <- matrix(0, p, p)
        b <- numeric(p)

        # Form the upper triangle of X'X and mirror it for LU.
        for (j in seq_len(p)) {
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(n)) s <- s + x[i, k] * x[i, j]
                a[k, j] <- s
            }
        }
        if (p > 1L) {
            for (j in seq_len(p - 1L)) {
                for (i in (j + 1L):p) a[i, j] <- a[j, i]
            }
        }

        # Compute X'y in a separate pass over the columns.
        for (j in seq_len(p)) {
            s <- 0
            for (i in seq_len(n)) s <- s + x[i, j] * y[i]
            b[j] <- s
        }

        # Permute X'y and solve with the unit lower triangular factor L.
        factors <- factorise(a)
        a <- factors$lu
        b <- b[factors$perm]
        if (p > 1L) {
            for (j in seq_len(p - 1L)) {
                for (i in (j + 1L):p) b[i] <- b[i] - a[i, j] * b[j]
            }
        }

        # Back substitute with the upper triangular factor U.
        for (j in p:1L) {
            b[j] <- b[j] / a[j, j]
            if (j > 1L) {
                for (i in seq_len(j - 1L)) b[i] <- b[i] - a[i, j] * b[j]
            }
        }
        b
    }
    # Match the README's top-level functions for R byte compilation.
    environment(lu_factor) <- globalenv()
    environment(ols) <- globalenv()

    # The intercept counts toward p. Keep generation and conversions untimed.
    set.seed(123L)
    x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
    y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)
    mx <- Matrix::Matrix(x, sparse = FALSE)
    my <- Matrix::Matrix(y, sparse = FALSE)

    elapsed <- function(expr) system.time(expr)[["elapsed"]]
    times <- c(
        "Plain R loops" = elapsed(beta_loop <- ols(x, y, lu_factor)),
        "Accelerated OLS and LU, first call" = elapsed({
            lu_fast <- accelerate::accelerate(lu_factor)
            ols_fast <- accelerate::accelerate(ols)
            beta_fast <- ols_fast(x, y, lu_fast)
        }),
        "Base R crossprod and solve" = elapsed(beta_base <- solve(crossprod(x), crossprod(x, y))),
        "Matrix crossprod and solve" = elapsed({
            beta_matrix <- Matrix::solve(Matrix::crossprod(mx), Matrix::crossprod(mx, my))
        }),
        "stats::lm.fit (QR)" = elapsed(beta_qr <- stats::lm.fit(x, y)$coefficients)
    )

    # Check the coefficients and inspect the timed call without running it again.
    estimates <- list(beta_loop, beta_fast, beta_base, beta_matrix, beta_qr)
    names(estimates) <- names(times)
    stopifnot(all(lengths(estimates) == p), identical(beta_loop, beta_fast))
    errors <- vapply(estimates, function(b) max(abs(as.numeric(b) - beta_qr)), numeric(1L))
    normal_error <- max(abs(crossprod(x, y - x %*% beta_fast))) / n
    stopifnot(all(errors < 1e-9), normal_error < 1e-9)

    ols_plans <- accelerate:::loop_stats(ols_fast)
    lu_plans <- accelerate:::loop_stats(lu_fast)
    plans <- c(ols_plans, lu_plans)
    runs <- function(plans) sum(vapply(plans, `[[`, numeric(1L), "runs"))
    total <- function(field) sum(vapply(plans, `[[`, numeric(1L), field))
    stopifnot(runs(ols_plans) > 0, runs(lu_plans) > 0, total("retries") == 0)
    result <- data.frame(method = names(times), elapsed_s = unname(times),
                         max_abs_diff_vs_qr = unname(errors))
    print(result, row.names = FALSE)
    cat(sprintf("Plans = %d, kernels = %d, native runs = %d, retries = %d\n",
                length(plans), total("kernels"), total("runs"), total("retries")))
    cat(sprintf("OLS native runs = %d, LU native runs = %d\n", runs(ols_plans), runs(lu_plans)))
    cat(sprintf("Max absolute X'residual / n = %.3g\n", normal_error))

    # Force two successive row swaps after capturing the timed counters.
    design <- cbind(1, c(1, -2, -1, -2), c(1, 3, -2, 4))
    response <- c(3, 1, 4, 2)
    factors <- lu_fast(crossprod(design))
    stopifnot(identical(factors$perm, c(3L, 1L, 2L)),
              max(abs(ols_fast(design, response, lu_fast) -
                      stats::lm.fit(design, response)$coefficients)) < 1e-12)

    attr(result, "plans") <- plans
    attr(result, "estimates") <- estimates
    invisible(result)
})
