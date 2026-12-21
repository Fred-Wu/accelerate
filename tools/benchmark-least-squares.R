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

    ols <- function(x, y) {
        n <- nrow(x)
        p <- ncol(x)
        rhs <- p + 1L
        a <- matrix(0, p, rhs)

        # Store the upper triangle of X'X and the last column X'y.
        for (j in seq_len(p)) {
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(n)) s <- s + x[i, k] * x[i, j]
                a[k, j] <- s
            }
            v <- 0
            for (r in seq_len(n)) v <- v + x[r, j] * y[r]
            a[j, rhs] <- v
        }

        # Eliminate one column at a time using symmetry.
        for (k in seq_len(p - 1L)) {
            for (i in (k + 1L):p) {
                mult <- a[k, i] / a[k, k]
                for (j in i:rhs) a[i, j] <- a[i, j] - mult * a[k, j]
            }
        }

        # Solve for the coefficients by back substitution.
        b <- numeric(p)
        for (i in p:1L) {
            s <- a[i, rhs]
            if (i < p) {
                for (j in (i + 1L):p) s <- s - a[i, j] * b[j]
            }
            b[i] <- s / a[i, i]
        }
        b
    }
    # Match the README's top-level function so R can byte-compile it on
    # the first call. Keep the benchmark's own variables local.
    environment(ols) <- globalenv()

    # The intercept counts toward p. Keep generation and conversions untimed.
    set.seed(123L)
    x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
    y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)
    mx <- Matrix::Matrix(x, sparse = FALSE)
    my <- Matrix::Matrix(y, sparse = FALSE)

    elapsed <- function(expr) system.time(expr)[["elapsed"]]
    times <- c(
        "Plain R loops" = elapsed(beta_loop <- ols(x, y)),
        "accelerate(ols) and first call" = elapsed({
            ols_fast <- accelerate::accelerate(ols)
            beta_fast <- ols_fast(x, y)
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

    plans <- accelerate:::loop_stats(ols_fast)
    total <- function(field) sum(vapply(plans, `[[`, numeric(1L), field))
    result <- data.frame(method = names(times), elapsed_s = unname(times),
                         max_abs_diff_vs_qr = unname(errors))
    print(result, row.names = FALSE)
    cat(sprintf("Plans = %d, kernels = %d, native runs = %d, retries = %d\n",
                length(plans), total("kernels"), total("runs"), total("retries")))
    cat(sprintf("Max absolute X'residual / n = %.3g\n", normal_error))
    attr(result, "plans") <- plans
    attr(result, "estimates") <- estimates
    invisible(result)
})
