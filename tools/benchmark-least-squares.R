# Rscript --vanilla tools/benchmark-least-squares.R [rows columns]
# Or source("tools/benchmark-least-squares.R") from the project root.
# Dense least squares by the explicit formula (X'X)^(-1) (X'y).
# Each timing includes the transpose, both products, inverse and final product.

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

    # Construct a full-rank design from the R model formula. The intercept
    # counts toward p. Data generation and storage conversions are untimed.
    set.seed(123L)
    data <- as.data.frame(matrix(rnorm(n * (p - 1L)), n, p - 1L))
    data$y <- rnorm(n)
    X <- stats::model.matrix(y ~ ., data = data)
    y <- X %*% (1 / seq_len(p)) + data$y
    attributes(X) <- list(dim = c(n, p))
    MX <- Matrix::Matrix(X, sparse = FALSE)
    My <- Matrix::Matrix(y, sparse = FALSE)
    rm(data)

    base_time <- system.time({
        Xt <- t(X)
        beta <- solve(Xt %*% X) %*% (Xt %*% y)
    })
    rm(Xt)

    # accelerate() needs a function for a loop-free formula. Include both
    # the compiler's inspection and the first evaluation in this timing.
    equation <- function(X, y) {
        Xt <- t(X)
        solve(Xt %*% X) %*% (Xt %*% y)
    }
    fast_time <- system.time({
        equation_fast <- accelerate::accelerate(equation)
        beta_fast <- equation_fast(X, y)
    })

    matrix_time <- system.time({
        Mt <- Matrix::t(MX)
        beta_matrix <- Matrix::solve(Mt %*% MX) %*% (Mt %*% My)
    })
    rm(Mt)

    # A returned function can execute entirely in R. Inspect the plans
    # after timing so a fallback is visible in the benchmark results.
    plans <- accelerate:::loop_stats(equation_fast)
    kernels <- sum(vapply(plans, `[[`, numeric(1L), "kernels"))
    runs <- sum(vapply(plans, `[[`, numeric(1L), "runs"))
    unchanged <- identical(equation_fast, equation)
    fast_label <- if (!runs) "accelerate (R fallback)" else "accelerate (native)"
    fast_error <- max(abs(beta_fast - beta))
    matrix_error <- max(abs(as.numeric(beta_matrix) - as.numeric(beta)))

    # At a least-squares solution the residual is orthogonal to X.
    residual <- y - X %*% beta
    normal_error <- max(abs(t(X) %*% residual)) / n
    stopifnot(identical(dim(beta), c(p, 1L)), identical(dim(beta_fast), dim(beta)),
              identical(dim(beta_matrix), dim(beta)), fast_error < 1e-9,
              matrix_error < 1e-9, normal_error < 1e-9)

    result <- data.frame(
        method = c("base R", fast_label, "Matrix"),
        elapsed_ms = 1000 * c(base_time[["elapsed"]], fast_time[["elapsed"]],
                              matrix_time[["elapsed"]]),
        max_abs_diff_vs_R = c(0, fast_error, matrix_error)
    )
    cat(sprintf("R %s, accelerate %s, Matrix %s, %s\n", getRversion(),
                packageVersion("accelerate"), packageVersion("Matrix"), R.version$platform))
    cat(sprintf("Dense X, %d x %d including intercept. One call per method, no warm-up.\n", n, p))
    cat("Timing includes accelerate() and first evaluation. Input preparation excluded.\n")
    print(result, row.names = FALSE, digits = 5)
    cat(sprintf("accelerate returned original function = %s, kernels = %d, native runs = %d\n",
                unchanged, kernels, runs))
    cat(sprintf("Max absolute X'residual / n %.3g\n", normal_error))
    invisible(result)
})
