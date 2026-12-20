# Rscript --vanilla tools/benchmark-matrices.R [nrow ncol]
# Also works with source("tools/benchmark-matrices.R") from the project root.
# Benchmark dependencies are matrixStats and Matrix. No warm-up calls.

local({
    args <- if (interactive()) character() else commandArgs(trailingOnly = TRUE)
    dims <- if (length(args)) as.numeric(args) else c(10000, 1000)
    stopifnot(length(dims) == 2L, all(is.finite(dims)), all(dims >= 2),
              all(dims == floor(dims)), prod(dims) <= .Machine$integer.max)
    nr <- as.integer(dims[1L])
    nc <- as.integer(dims[2L])
    if (file.exists("inst/include/accelerate.h")) {
        devtools::load_all(".", quiet = TRUE, export_all = FALSE)
    } else {
        library(accelerate)
    }
    for (pkg in c("matrixStats", "Matrix")) {
        if (!requireNamespace(pkg, quietly = TRUE)) stop("Install ", pkg, " to run this benchmark")
    }

    # All methods receive the same materialized object. Include compilation
    # for both R and accelerate. Check results and native execution afterwards.
    elapsed <- function(expr) 1000 * system.time(force(expr))[["elapsed"]]
    check <- function(value, reference) {
        stopifnot(identical(dim(value), dim(reference)), length(value) == length(reference),
                  all(is.finite(value)), all(is.finite(reference)))
        error <- max(abs(value - reference))
        if (error > 1e-9) stop("Maximum absolute difference was ", error)
        error
    }
    compiled <- function(f, x, reference, runs = 1L) {
        force(f)
        ms <- elapsed({
            g <- accelerate::accelerate(f)
            result <- g(x)
        })
        plans <- accelerate:::loop_stats(g)
        stopifnot(length(plans) > 0L)
        for (plan in plans) {
            stopifnot(plan["kernels"] == 1, plan["runs"] == runs, plan["retries"] == 0,
                      !"iterations" %in% names(plan))
        }
        list(ms = ms, error = check(result, reference))
    }
    compare <- function(x, loop, package_fun, base_fun = NULL) {
        force(x)
        force(loop)
        force(package_fun)
        force(base_fun)
        package_ms <- elapsed(ref <- package_fun(x))
        r_ms <- elapsed(r <- compiler::cmpfun(loop)(x))
        error <- check(r, ref)
        fast <- compiled(loop, x, ref)
        base_ms <- NA_real_
        if (!is.null(base_fun)) {
            base_ms <- elapsed(b <- base_fun(x))
            error <- max(error, check(b, ref))
        }
        stopifnot(identical(accelerate::accelerate(package_fun), package_fun))
        c(R_loop = r_ms, accelerate = fast$ms, package = package_ms, base_R = base_ms,
          max_abs_error = max(error, fast$error))
    }

    # Use column-major traversal for dense R and accelerated loops.
    row_sums <- function(x) {
        y <- numeric(nrow(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) y[i] <- y[i] + x[i, j]
        }
        y
    }
    col_sums <- function(x) {
        y <- numeric(ncol(x))
        for (j in seq_len(ncol(x))) {
            total <- 0
            for (i in seq_len(nrow(x))) total <- total + x[i, j]
            y[j] <- total
        }
        y
    }
    row_max <- function(x) {
        y <- rep.int(-Inf, nrow(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) {
                if (x[i, j] > y[i]) y[i] <- x[i, j]
            }
        }
        y
    }
    row_var <- function(x) {
        # Two passes, sample variance with denominator ncol(x) - 1.
        means <- numeric(nrow(x))
        y <- numeric(nrow(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) means[i] <- means[i] + x[i, j]
        }
        for (i in seq_len(nrow(x))) means[i] <- means[i] / ncol(x)
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) {
                delta <- x[i, j] - means[i]
                y[i] <- y[i] + delta * delta
            }
        }
        for (i in seq_len(nrow(x))) y[i] <- y[i] / (ncol(x) - 1)
        y
    }
    col_cumsum <- function(x) {
        y <- matrix(0, nrow(x), ncol(x))
        for (j in seq_len(ncol(x))) {
            total <- 0
            for (i in seq_len(nrow(x))) {
                total <- total + x[i, j]
                y[i, j] <- total
            }
        }
        y
    }

    # Both loops read the same compressed columns as Matrix. Extracting
    # numeric slots is timed. No conversion to a dense matrix is needed.
    sparse_rows <- function(x) {
        rows <- x@i
        values <- x@x
        y <- numeric(nrow(x))
        for (k in seq_along(values)) {
            i <- rows[k] + 1L
            y[i] <- y[i] + values[k]
        }
        y
    }
    sparse_cols <- function(x) {
        p <- x@p
        values <- x@x
        y <- numeric(ncol(x))
        for (j in seq_along(y)) {
            total <- 0
            k <- p[j] + 1L
            while (k <= p[j + 1L]) {
                total <- total + values[k]
                k <- k + 1L
            }
            y[j] <- total
        }
        y
    }

    # Each column is a time point. Count readings above the median across
    # sensors, allowing a new event five time points after the last one.
    per_column <- function(x) {
        last <- rep.int(-5L, nrow(x))
        events <- integer(nrow(x))
        for (j in seq_len(ncol(x))) {
            cutoff <- matrixStats::colMedians(x, cols = j)
            for (i in seq_len(nrow(x))) {
                if (x[i, j] > cutoff && j - last[i] >= 5L) {
                    events[i] <- events[i] + 1L
                    last[i] <- j
                }
            }
        }
        events
    }
    batched <- function(x) {
        cutoff <- matrixStats::colMedians(x)
        last <- rep.int(-5L, nrow(x))
        events <- integer(nrow(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) {
                if (x[i, j] > cutoff[j] && j - last[i] >= 5L) {
                    events[i] <- events[i] + 1L
                    last[i] <- j
                }
            }
        }
        events
    }
    vectorised <- function(x) {
        cutoff <- matrixStats::colMedians(x)
        last <- rep.int(-5L, nrow(x))
        events <- integer(nrow(x))
        for (j in seq_len(ncol(x))) {
            hit <- x[, j] > cutoff[j] & j - last >= 5L
            events[hit] <- events[hit] + 1L
            last[hit] <- j
        }
        events
    }

    cat(sprintf("R %s, %s, accelerate %s, matrixStats %s, Matrix %s, JIT %d\n",
                getRversion(), R.version$platform, packageVersion("accelerate"),
                packageVersion("matrixStats"), packageVersion("Matrix"),
                compiler::enableJIT(-1L)))
    cat("First-call elapsed milliseconds, including loop compilation. Input generation excluded.\n")
    set.seed(123L)
    x <- matrix(rnorm(nr * nc), nr, nc)
    cat(sprintf("\nDense double matrix, %d x %d. Package column uses matrixStats.\n", nr, nc))
    dense <- rbind(
        rowSums2 = compare(x, row_sums, matrixStats::rowSums2, base::rowSums),
        colSums2 = compare(x, col_sums, matrixStats::colSums2, base::colSums),
        rowMaxs = compare(x, row_max, matrixStats::rowMaxs, function(x) apply(x, 1L, max)),
        rowVars = compare(x, row_var, matrixStats::rowVars, function(x) apply(x, 1L, stats::var)),
        colCumsums = compare(x, col_cumsum, matrixStats::colCumsums, function(x) apply(x, 2L, cumsum))
    )
    print(dense, digits = 4)
    cat("Base R uses rowSums, colSums, then apply with max, var and cumsum.\n")

    cat("\nCombined workload, including matrixStats::colMedians and event counting.\n")
    by_col_ms <- elapsed(ref <- compiler::cmpfun(per_column)(x))
    batch_ms <- elapsed(b <- compiler::cmpfun(batched)(x))
    vec_ms <- elapsed(v <- compiler::cmpfun(vectorised)(x))
    stopifnot(identical(b, ref), identical(v, ref))
    fast_col <- compiled(per_column, x, ref, runs = nc)
    fast_batch <- compiled(batched, x, ref)
    stopifnot(fast_col$error == 0, fast_batch$error == 0)
    mixed <- rbind(
        median_per_column = c(R_loop = by_col_ms, accelerate = fast_col$ms),
        medians_once = c(R_loop = batch_ms, accelerate = fast_batch$ms)
    )
    print(mixed)
    cat(sprintf("Batched medians plus vectorised R updates across sensors: %.0f ms\n", vec_ms))

    set.seed(456L)
    # Ten times as many rows as the dense input, with five percent stored.
    sparse <- Matrix::rsparsematrix(nr * 10, nc, density = 0.05)
    stopifnot(inherits(sparse, "dgCMatrix"))
    cat(sprintf("\nSparse dgCMatrix, %d x %d, %d entries. Package column uses Matrix.\n",
                nrow(sparse), ncol(sparse), length(sparse@x)))
    sparse_times <- rbind(
        rowSums = compare(sparse, sparse_rows, Matrix::rowSums),
        colSums = compare(sparse, sparse_cols, Matrix::colSums)
    )[, c("R_loop", "accelerate", "package", "max_abs_error")]
    print(sparse_times, digits = 4)
    cat("All outputs checked. Compiled loops ran without retries.\n")
    invisible(list(dense = dense, mixed = mixed, vectorised_ms = vec_ms, sparse = sparse_times))
})
