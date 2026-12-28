# Rscript --vanilla tools/benchmark-least-squares.R [rows columns]
# Add --jit to time only accelerated R loops with no external QR provider.
# Use an installed release build and RcppArmadillo. The README uses 1000000 50.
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

# Return the thin Q and triangular R. Write Q into its R result buffer
# to avoid a second copy of the largest matrix.
jit_only <- "--jit" %in% commandArgs(trailingOnly = TRUE)
if (!jit_only) Rcpp::sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

// [[Rcpp::export(rng = false)]]
Rcpp::List qr_arma(const arma::mat& x) {
    if (x.n_cols == 0 || x.n_rows < x.n_cols)
        Rcpp::stop("Expected at least as many rows as columns");
    Rcpp::NumericMatrix Q(Rcpp::no_init(x.n_rows, x.n_cols));
    arma::mat q(Q.begin(), x.n_rows, x.n_cols, false, true);
    arma::mat r;
    if (!arma::qr_econ(q, r, x)) Rcpp::stop("QR factorisation failed");
    return Rcpp::List::create(Rcpp::_["Q"] = Q, Rcpp::_["R"] = r);
}
')

ols <- function(x, y, factorise = qr_factor) {
    n <- nrow(x)
    p <- ncol(x)
    if (length(y) != n) stop("Incompatible dimensions")
    factors <- factorise(x)
    if (is.null(factors$Q)) {
        # qr_factor() stores Q as a sequence of reflectors.
        a <- factors$qr
        tau <- factors$tau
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
        beta <- y[seq_len(p)]
    } else {
        # RcppArmadillo returns Q explicitly. Compute Q' y in R loops.
        q <- factors$Q
        a <- factors$R
        beta <- numeric(p)
        for (k in seq_len(p)) {
            dot <- 0
            for (i in seq_len(n)) dot <- dot + q[i, k] * y[i]
            beta[k] <- dot
        }
    }

    # Solve R beta = (Q' y)[1:p] by back substitution.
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
    args <- args[args != "--jit"]
    dims <- if (length(args)) as.integer(args) else c(100000L, 10L)
    n <- dims[1L]
    p <- dims[2L]
    set.seed(123L)
    x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
    y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

    if (!jit_only) cat(sprintf("accelerate %s, RcppArmadillo %s, %s, %d rows, %d columns\n",
                packageVersion("accelerate"), packageVersion("RcppArmadillo"),
                R.version.string, n, p))
    elapsed <- function(expr) system.time(expr)[["elapsed"]]
    cached <- function(fit, expected) {
        median(replicate(5L, {
            seconds <- elapsed(beta <- fit())
            stopifnot(identical(beta, expected, num.eq = FALSE))
            seconds
        }))
    }

    if (!jit_only) {
        saved <- options(accelerate.numeric.mode = "strict")
        on.exit(options(saved))
        plain <- elapsed(beta_r <- ols(x, y))
    }
    first <- elapsed({
        qr_fast <- accelerate(qr_factor)
        ols_fast <- accelerate(ols)
        beta_fast <- ols_fast(x, y, qr_fast)
    })
    reuse <- cached(function() ols_fast(x, y, qr_fast), beta_fast)

    jit <- function(f) sum(vapply(accelerate:::loop_stats(f), `[[`, numeric(1L), "compile_seconds"))
    qr_jit <- jit(qr_fast) + jit(ols_fast)
    tolerance <- 1e-9
    if (jit_only) {
        beta_lm <- stats::lm.fit(x, y)$coefficients
        stopifnot(length(beta_fast) == p, max(abs(beta_fast - beta_lm)) < tolerance)

        qr <- accelerate:::loop_stats(qr_fast)[[1L]]
        fits <- accelerate:::loop_stats(ols_fast)
        retries <- qr[["retries"]] + sum(vapply(fits, `[[`, numeric(1L), "retries"))
        # R checks the length. Each fit applies the reflectors and solves
        # the triangular system, skipping the explicit Q loop in between.
        runs <- vapply(fits, `[[`, numeric(1L), "runs", USE.NAMES = FALSE)
        stopifnot(qr["runs"] == 6, retries == 0, identical(runs, c(6, 0, 6)))
        print(data.frame(arch = R.version$arch, rows = n, columns = p, first_s = first,
                         jit_s = qr_jit, cached_median_s = reuse, qr_runs = qr[["runs"]],
                         ols_plans = sum(runs > 0), retries, qr_simd = qr[["simd_elements"]] / 6,
                         qr_panels = qr[["update_panels"]] / 6), row.names = FALSE)
        return(invisible(NULL))
    }

    plain_arma <- elapsed(beta_r_arma <- ols(x, y, qr_arma))
    first_arma <- elapsed({
        ols_arma <- accelerate(ols, native = list(factorise = qr_arma))
        beta_arma <- ols_arma(x, y)
    })
    reuse_arma <- cached(function() ols_arma(x, y), beta_arma)

    options(accelerate.numeric.mode = "relaxed")
    relaxed <- elapsed({
        qr_relaxed <- accelerate(qr_factor)
        ols_relaxed <- accelerate(ols)
        beta_relaxed <- ols_relaxed(x, y, qr_relaxed)
    })
    reuse_relaxed <- cached(function() ols_relaxed(x, y, qr_relaxed), beta_relaxed)
    relaxed_arma <- elapsed({
        ols_relaxed_arma <- accelerate(ols, native = list(factorise = qr_arma))
        beta_relaxed_arma <- ols_relaxed_arma(x, y)
    })
    reuse_relaxed_arma <- cached(function() ols_relaxed_arma(x, y), beta_relaxed_arma)

    base <- elapsed(beta_base <- qr.solve(x, y))
    lm <- elapsed(beta_lm <- stats::lm.fit(x, y)$coefficients)

    estimates <- list(beta_r, beta_fast, beta_relaxed, beta_r_arma, beta_arma,
                      beta_relaxed_arma, beta_base, beta_lm)
    errors <- vapply(estimates, function(b) max(abs(b - beta_lm)), numeric(1L))
    stopifnot(identical(beta_r, beta_fast, num.eq = FALSE),
              identical(beta_r_arma, beta_arma, num.eq = FALSE),
              all(lengths(estimates) == p), all(errors < tolerance))

    print(data.frame(
        method = c("R + QR written in R", "Accelerated R + QR written in R (strict)",
                   "Accelerated R + QR written in R (relaxed)",
                   "R + RcppArmadillo QR", "Accelerated R + RcppArmadillo QR (strict)",
                   "Accelerated R + RcppArmadillo QR (relaxed)", "qr.solve", "lm.fit"),
        first_s = c(plain, first, relaxed, plain_arma, first_arma, relaxed_arma, base, lm),
        jit_s = c(NA, qr_jit, jit(qr_relaxed) + jit(ols_relaxed), NA, jit(ols_arma),
                  jit(ols_relaxed_arma), NA, NA),
        cached_median_s = c(NA, reuse, reuse_relaxed, NA, reuse_arma, reuse_relaxed_arma, NA, NA),
        max_abs_diff_vs_lm = errors
    ), row.names = FALSE)
})
