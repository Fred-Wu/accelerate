# accelerate

**accelerate** is an experimental [R](https://www.r-project.org/) package. It tests whether today's AI coding tools can help us build a just-in-time compiler to speed up element-wise calculations and numerical loops in R.

In R, calling a function separately for each element is often slower than making one vectorised call for the whole vector. Some calculations are hard to vectorise, especially when each step depends on the previous result.

**accelerate** can speed up custom calculations on individual elements of vectors and matrices. You can write them as vectorised R expressions or as explicit loops like those you might write in C++ or [Rust](https://rust-lang.org/). The compiler supports element-wise multiplication (`x * y`).

The package's [Rust](https://rust-lang.org/) compiler uses [Cranelift](https://cranelift.dev/) to turn supported R code into machine code at runtime. The compiler supports `for`, `while` and `repeat` loops and scalar R functions. Later calls can reuse the compiled code. Compiled loops automatically delegate common math and statistics calls to [Rcpp](https://www.rcpp.org/).

R handles operations that **accelerate** does not compile, such as matrix multiplication (`x %*% y`). If a function spends most of its time on these operations, `accelerate()` may provide little or no speedup. Therefore, for standard statistical computing on vectors and matrices, R users are still expected to use R's built-in functions and highly optimised CRAN packages such as [matrixStats](https://cran.r-project.org/package=matrixStats) for row and column summaries and [Matrix](https://cran.r-project.org/package=Matrix) for sparse matrix operations.

## Installation

### Requirements

| Component                                                                     | Version                | Required for                                                                                                                                                                                                                                                            |
| ----------------------------------------------------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [R](https://cloud.r-project.org/)                                              | $\geq$ 4.6.0, 64-bit | **accelerate** uses the [binding API](https://cran.r-project.org/doc/manuals/r-release/R-exts.html#Working-with-variable-bindings) introduced in R 4.6.0 to inspect function arguments without evaluating them prematurely. The `compiler` package ships with R. |
| R package [`Rcpp`](https://cran.r-project.org/package=Rcpp)                  | $\geq$ 1.1.1-1.1     | Headers for the source build and the Rcpp example below                                                                                                                                                                                                                 |
| [Cargo and rustc](https://www.rust-lang.org/tools/install)                     | Both $\geq$ 1.97     | Building from source                                                                                                                                                                                                                                                    |
| [R build tools](https://cran.r-project.org/doc/manuals/r-release/R-admin.html) | C++17 support          | Compiling and linking the package and the Rcpp example                                                                                                                                                                                                                  |

The package bundles its Rust dependencies.

### Install from GitHub

The following commands use [devtools](https://devtools.r-lib.org/). You can also build a local checkout with `R CMD INSTALL .`.

```r
# install.packages("devtools")  # Run once if needed
devtools::install_github("Fred-Wu/accelerate")
library(accelerate)
```

## Usage and benchmark

Pass a function to `accelerate()`, then call the returned function with the same arguments. You can also pass a `for` loop directly to `accelerate()` at the R console.

### Vector and matrix benchmark — accelerate 0.0.11 (26 December 2026)

We used vectors of 1,000,000 doubles and 1,000 × 1,000 matrices on an Apple M1 Max with R 4.6.1 and Apple’s vecLib BLAS. We accelerated R loops for the dot product, column sums and Cholesky factorisation. The other three operations use the base R expressions shown below.

| Operation                          | Base R expression         |      Base R median | accelerate first call | accelerate cached median |
| ---------------------------------- | ------------------------- | -----------------: | --------------------: | -----------------------: |
| Vector addition                    | `x + y`                 | **0.359 ms** |              3.068 ms |                 0.444 ms |
| Vector multiply-add                | `x * y + 1`             |           0.739 ms |              1.249 ms |       **0.417 ms** |
| Dot product                        | `drop(crossprod(x, y))` |           1.683 ms |              3.062 ms |       **0.327 ms** |
| Element-wise matrix multiplication | `a * b`                 | **0.363 ms** |              1.208 ms |                 0.437 ms |
| Matrix column sums                 | `colSums(a)`            |           0.809 ms |              4.095 ms |       **0.131 ms** |
| Cholesky factorisation             | `chol(spd)`             | **2.765 ms** |             19.814 ms |                 8.652 ms |

The first call includes `accelerate()` and JIT compilation. In the default `"relaxed"` mode, **accelerate** used two threads for Cholesky and one for each other operation. After warm-up, we alternated 31 calls per method and took the median. The table shows the median of five fresh R sessions. All results agreed with base R at a tolerance of `1e-9`.

<details>
<summary>R code for the vector and matrix operations</summary>

```r
library(accelerate)
set.seed(135L)
x <- rnorm(1000000L)
y <- rnorm(1000000L)
a <- matrix(x, 1000L)
b <- matrix(y, 1000L)
spd <- crossprod(a) / nrow(a) + diag(nrow(a))

add <- function(x, y) x + y
multiply_add <- function(x, y) x * y + 1
dot <- function(x, y) {
    s <- 0
    for (i in seq_along(x)) s <- s + x[i] * y[i]
    s
}
multiply <- function(a, b) a * b
columns <- function(a) {
    out <- numeric(ncol(a))
    for (j in seq_len(ncol(a))) {
        s <- 0
        for (i in seq_len(nrow(a))) s <- s + a[i, j]
        out[j] <- s
    }
    out
}
cholesky <- function(a) {
    n <- nrow(a)
    for (j in seq_len(n)) {
        for (k in seq_len(j)) {
            s <- a[k, j]
            for (i in seq_len(k - 1L)) s <- s - a[i, k] * a[i, j]
            if (k < j) a[k, j] <- s / a[k, k]
            else a[j, j] <- sqrt(s)
        }
        if (j < n) for (i in (j + 1L):n) a[i, j] <- 0
    }
    a
}

add_fast <- accelerate(add)
multiply_add_fast <- accelerate(multiply_add)
dot_fast <- accelerate(dot)
multiply_fast <- accelerate(multiply)
columns_fast <- accelerate(columns)
cholesky_fast <- accelerate(cholesky)

v1 <- add_fast(x, y)
v2 <- multiply_add_fast(x, y)
s <- dot_fast(x, y)
m <- multiply_fast(a, b)
totals <- columns_fast(a)
upper <- cholesky_fast(spd)
```

</details>

### OLS benchmark — accelerate 0.0.11 (26 December 2026)

We ran the benchmark on an Apple M1 Max running macOS with R 4.6.1 and RcppArmadillo 15.6.2.1. R used the vecLib BLAS implementation in Apple’s Accelerate framework.

Each ordinary least squares (OLS) fit uses the same 1,000,000 rows and 50 columns, including the intercept. `ols()` calls a separate QR function, computes Qᵀy and solves the triangular system by back substitution. We compare QR written in R with [RcppArmadillo](https://cran.r-project.org/package=RcppArmadillo)'s `arma::qr_econ()`, supplied through `native=`.

| Method                                                      | Numeric mode      | First fit | Cached median |
| ----------------------------------------------------------- | ----------------- | --------: | ------------: |
| `ols()` with `qr_factor()`                              | —                | 159.089 s |            — |
| Accelerated `ols()` with `qr_factor()`                  | Relaxed (default) |   0.742 s |       0.693 s |
| Accelerated `ols()` with `qr_factor()`                  | Strict            |   0.965 s |       0.910 s |
| `ols()` with RcppArmadillo QR                             | —                |   3.070 s |            — |
| Accelerated `ols()` with RcppArmadillo QR via `native=` | Relaxed (default) |   0.655 s |       0.629 s |
| Accelerated `ols()` with RcppArmadillo QR via `native=` | Strict            |   0.690 s |       0.639 s |
| Base R `qr.solve()`                                       | —                |   0.857 s |            — |
| `stats::lm.fit()`                                         | —                |   0.908 s |            — |

Each fit recomputes QR. First fits include `accelerate()` and JIT compilation where applicable. Cached times are medians of five more fits. Timings exclude data generation and compilation of the Rcpp export.

The default `"relaxed"` mode can change rounding and summation order for speed. Use `options(accelerate.numeric.mode = "strict")` to preserve R’s rounding and order. In this benchmark, strict coefficients matched the corresponding R loops bit for bit. Across all methods, the largest absolute coefficient difference from `lm.fit()` was `4.42e-14`.

<details open>
<summary>R code for both QR implementations and the OLS fits</summary>

```r
# install.packages("RcppArmadillo")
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
Rcpp::sourceCpp(code = '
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

set.seed(123L)
n <- 1000000L
p <- 50L
x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

# QR written in R
qr_fast <- accelerate(qr_factor)
ols_fast <- accelerate(ols)
ols_fast(x, y, qr_fast)

# RcppArmadillo QR
ols_arma <- accelerate(ols, native = list(factorise = qr_arma))
ols_arma(x, y)
```

</details>

With **accelerate** and **RcppArmadillo** installed, run `Rscript --vanilla tools/benchmark-least-squares.R 1000000 50` from the repository root to reproduce the [benchmark](https://github.com/Fred-Wu/accelerate/blob/main/tools/benchmark-least-squares.R).

## Supported loops and operations

| Operation                               | Supported R syntax                                                              |
| --------------------------------------- | ------------------------------------------------------------------------------- |
| Iterate over values                     | `for (v in x)`                                                                |
| Iterate over positions                  | `for (i in seq_along(x))`, `for (i in seq_len(n))`                          |
| Ascending and descending integer ranges | `for (i in a:b)`, including `2:n` and `n:1`                               |
| Stepped ranges                          | `seq(from, to, by)` and `seq.int(from, to, by)`, including negative steps   |
| Conditional and nested loops            | `while`, `repeat`, nested combinations of `for`, `while` and `repeat` |
| Branches and loop control               | `if`, `else`, `break`, `next`                                           |
| Local assignment                        | `<-`, `=`                                                                   |
| Element reads and writes                | `x[i]`, `x[i, j]`, `x[i] <- value`, `x[i, j] <- value`                  |
| Arithmetic                              | `+`, `-`, `*`, `/`, `^`, `%%`, `%/%`                              |
| Comparisons                             | `==`, `!=`, `<`, `<=`, `>`, `>=`                                    |
| Logic                                   | `!`, `&`, `\|`, `&&`, `\|\|`                                             |

Use plain logical, integer or double inputs. Preallocate output vectors and matrices, and select one in-bounds element at a time.

### Functions inside loops

The compiler recognizes `length()`, `nrow()` and `ncol()` for dimensions.

Write calls such as `sqrt(x[i])` and [`stats::pnorm(x[i])`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Normal.html) as usual. For `sqrt()` and `exp()`, the compiled loop calls the scalar routines behind [Rcpp Sugar](https://www.rcpp.org/pdf/Rcpp-sugar.pdf). For `dnorm()` and `pnorm()`, it calls [Rcpp](https://www.rcpp.org/)'s interfaces to R's math library ([Rmath](https://cran.r-project.org/doc/manuals/r-release/R-exts.html#Numerical-analysis-subroutines)). These functions require no registration. See `?accelerate` for the full list of supported calls.

The original loop can run in R when inputs have classes or names, values are missing, assignments change storage type, or a sequence requires R's rounding rules. R also handles direct iteration over a vector that the loop modifies.

Use `accelerate::scalar()` for deterministic functions that take one or more `double` arguments and return a single `double`. These functions must have no side effects, call no R APIs and never throw exceptions. See `?native_register` for details and the [Rust](https://rust-lang.org/) equivalent.

See [release notes](https://github.com/Fred-Wu/accelerate/blob/main/NEWS.md) for the version history and [implementation details](https://github.com/Fred-Wu/accelerate/blob/main/IMPLEMENTATION.md) for the compiler design.

## Development Note

This package was developed with assistance from GPT models using OpenAI's Codex. The overall feature design and logic decisions are mine; GPT models were used to generate and iterate on the implementation.
