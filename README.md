# accelerate

**accelerate** is an experimental [R](https://www.r-project.org/) package. It tests whether today's AI coding tools can help us build a just-in-time compiler to speed up element-wise calculations and numerical loops in R.

In R, calling a function separately for each element is often slower than making one vectorised call for the whole vector. Some calculations are hard to vectorise, especially when each step depends on the previous result.

**accelerate** can speed up custom calculations on individual elements of vectors and matrices. You can write them as vectorised R expressions or as explicit loops like those you might write in C++ or [Rust](https://rust-lang.org/). The compiler supports element-wise multiplication (`x * y`).

The package's [Rust](https://rust-lang.org/) compiler uses [Cranelift](https://cranelift.dev/) to turn supported R code into machine code at runtime. The compiler supports `for`, `while` and `repeat` loops and scalar R functions. Later calls can reuse the compiled code. Compiled loops automatically delegate common math and statistics calls to [Rcpp](https://www.rcpp.org/).

R handles operations that **accelerate** does not compile, such as matrix multiplication (`x %*% y`). If a function spends most of its time on these operations, `accelerate()` may provide little or no speedup. Therefore, for standard statistical computing on vectors and matrices, R users are still expected to use R's built-in functions and highly optimised CRAN packages such as [matrixStats](https://cran.r-project.org/package=matrixStats) for row and column summaries and [Matrix](https://cran.r-project.org/package=Matrix) for sparse matrix operations.

## Installation

### Requirements

| Component | Version | Required for |
| --- | --- | --- |
| [R](https://cloud.r-project.org/) | $\geq$ 4.6.0, 64-bit | Running **accelerate**. The `compiler` package ships with R. |
| R package [`Rcpp`](https://cran.r-project.org/package=Rcpp) | $\geq$ 1.1.1-1.1 | Headers for the source build and the Rcpp example below |
| [Cargo and rustc](https://www.rust-lang.org/tools/install) | Both $\geq$ 1.97 | Building from source |
| [R build tools](https://cran.r-project.org/doc/manuals/r-release/R-admin.html) | C++17 support | Compiling and linking the package and the Rcpp example |

The package bundles its Rust dependencies. The JIT uses Cranelift and needs no LLVM installation.

### Install from GitHub

The following commands use [devtools](https://devtools.r-lib.org/). You can also build a local checkout with `R CMD INSTALL .`.

```r
# install.packages("devtools")  # Run once if needed
devtools::install_github("Fred-Wu/accelerate")
library(accelerate)
```

## Usage and benchmarks

Pass a function to `accelerate()`, then call the returned function with the same arguments. You can also pass a `for` loop directly to `accelerate()` at the R console.

### Ordinary least squares with Householder QR

The following R loops fit an ordinary least squares (OLS) model. Each Householder reflection acts on the remaining columns of the design matrix and the response. This gives the triangular factor `R` and the transformed response `Qᵀy` without forming `XᵀX` or storing `Q`. Back substitution gives the coefficients.

This example assumes well-scaled columns and full column rank. Use [`stats::lm.fit()`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/lmfit.html) for a solver with pivoting.

```r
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

set.seed(123L)
n <- 1000000L
p <- 50L
x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

system.time({
    ols_fast <- accelerate(ols)
    beta <- ols_fast(x, y)
})
stopifnot(max(abs(beta - stats::lm.fit(x, y)$coefficients)) < 1e-9)
```

#### OLS benchmark — accelerate 0.0.5

| Method | Elapsed time |
| --- | ---: |
| Plain R Householder QR loops | 137.180 s |
| Accelerated loops, first call | 4.886 s |
| Accelerated loops, cached median | 4.208 s |
| Base R `qr.solve()` | 2.249 s |
| `stats::lm.fit()` | 1.855 s |

The first accelerated call was **28.1× faster than the same R loops**. The two loop implementations produced bitwise identical coefficients. The largest absolute difference from `lm.fit()` was below `2.65e-14`. Both built-in QR solvers were faster than the accelerated loops.

All benchmarks on this page used release builds on an AMD EPYC 9V45 running Debian 13, R 4.6.1 and reference BLAS 3.12.1. The design has 1,000,000 rows and 50 columns including the intercept. The first call includes `accelerate()` and JIT compilation. The cached result is the median of five further calls. Each other method ran once. Timings exclude data generation and verification.

Run the [QR benchmark script](tools/benchmark-least-squares.R) from the checkout root with the release build installed.

```sh
Rscript --vanilla tools/benchmark-least-squares.R 1000000 50
```

### Loop unrolling — 0.0.4 to 0.0.5

The compiler now estimates the work and register use of an eligible loop before emitting one, two or four copies of its body. A 128-bit SIMD instruction still handles two doubles. Four copies can update eight independent elements before the next loop test.

The [indexed-loop benchmark](tools/benchmark-unrolling.R) runs `y[i] <- y[i] - x[i] * scale` in both directions, with 1,048,576 updates per call. The baseline is [0.0.4 after PR #12](https://github.com/Fred-Wu/accelerate/commit/87f1f69858d98571ca28a34ecf59788e39804b5d). The median speedup across the six cases was **1.34×**.

| Elements × passes | Direction | 0.0.4 cached | 0.0.5 cached | Speedup |
| --- | --- | ---: | ---: | ---: |
| 1,024 × 1,024 | Forward | 0.796 ms | 0.426 ms | 1.87× |
| 1,024 × 1,024 | Backward | 0.637 ms | 0.459 ms | 1.39× |
| 32,768 × 32 | Forward | 0.571 ms | 0.461 ms | 1.24× |
| 32,768 × 32 | Backward | 0.762 ms | 0.459 ms | 1.66× |
| 262,144 × 4 | Forward | 0.744 ms | 0.853 ms | 0.87× |
| 262,144 × 4 | Backward | 1.392 ms | 1.073 ms | 1.30× |

The [matrix benchmark](tools/benchmark-update-width.R) tested 1–4 rows, 1–16 columns and both input layouts over 100,000 passes. The median speedup across the 128 direct comparisons was **1.02×**. For a 1 × 4 output, it was 1.32× with `y[j, k]` and 0.94× with `y[k, j]`.

These are medians of three runs per version on one pinned CPU, alternating which version ran first. Each run used 15 samples of 10 calls for indexed loops or two calls for matrices. Speedups use unrounded times. Median JIT compilation time for the matrix cases rose from 4.73 ms to 4.86 ms. Timings vary with hardware and system load.

Run both scripts from the 0.0.5 checkout with each release installed in turn. Save the CSV files under different names for each version. Compare the `direct` rows for matrices.

```sh
Rscript --vanilla tools/benchmark-unrolling.R indexed.csv
Rscript --vanilla tools/benchmark-update-width.R matrices.csv
```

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

### Use an [Rcpp](https://www.rcpp.org/) function in a loop

Each step computes `sqrt(total + value)` using the previous step's result. Both versions use the same C++ function, `step_cpp()`.

- In `via_scalar()`, the compiled R loop calls `step_cpp()` directly. The provider `step_provider()` supplies its address through `accelerate::scalar()`.
- `f_cpp()` implements the entire loop in C++. R passes the whole vector to it in one Rcpp call.

```r
library(accelerate)

Rcpp::sourceCpp(code = '
// [[Rcpp::depends(accelerate)]]
#include <accelerate.h>
#include <cmath>

// [[Rcpp::export(rng = false)]]
double step_cpp(double total, double value) {
    return std::sqrt(total + value);
}

// [[Rcpp::export(rng = false)]]
double f_cpp(const Rcpp::NumericVector& x) {
    double total = 0.0;
    for (double value : x) total = step_cpp(total, value);
    return total;
}

// [[Rcpp::export]]
Rcpp::List step_provider() {
    return Rcpp::List::create(
        Rcpp::_["step_cpp"] = accelerate::scalar(&step_cpp)
    );
}
')

f <- function(x) {
    total <- 0
    for (value in x) total <- step_cpp(total, value)
    total
}

via_scalar <- accelerate(f, native = list(step_cpp = step_provider))

x <- c(1, 3, 7)
via_scalar(x)  # 3
f_cpp(x)       # 3
```

The `native` mapping applies only to `via_scalar()`. To reuse the scalar function in subsequent calls to `accelerate()` in the same R session, call `native_register(step_provider)`.

Use `accelerate::scalar()` for deterministic functions that take one or more `double` arguments and return a single `double`. These functions must have no side effects, call no R APIs and never throw exceptions. See `?native_register` for details and the [Rust](https://rust-lang.org/) equivalent.

#### Rcpp benchmark with `native =` — accelerate 0.0.5

| Method | Median time per call |
| --- | ---: |
| `via_scalar(x)` — accelerated R loop with the registered scalar | 0.606 ms |
| `f_cpp(x)` — entire loop in one Rcpp call | 0.554 ms |

With Rcpp 1.1.2 and 100,000 values, the C++ loop took 0.052 ms less per call. The recurrence depends on the previous result, so it stays scalar.

Run the following code after the example above. It checks that the two results are identical, alternates the timing order and reports the median of 15 samples of 10 calls each. Timings exclude compilation, registration and warm-up.

```r
set.seed(123L)
x <- runif(100000L)
expected <- f_cpp(x)
stopifnot(identical(via_scalar(x), expected, num.eq = FALSE))

methods <- list(via_scalar = via_scalar, f_cpp = f_cpp)
ms <- matrix(NA_real_, 15L, 2L, dimnames = list(NULL, names(methods)))
for (trial in seq_len(nrow(ms))) {
    for (j in if (trial %% 2L) 1:2 else 2:1) {
        run <- methods[[j]]
        start <- Sys.time()
        for (i in seq_len(10L)) result <- run(x)
        seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))
        ms[trial, j] <- seconds * 1000 / 10
        stopifnot(identical(result, expected, num.eq = FALSE))
    }
}
apply(ms, 2L, median)
```

See [release notes](https://github.com/Fred-Wu/accelerate/blob/main/NEWS.md) for the version history and [implementation details](https://github.com/Fred-Wu/accelerate/blob/main/IMPLEMENTATION.md) for the compiler design.

## Development Note

This package was developed with assistance from GPT models using OpenAI's Codex. The overall feature design and logic decisions are mine; GPT models were used to generate and iterate on the implementation.
