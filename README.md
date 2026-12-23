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

This ordinary least squares (OLS) example uses nested R loops to compute `X'X` and `X'y` and solve the normal equations by LU decomposition with partial pivoting. The design matrix has 1,000,000 rows and 50 columns, including the intercept.

`lu_factor()` uses explicit loops to swap rows, scale each pivot column and apply a BLAS-style rank-one update to the remaining submatrix. It stores both triangular factors in one matrix and returns the row permutation. We accelerate `lu_factor()` and `ols()` separately and pass the accelerated LU function to `ols_fast()`.

In this run, `accelerate()` made the same loops **227.3× faster** and returned identical coefficients. The last three rows show timings for standard R and [Matrix](https://cran.r-project.org/package=Matrix) routines on the same data.

### OLS benchmark — accelerate 0.0.4 (23 December 2026)

| Method                                                                                             | Elapsed time |
| -------------------------------------------------------------------------------------------------- | -----------: |
| Plain R loops                                                                                      |     73.652 s |
| Accelerated OLS and LU, first call                                                                 |      0.324 s |
| Base R `crossprod()` and `solve()`                                                                 |      0.087 s |
| [Matrix](https://cran.r-project.org/package=Matrix) `crossprod()` and `solve()`                    |      0.072 s |
| [`stats::lm.fit()`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/lmfit.html) using QR  |      0.891 s |

Each method ran once without warm-up on an Apple M1 Max with macOS, R 4.6.1 and Apple Accelerate BLAS. The benchmark used a release build of **accelerate**. The accelerated timing includes both calls to `accelerate()` and JIT compilation of both functions. Timings exclude data generation and conversion to dense [Matrix](https://cran.r-project.org/package=Matrix) objects. The largest absolute difference from the `lm.fit()` coefficients was less than `2e-14`.

The example assumes a well-conditioned design with full column rank. For ill-conditioned data, prefer a QR solver such as `lm.fit()`.

```r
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

set.seed(123)
n <- 1000000L
p <- 50L
x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

lu_fast <- accelerate(lu_factor)
ols_fast <- accelerate(ols)
ols_fast(x, y, lu_fast)
```

To repeat the [least-squares benchmark](https://github.com/Fred-Wu/accelerate/blob/main/tools/benchmark-least-squares.R) with the installed package, run `Rscript --vanilla accelerate/tools/benchmark-least-squares.R 1000000 50` from the parent directory of the `accelerate` checkout.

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

Both loops returned the same result for 100,000 values. In this run, the median time for the C++ loop was 0.088 ms shorter.

#### Rcpp benchmark with `native =` — accelerate 0.0.4 (23 December 2026)

| Method | Median time |
| ------ | ----------: |
| `via_scalar(x)` — accelerated R loop with the registered scalar | 0.726 ms |
| `f_cpp(x)` — entire loop in C++ with one Rcpp call | 0.638 ms |

Each version ran 15 times after one warm-up call on an Apple M1 Max with R 4.6.1 and [Rcpp](https://www.rcpp.org/) 1.1.2. Timings exclude compilation and registration.

See [release notes](https://github.com/Fred-Wu/accelerate/blob/main/NEWS.md) for the version history and [implementation details](https://github.com/Fred-Wu/accelerate/blob/main/IMPLEMENTATION.md) for the compiler design.

## Development Note

This package was developed with assistance from GPT models using OpenAI's Codex. The overall feature design and logic decisions are mine; GPT models were used to generate and iterate on the implementation.
