# accelerate

**accelerate** is an experimental [R](https://www.r-project.org/) package that compiles numerical loops and element-wise calculations at runtime. It is useful for custom calculations that are hard to vectorise, especially when each step depends on the previous result.

You can use `for`, `while` and `repeat` loops, scalar functions and expressions on vectors and matrices. For example, **accelerate** can compile element-wise multiplication (`x * y`). R handles matrix multiplication (`x %*% y`).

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

## Usage and benchmarks

Pass a function to `accelerate()` and call the returned function with the same arguments. Later calls can reuse the compiled code. You can also pass a `for` loop directly to `accelerate()` at the R console.

### Ordinary least squares with Householder QR

This example fits an ordinary least squares (OLS) model using two R functions. It assumes a design matrix with well-scaled columns and full column rank.

- `qr_factor(x)` computes the QR factorisation of the design matrix.
- `ols(x, y, factorise)` calls `factorise(x)` and uses the result to solve for the coefficients.

<details>
<summary>R definitions of <code>qr_factor()</code> and <code>ols()</code></summary>

```r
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
```

</details>

Run the definitions above, then accelerate each function separately and pass `qr_fast` to `ols_fast()`.

```r
library(accelerate)

set.seed(123L)
n <- 1000000L
p <- 50L
x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

qr_fast <- accelerate(qr_factor)
ols_fast <- accelerate(ols)
beta <- ols_fast(x, y, qr_fast)
```

#### OLS benchmark — accelerate 0.0.5

The design matrix had 1,000,000 rows and 50 columns, including the intercept. The accelerated loops returned the same coefficients as the plain R loops.

| Method | Elapsed time |
| --- | ---: |
| Plain R loops for OLS and QR | 108.826 s |
| Accelerated OLS and QR, first fit | 5.143 s |
| Accelerated OLS and QR, cached median | 5.258 s |
| Base R `qr.solve()` | 3.530 s |
| `stats::lm.fit()` | 1.528 s |

The first accelerated fit was **21.2× faster than the same loops in R**. It includes both calls to `accelerate()` and compilation of both functions. The cached time is the median of five further fits. Each fit computes a fresh QR factorisation. Timings exclude data generation and verification.

Run the [OLS benchmark](tools/benchmark-least-squares.R) from the repository root with the package installed.

```sh
Rscript --vanilla tools/benchmark-least-squares.R 1000000 50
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

Use `length()`, `nrow()` and `ncol()` for dimensions. You can call `sqrt()`, `exp()`, `dnorm()` and [`stats::pnorm()`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Normal.html) directly. See `?accelerate` for the full list of supported calls.

R may run the original loop when inputs have classes, names or missing values, or when assignments change storage type. R also handles sequences that require its rounding rules and direct iteration over a vector the loop modifies.

### Use an [Rcpp](https://www.rcpp.org/) function in a loop

Each step computes `sqrt(total + value)` using the previous result. Both versions call the same C++ function, `step_cpp()`.

- `via_scalar()` runs the R loop with `step_cpp()` registered through the `native` argument.
- `f_cpp()` passes the whole vector to C++ in one Rcpp call.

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

Use `accelerate::scalar()` for deterministic functions that take one or more `double` arguments and return a single `double`. These functions must have no side effects, call no R APIs and never throw exceptions. See `?native_register` for details and a Rust example.

#### Rcpp benchmark with `native =` — accelerate 0.0.5

| Method | Median time per call |
| --- | ---: |
| `via_scalar(x)` — accelerated R loop with the registered scalar | 0.606 ms |
| `f_cpp(x)` — entire loop in one Rcpp call | 0.554 ms |

Run this code after the example above. It checks that both functions return the same result for 100,000 values and reports the median of 15 samples of 10 calls each. Timings exclude compilation, registration and warm-up.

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

Both benchmarks used **accelerate** 0.0.5, R 4.6.1 and Rcpp 1.1.2 on an AMD EPYC 9V45 running Debian 13 with reference BLAS 3.12.1.

See the [release notes](NEWS.md) and [implementation details](IMPLEMENTATION.md).

## Development Note

This package was developed with assistance from GPT models using OpenAI's Codex. The overall feature design and logic decisions are mine; GPT models were used to generate and iterate on the implementation.
