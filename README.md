# accelerate

**accelerate** is an experimental [R](https://www.r-project.org/) package. It tests whether today's AI coding tools can help us build a just-in-time compiler to speed up element-wise calculations and numerical loops in R.

In R, calling a function separately for each element is often slower than making one vectorised call for the whole vector. Some calculations are hard to vectorise, especially when each step depends on the previous result.

**accelerate** can speed up custom calculations on individual elements of vectors and matrices. You can write them as vectorised R expressions or as explicit loops like those you might write in C++ or [Rust](https://rust-lang.org/). The compiler supports element-wise multiplication (`x * y`).

The package's [Rust](https://rust-lang.org/) compiler uses [Cranelift](https://cranelift.dev/) to turn supported R code into machine code at runtime. The compiler supports `for`, `while` and `repeat` loops and scalar R functions. Later calls can reuse the compiled code. Compiled loops automatically delegate common math and statistics calls to [Rcpp](https://www.rcpp.org/).

R handles operations that **accelerate** does not compile, such as matrix multiplication (`x %*% y`). If a function spends most of its time on these operations, `accelerate()` may provide little or no speedup. Therefore, for standard statistical computing on vectors and matrices, R users are still expected to use R's built-in functions and highly optimised CRAN packages such as [matrixStats](https://cran.r-project.org/package=matrixStats) for row and column summaries and [Matrix](https://cran.r-project.org/package=Matrix) for sparse matrix operations.

## Installation

Installing from GitHub with [devtools](https://devtools.r-lib.org/) requires 64-bit R 4.6.0 or later, [Cargo](https://doc.rust-lang.org/cargo/) and [rustc](https://doc.rust-lang.org/rustc/) 1.97 or later, and R build tools with a C++17 compiler. The package includes the [Rust](https://rust-lang.org/) dependencies.

```r
# install.packages("devtools")  # Run once if needed
devtools::install_github("Fred-Wu/accelerate")
library(accelerate)
```

## Usage and benchmark

Pass a function to `accelerate()`, then call the returned function with the same arguments. You can also pass a `for` loop directly to `accelerate()` at the R console.

This ordinary least squares (OLS) example uses nested R loops and individual matrix elements to form and solve the normal equations. The design matrix has 1,000,000 rows and 50 columns, including the intercept.

In this run, `accelerate()` made the same loops **228.3× faster** and returned identical coefficients. The last three rows show timings for standard R and [Matrix](https://cran.r-project.org/package=Matrix) routines on the same data.

### OLS benchmark — accelerate 0.0.3 (23 December 2026)

| Method                                                                                             | Elapsed time |
| -------------------------------------------------------------------------------------------------- | -----------: |
| Plain R loops                                                                                      |     73.983 s |
| `accelerate(ols)` and first call                                                                   |      0.324 s |
| Base R `crossprod()` and `solve()`                                                                 |      0.087 s |
| [Matrix](https://cran.r-project.org/package=Matrix) `crossprod()` and `solve()`                    |      0.076 s |
| [`stats::lm.fit()`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/lmfit.html) using QR  |      0.909 s |

Each method ran once without warm-up on an Apple M1 Max with macOS, R 4.6.1 and Apple Accelerate BLAS. The benchmark used a release build of **accelerate**. The `accelerate()` timing includes JIT compilation. Timings exclude data generation and conversion to dense [Matrix](https://cran.r-project.org/package=Matrix) objects. The largest absolute difference from the `lm.fit()` coefficients was less than `2e-14`.

The example assumes a well-conditioned, full-rank design because it solves the normal equations without pivoting.

```r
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

set.seed(123)
n <- 1000000L
p <- 50L
x <- cbind(1, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- drop(x %*% (1 / seq_len(p))) + rnorm(n)

ols_fast <- accelerate(ols)
ols_fast(x, y)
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

Each step computes `sqrt(total + value)` using the previous step's result. The same C++ function, `step_cpp()`, can be called in two ways.

- With an **Rcpp export**, the loop calls the R wrapper generated by `Rcpp::export` for each value.
- With a **registered scalar**, `step_provider()` supplies the address of `step_cpp()` through `accelerate::scalar()`. The compiled loop passes two `double` values directly to the C++ function and receives one `double` back.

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

via_export <- accelerate(f)
via_scalar <- accelerate(f, native = list(step_cpp = step_provider))

x <- c(1, 3, 7)
via_export(x)  # 3
via_scalar(x)  # 3
```

The `native` mapping applies only to `via_scalar()`. To reuse the scalar function in subsequent calls to `accelerate()` in the same R session, call `native_register(step_provider)`.

Use `accelerate::scalar()` for deterministic functions that take one or more `double` arguments and return a single `double`. These functions must have no side effects, call no R APIs and never throw exceptions. See `?native_register` for details and the [Rust](https://rust-lang.org/) equivalent.

All three versions returned the same result for 100,000 values. With the ordinary export, `via_export()` still ran the loop in R. The compiled loop in `via_scalar()` called `step_cpp()` directly and was **64.6× faster** than `via_export()` in this run.

#### Rcpp benchmark with `native =` — accelerate 0.0.1 (21 December 2026)

| Method | Median time |
| ------ | ----------: |
| `f(x)` — R loop calling the Rcpp export | 35.686 ms |
| `via_export(x)` — `accelerate()` with the Rcpp export | 35.678 ms |
| `via_scalar(x)` — `accelerate()` with the registered scalar | 0.552 ms |

Each version ran 15 times after one warm-up call on an Apple M1 Max with R 4.6.1 and [Rcpp](https://www.rcpp.org/) 1.1.2. Timings exclude compilation and registration.

See [release notes](https://github.com/Fred-Wu/accelerate/blob/main/NEWS.md) for the version history and [implementation details](https://github.com/Fred-Wu/accelerate/blob/main/IMPLEMENTATION.md) for the compiler design.

## Development Note

This package was developed with assistance from GPT models using OpenAI's Codex. The overall feature design and logic decisions are mine; GPT models were used to generate and iterate on the implementation.
