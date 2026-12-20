# accelerate

**accelerate** brings the performance benefits of native compilation to
numerical computing in [R] while preserving standard R syntax and
programming patterns.

Arithmetic, loops and element-wise operations can be slow when R processes
one value at a time. To speed them up, the package's [Rust] compiler uses
[Cranelift] to turn supported R code into machine code at runtime.

The compiler supports `for`, `while` and `repeat` loops and scalar R
functions. Later calls can reuse the compiled code. Compiled loops
automatically delegate common math and statistics calls to [Rcpp].
R handles unsupported operations.

## Installation

Installing from GitHub with [devtools] requires 64-bit R 4.6.0 or later,
[Cargo] and [rustc] 1.97 or later, and R build tools with a C++17 compiler.
The package includes the [Rust] dependencies.

```r
# install.packages("devtools")  # Run once if needed
devtools::install_github("Fred-Wu/accelerate")
library(accelerate)
```

## Usage and benchmark

This loop adds positive values to a running total and resets it to zero
whenever the input is zero or negative. Both versions process the same
input once. The accelerated timing includes compilation.

```r
positive_run <- function(x) {
    out <- numeric(length(x))
    total <- 0
    for (i in seq_along(x)) {
        if (x[i] > 0) {
            total <- total + x[i]
        } else {
            total <- 0
        }
        out[i] <- total
    }
    out
}

x <- rep(c(2, 3, -1, 4, 5, 0), length.out = 1e7)

system.time(original <- positive_run(x))
system.time({
    positive_run_fast <- accelerate(positive_run)
    accelerated <- positive_run_fast(x)
})

stopifnot(identical(original, accelerated))
head(accelerated)
# [1] 2 5 0 4 9 0
```

One run on an Apple M1 Max with R 4.6.1 on macOS gave identical results
for all 10 million elements. Neither version had a warm-up run.

| Version                              | Elapsed time | Speedup |
| ------------------------------------ | -----------: | ------: |
| Plain R                              |      0.764 s |     1× |
| `accelerate` including compilation |      0.024 s |  31.8× |

You can also pass a `for` loop directly to `accelerate()` at the R console.

Run `Rscript --vanilla tools/benchmark-sequential.R` from the project
directory to compare eight workloads, including separate timings for
ordinary R helpers, compiled R helpers and registered [Rcpp] functions.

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

Use plain logical, integer or double inputs. Preallocate output vectors
and matrices, and select one in-bounds element at a time.

### Functions inside loops

The compiler recognizes `length()`, `nrow()` and `ncol()` for dimensions.

Write calls such as `sqrt(x[i])` and [`stats::pnorm(x[i])`][pnorm] as usual.
For `sqrt()` and `exp()`, the compiled loop calls the scalar routines
behind [Rcpp Sugar]. For `dnorm()` and `pnorm()`, it calls [Rcpp]'s interfaces
to R's math library ([Rmath]). These functions require no registration.
See `?accelerate` for the full list of supported calls.

The original loop can run in R when inputs have classes or names, values
are missing, assignments change storage type, or a sequence requires
R's rounding rules. R also handles direct iteration over a vector that
the loop modifies.

### Use an [Rcpp] function in a loop

On each iteration, `cpp_step()` takes two `double` values and returns one
`double`. It adds positive values to the running total and resets the
total to zero otherwise.

The C++ helper `accelerate::scalar(&cpp_step)` supplies the function
address and argument count so the compiled loop can call `cpp_step()`
directly. `Rcpp::depends(accelerate)` makes the package's `accelerate.h`
header available to [Rcpp].

```r
Rcpp::sourceCpp(code = '
// [[Rcpp::depends(accelerate)]]
#include <accelerate.h>

// [[Rcpp::export]]
double cpp_step(double total, double value) {
    return value > 0 ? total + value : 0;
}

// [[Rcpp::export]]
Rcpp::List cpp_functions() {
    return Rcpp::List::create(
        Rcpp::_["cpp_step"] = accelerate::scalar(&cpp_step)
    );
}
')

final_total <- function(x) {
    total <- 0
    for (value in x) total <- update_total(total, value)
    total
}

fast_total <- accelerate(final_total, native = list(update_total = cpp_functions))
fast_total(c(2, 3, -1, 4, 5))
# [1] 9
```

Here, `native` maps `update_total()` to `cpp_step()` only for `fast_total()`.
To reuse the mapping for subsequent calls to `accelerate()` in the same
R session, register it once with `native_register()`.

```r
native_register(update_total = cpp_functions)
fast_total <- accelerate(final_total)
fast_total(c(2, 3, -1, 4, 5))
# [1] 9
```

Use `accelerate::scalar()` for deterministic functions that take one or
more `double` arguments and return a single `double`. These functions must
have no side effects, call no R APIs and never throw exceptions.
See `?native_register` for details and the [Rust] equivalent.

See [release notes](NEWS.md) for the version history and
[implementation details](IMPLEMENTATION.md) for the compiler design.

[R]: https://www.r-project.org/
[Rust]: https://rust-lang.org/
[Cranelift]: https://cranelift.dev/
[Rcpp]: https://www.rcpp.org/
[devtools]: https://devtools.r-lib.org/
[Cargo]: https://doc.rust-lang.org/cargo/
[rustc]: https://doc.rust-lang.org/rustc/
[pnorm]: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Normal.html
[Rcpp Sugar]: https://cran.r-project.org/web/packages/Rcpp/vignettes/Rcpp-sugar.pdf
[Rmath]: https://cran.r-project.org/doc/manuals/r-release/R-exts.html#Numerical-analysis-subroutines

## Development Note

This package was developed with assistance from GPT models using OpenAI's
Codex. The overall feature design and logic decisions are mine; GPT models
were used to generate and iterate on the implementation.
