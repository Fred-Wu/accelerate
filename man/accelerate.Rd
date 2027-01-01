\name{accelerate}
\alias{accelerate}
\alias{accelerate-class}
\alias{show,accelerate-method}
\alias{print.accelerate}
\title{Compile numerical loops and element-wise R functions}
\usage{
accelerate(f, native = NULL)
\method{print}{accelerate}(x, ...)
}
\arguments{
  \item{f}{An R function, a literal \code{for} loop, or a braced block
  containing a \code{for} loop.}
  \item{native}{An optional named list of Rcpp or extendr exports or
  scalar providers. For example, \code{list(test_fun = cpp_fun)} binds
  \code{test_fun} to \code{cpp_fun} for this loop or returned function.
  A provider's exports can reside in the calling environment or the
  provider's defining environment.}
  \item{x}{An accelerated function.}
  \item{...}{Additional arguments to \code{print()}, ignored.}
}
\value{
A standalone \code{for} loop runs immediately and returns invisible
\code{NULL}. A block returns the value and visibility of its last expression.
Assignments and the loop index remain in the calling environment.
A \code{return()} inside a standalone loop exits the enclosing function.

For a function input, the result is a function with the same argument
names. Mapped function arguments get
new defaults. Other mappings are held in a private environment with the
original enclosing environment as its parent. The input function is unchanged.
An ordinary R closure becomes an \code{accelerate} object, a subclass of
\code{function}, even when the entire body stays in R. Use
\code{\link[=summary.accelerate]{summary}()} on the result to inspect
planned coverage before making a call.
By default it displays its signature and a compact
\code{.accelerate} call with the function's address in the current R
process and its argument names. The address identifies the R function,
which can use several compiled kernels. The call is for display only.
Primitives and functions with existing application classes retain their
own dispatch.
The print method returns the function invisibly.
}
\description{
Compiles supported loops and scalar, vector and matrix expressions using
Rust and Cranelift.
Pass a \code{for} loop directly at the R console to execute it in the
calling environment. A standalone call builds its own loop plan.
For repeated execution, pass a function and call the returned function
as usual. The first eligible invocation compiles code for the observed
storage types and input access patterns. Later calls can reuse that
machine code with different values, lengths and matrix dimensions.
}
\details{
Type the name of a returned function to display it. With
\code{options(accelerate.showPlan = TRUE)}, the same function displays
its rewritten R body, including dispatchers, plan pointers and fallback
expressions. Set \code{options(accelerate.showPlan = FALSE)} to restore
the compact display. The option takes effect immediately for existing
functions and leaves execution unchanged. An explicit \code{print()}
uses the same class display as the console.

The compiler recognizes statement-level \code{for}, \code{while} and
\code{repeat} loops, including nested loops, branches, \code{break} and
\code{next}. The compiler supports \code{for (v in x)} over plain numeric
or logical vectors, \code{seq_along(x)}, \code{seq_len(n)}, ascending and
descending integer ranges such as \code{2:n} and \code{n:1}, and
\code{seq(from, to, by)} or \code{seq.int(from, to, by)} with an optional
step. For example, \code{seq(1, n, by = 2)} visits alternate positions.
Empty count and element sequences skip the body and set the loop variable
to \code{NULL}. R handles direct iteration over a vector the loop modifies
and cases where the compiler cannot reproduce the sequence type or rounding.
Numerical expressions and loops accept plain integer, double and logical
scalars, vectors and matrices. You can mix these storage types in a
calculation. Using data frames, data tables, factors or
higher-dimensional arrays directly in arithmetic raises an error. Extract a numeric
column or convert the data to a numeric matrix before arithmetic. This
rule also applies to results from native functions used in arithmetic.
Preallocate output vectors and matrices for loops.
Subscripts must select one in-bounds element.
Supported expressions include arithmetic, powers (\code{^}), modulo
(\code{\%\%}), integer division (\code{\%/\%}), comparisons and
logical operators including \code{xor}. The compiler supports two-scalar
\code{min} and \code{max} calls and the predicates \code{is.na},
\code{is.nan}, \code{is.finite} and \code{is.infinite}.
Scalar math calls include \code{abs}, \code{sqrt},
\code{floor}, \code{ceiling}, \code{sign}, \code{trunc}, \code{round},
\code{signif}, exponentials, logarithms with an optional base, trigonometric
and hyperbolic functions, \code{sinpi}, \code{cospi} and \code{tanpi}.
Special functions include \code{gamma}, \code{lgamma}, \code{digamma},
\code{trigamma}, \code{psigamma}, \code{factorial}, \code{lfactorial},
\code{beta}, \code{lbeta}, \code{choose}, \code{lchoose}, \code{besselI},
\code{besselJ}, \code{besselK} and \code{besselY}.

Unqualified scalar calls such as \code{log1p(x[i])} use the underlying
math library directly. Even in strict mode, interpreted R can round a tiny
argument differently or return zero with a different sign. At
\code{x <- .Machine$double.eps}, for example, scalar \code{log1p(x) / x}
can be just below one in a native kernel and exactly one in the interpreter.
Element-wise vector and matrix calls and qualified calls such as
\code{base::log1p(x)} use R's primitive rules near zero.

For distributions, use the \code{d}, \code{p}, \code{q} or \code{r}
prefix for \code{norm}, \code{lnorm},
\code{unif}, \code{logis}, \code{cauchy}, \code{weibull}, \code{exp},
\code{gamma}, \code{beta}, \code{chisq}, \code{f}, \code{t}, \code{pois},
\code{binom}, \code{nbinom}, \code{geom}, \code{hyper}, \code{wilcox}
and \code{signrank}. The studentized range supports \code{ptukey} and
\code{qtukey}. Use scalar arguments with positional or exact argument
names. Normal R conventions apply for \code{ncp}, gamma \code{rate} or
\code{scale}, negative binomial \code{prob} or \code{mu}, and tail and
log flags. Prefer \code{TRUE} and \code{FALSE} for \code{lower.tail},
\code{log} and \code{log.p}. The numeric options of Rmath distributions
are truncated toward zero, so a value just below one can select the
opposite tail from one. The selected numerical mode also applies to
arithmetic in function arguments. If rounding can change a computed
option, use \code{"strict"} to preserve the order of operations.

For random generation, request one variate per call, for example
\code{rnorm(1)} or \code{rpois(1, lambda)}. Compiled draws use R's
generator and advance the seed on successful completion. Multiple
variates per call, Box-Muller normals and user-defined generators use
ordinary R execution.

R evaluates unsupported calls, including
\code{pbirthday}, \code{qbirthday}, \code{nextn}, \code{psmirnov}
and \code{qsmirnov}.

Mappings in \code{native} are local to the standalone call or the
returned function. A standalone mapping applies at function call sites
without assigning the mapped name in the caller. Local mappings take
precedence over session mappings from \code{\link{native_register}}.
For \code{f(x, fun)}, \code{native = list(fun = cpp_fun)} supplies
\code{cpp_fun} as the default. An explicit argument such as
\code{g(x, another_fun)} takes precedence. Each combination of registered
functions can reuse its own compiled loop.

To call a native function directly from a compiled expression or loop,
register its address through \code{native} or \code{\link{native_register}}.
Each argument and the result must be a single double. R evaluates
unregistered Rcpp or extendr exports and functions that take or return
vectors or matrices. If a mapped export \code{f} returns a vector or
matrix, \code{f(x) + 1} calls \code{f} once through R. The compiler
can add one to the result just as it can after \code{y <- f(x)}.

A function without loops can use scalar, vector or matrix arguments,
local assignments, supported deterministic math and distribution calls,
and a final expression or tail \code{return()}. For example,
\code{function(x, a) sqrt(x * x + a)} can run in one pass over \code{x}.
The result has logical, integer or double storage according to the
expression. Matrices retain their dimensions.

Use \code{accelerate()} to compile a numerical function with or without
an explicit loop. For example, \code{d <- accelerate(function(x) x * x)}
works directly on scalars, vectors and matrices. With
\code{g <- accelerate(function(x) d(x) + 1)}, the compiler can combine
the arithmetic in both functions into one pass. If \code{d} is an ordinary R function,
R evaluates the whole expression. R also handles unsupported operations,
side effects and changed bindings. Use the original function to debug calls
or inspect the call stack. Compiled calls skip the R debugger, and
fallback can add a frame to the stack.

For vectors and matrices, each assignment stores its result before the
next statement runs. For example, \code{p <- pnorm(x)} followed by
\code{sqrt(x) * p + exp(-x)} uses two passes and stores \code{p}.
Writing \code{sqrt(x) * pnorm(x) + exp(-x)} as one expression uses one
pass. The faster form depends on the operations and input size.

Element-wise arithmetic, comparisons and logical operations support
scalars and equal-length vectors. A shorter vector can be recycled an
exact number of times, including down the columns of a matrix. Two
matrices must have identical dimensions. Use \code{length()}, \code{nrow()}
and \code{ncol()} on input arguments. Conditions in \code{if} must be
scalar and both branches must agree on result shape and storage type.
R handles names, dimension names, incompatible shapes, partial recycling,
reductions and matrix products.

A function can combine compiled arithmetic with ordinary R calls.
For example, in \code{function(x, b, y) { p <- x \%*\% b; (y - p)^2 }},
R computes the matrix product and the compiler can combine subtraction
and squaring in one pass. An expression containing an unsupported
operation stays intact in R. R's JIT settings govern automatic byte
compilation of the surrounding function.

For an explicit loop that calls an R function, first accelerate the
called function, for example \code{twice <- accelerate(function(z) z * 2)}.
The compiler can combine one positional call with the loop,
such as \code{y[i] <- twice(x[i])}. The loop can refer to the accelerated
function by name or receive it as an argument. Each invocation checks the
current function binding. R executes loops requiring ordinary R functions
or side effects such as \code{cat(i)}. Eligible numerical inner loops
can still run as machine code.

Surrounding code runs in R. Unsupported syntax, masked operators,
unsafe argument evaluation, changes in storage type,
missing values and exceptional calculations can cause the original
numerical work to run in R. When R retries an expression or loop,
it recomputes the arithmetic inside it. A different rounding order can
change both the result and any warnings near a domain boundary.
R calls with observable effects are never replayed.
The cache is local to the returned function and the current R process.
Save the original R function and call \code{accelerate()} again after
loading it or upgrading the package. A saved accelerated function may
refer to internal functions that changed between releases.

When the package loads, it sets \code{accelerate.numeric.mode} to
\code{"strict"} and \code{accelerate.threads} to \code{2L} unless you
have already set them. Use \code{getOption("accelerate.numeric.mode")}
or \code{getOption("accelerate.threads")} to inspect the settings.

Choose an arithmetic mode with \code{options(accelerate.numeric.mode = "strict")}.
\describe{
  \item{\code{"strict"} (default)}{The compiler keeps the original order
    and rounds each operation separately.}
  \item{\code{"ordered"}}{The compiler keeps sums in their original order.
    It may round a multiplication and the following addition or subtraction once.}
  \item{\code{"relaxed"}}{The compiler may also split a sum into partial
    sums and combine them.}
}
Removing the option restores strict arithmetic.
The compiler reads this option on each invocation and caches code separately
for each mode. In relaxed mode, the result can depend on the thread limit.
Rounding differences can grow when terms nearly cancel, change a comparison
or affect a poorly conditioned result. Compare the accelerated and original
R functions on the same inputs using a tolerance appropriate to the data.
No fixed error bound is guaranteed.

\code{options(accelerate.threads = 2L)} sets the default upper limit
for large independent numerical loops, including the calling thread.
Use \code{1L} for serial execution. The limit is capped by the available
parallelism and 32 threads. Interrupt checks run on the calling thread. These options apply to package kernels. External providers
control their own arithmetic and threading.

Compilation and input checks can outweigh the benefit for short loops.
Compare results and timings on representative inputs before relying on
acceleration.
}
\examples{
d <- accelerate(function(x) x * x)
g <- accelerate(function(x) d(x) + 1)
stopifnot(identical(d(3), 9), identical(g(3), 10))

transform_values <- accelerate(function(x, a) sqrt(x * x + a))
x <- matrix(1:6, nrow = 2)
a <- c(1, 2)
stopifnot(identical(transform_values(x, a), sqrt(x * x + a)),
          identical(transform_values(a, 1), sqrt(a * a + 1)))

step <- function(s, demand) {
    s <- s - demand
    if (s <= 10) s <- s + 50
    s
}
step_fast <- accelerate(step)
stopifnot(identical(step_fast(12, 3), 59))
inventory <- accelerate(function(orders, fun) {
    stock <- 60
    for (order in orders) stock <- fun(stock, order)
    stock
})
stopifnot(identical(inventory(c(20, 15, 16, 9), step_fast), 50))


x <- c(2, 4, -1, 6)
y <- numeric(length(x))
accelerate(for (i in seq_along(x)) {
    y[i] <- 2 * x[i] + 1
})
stopifnot(identical(y, 2 * x + 1), identical(i, 4L))

counts <- 0:5
mass <- numeric(length(counts))
accelerate(for (i in seq_along(counts)) {
    mass[i] <- stats::dpois(counts[i], lambda = 2)
})
stopifnot(identical(mass, stats::dpois(counts, 2)))

values <- c(NA_real_, 3, Inf, -2, 0.25)
total <- 0
accelerate(for (i in seq_along(values)) {
    if (!is.finite(values[i])) next
    total <- total + min(1, max(-1, values[i]))
})
stopifnot(identical(total, 0.25))

result <- accelerate({
    total <- 0
    for (v in x) total <- total + v
    total
})
stopifnot(identical(result, sum(x)))

running <- function(x, threshold) {
    y <- numeric(length(x))
    s <- 0
    for (i in seq_along(x)) {
        if (x[i] > threshold) s <- s + x[i] else s <- 0
        y[i] <- s
    }
    y
}
fast <- accelerate(running)
x <- c(1, 2, -1, 4, 5)
fast(x, 0)
stopifnot(identical(fast(x, 0), running(x, 0)))
}
