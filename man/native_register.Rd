\name{native_register}
\alias{native_register}
\title{Register native scalar functions for numerical expressions and loops}
\usage{
native_register(..., envir = parent.frame())
}
\arguments{
  \item{...}{A native export, named mappings such as
  \code{test_fun = cpp_fun}, a named list of mappings, or a zero-argument
  provider that returns a named list of typed scalar addresses.}
  \item{envir}{Environment containing the R exports. When omitted, each
  export is looked up in the calling environment and then in the
  provider's defining environment. An explicit environment is used alone.}
}
\description{
Register functions for subsequent calls to \code{\link{accelerate}} in this
session. The name on the left of each mapping is the function name used
in the expression or loop. For a mapping local to one loop or function, pass
\code{native = list(test_fun = cpp_fun)} to \code{accelerate} directly.
}
\details{
A normal Rcpp or extendr export uses its generated R interface.
A provider supplies the scalar addresses needed to call the functions
directly in machine code. Pass a provider to \code{native_register} to
register all its exports. For a single export, the provider itself can
also appear as the value of a mapping. A provider with several exports
uses the mapping name to select the export.

Use \code{accelerate::scalar(&function_name)} in C++ or
\code{accelerate_scalar!(function_name, f64)} in Rust. In Rust, specify
one \code{f64} per parameter and use the C calling convention.
Direct calls in expressions and loops require one or more scalar
double arguments and a single double result. Functions with vector
or matrix inputs or outputs need no scalar registration.
The provider must supply the corresponding native address for each R export.
Compile the provider and functions together in the same library.
If a wrapper computes the \code{PACKAGE} argument of \code{.Call()},
R runs the wrapper so that the argument is evaluated on each call.

Only register deterministic functions without side effects. The native
function must not use the R API, signal conditions, throw exceptions or panic.
A numerical loop can discard its work and run again in R.

Registration lasts until the session ends or you remove the mapping
with \code{\link{native_unregister}}. After rebuilding the library,
repeat registration and create a new accelerated function.
}
\value{Invisible \code{NULL}.}
\examples{
\dontrun{
library(accelerate)
header <- system.file("include", "accelerate.h", package = "accelerate")
Rcpp::sourceCpp(code = sprintf('
#include <Rcpp.h>
#include "\%s"

// [[Rcpp::export]]
double cpp_step(double x) { return 2.0 * x; }

// [[Rcpp::export]]
Rcpp::List cpp_functions() {
    return Rcpp::List::create(Rcpp::_["cpp_step"] = accelerate::scalar(&cpp_step));
}
', header))
f <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- test_fun(x[i])
    y
}
# Use the export in a standalone loop.
x <- c(1, 2, 3)
y <- numeric(length(x))
accelerate(for (i in seq_along(x)) y[i] <- test_fun(x[i]),
           native = list(test_fun = cpp_functions))
stopifnot(identical(y, 2 * x))

# Use the export under a local name.
g <- accelerate(f, native = list(test_fun = cpp_step))
stopifnot(identical(g(1:3), c(2, 4, 6)))

# Supply its scalar address locally, or register it for the session.
g <- accelerate(f, native = list(test_fun = cpp_functions))
stopifnot(identical(g(1:3), c(2, 4, 6)))
native_register(cpp_functions)
native_register(test_fun = cpp_step)
g <- accelerate(f)
stopifnot(identical(g(1:3), c(2, 4, 6)))

apply_fun <- function(x, fun) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- fun(x[i])
    y
}
g <- accelerate(apply_fun, native = list(fun = cpp_step))
stopifnot(identical(g(1:3), g(1:3, cpp_step)),
          identical(g(1:3, sqrt), sqrt(1:3)))

# For Rust, use rextendr with accelerate's installed macro.
helper <- system.file("rust", "accelerate.rs", package = "accelerate")
rextendr::rust_source(code = sprintf('
use extendr_api::prelude::*;
include!(r"\%s");

#[extendr]
extern "C" fn rust_step(x: f64) -> f64 { x + 2.0 }

#[extendr]
fn rust_functions() -> List {
    list!(rust_step = accelerate_scalar!(rust_step, f64))
}
', helper))
native_register(rust_functions)

both <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- rust_step(cpp_step(x[i]))
    y
}
g <- accelerate(both)
stopifnot(identical(g(1:3), both(1:3)))
native_unregister("test_fun", "cpp_step", "rust_step")
}
}
