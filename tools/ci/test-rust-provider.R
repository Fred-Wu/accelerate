# Run from tools/build-rust.R with the package's offline Cargo configuration.
# Build an independent extendr library against the installed public macro.
library(accelerate)
helper <- system.file("rust", "accelerate.rs", package = "accelerate", mustWork = TRUE)
fixture <- "../tools/ci/rust-provider"
stopifnot(file.copy(c(helper, file.path(fixture, c("Cargo.toml", "lib.rs"))), build))
run("build", "--release", "--offline", "-j", "2", "--manifest-path",
    shQuote(file.path(build, "Cargo.toml")))

lib <- switch(Sys.info()[["sysname"]], Windows = "accelerate_provider.dll",
              Darwin = "libaccelerate_provider.dylib", "libaccelerate_provider.so")
path <- file.path(build, paste0("accelerate_provider", .Platform$dynlib.ext))
stopifnot(file.copy(file.path(target, "release", lib), path))
dll <- dyn.load(path)
wrap__rust_step <- getNativeSymbolInfo("wrap__rust_step", dll)
wrap__rust_functions <- getNativeSymbolInfo("wrap__rust_functions", dll)
rust_step <- function(x, offset = TRUE) .Call(wrap__rust_step, x, offset)
rust_functions <- function() .Call(wrap__rust_functions)

# An ordinary extendr export can supply the input to compiled arithmetic.
mapped <- accelerate(function(x, fun) fun(x, 3) + 1, native = list(fun = rust_step))
stopifnot(identical(mapped(2), 8), accelerate:::loop_stats(mapped)[[1L]]["runs"] == 1)

native_register(rust_functions)
indexed <- accelerate(function(x, fun) {
    for (i in 1:2) a <- fun(x[i, 1], 3)
    a
})
values <- matrix(1:2, 2)
stopifnot(identical(indexed(values, rust_step), 7),
          accelerate:::loop_stats(indexed)[[1L]]["runs"] == 1,
          startsWith(tryCatch(indexed(data.frame(x = 1:2), rust_step), error = conditionMessage),
                     "Unsupported numerical input: data.frame"))
expr <- accelerate(function(x) rust_step(x, 3) + 1)
stopifnot(identical(expr(2), 8), accelerate:::loop_stats(expr)[[1L]]["runs"] == 1)
# The library can remain loaded after the wrapper's symbol changes.
original_symbol <- wrap__rust_step
wrap__rust_step <- NULL
stopifnot(inherits(try(expr(2), silent = TRUE), "try-error"),
          accelerate:::loop_stats(expr)[[1L]]["runs"] == 1)
wrap__rust_step <- original_symbol
.Call <- function(...) 100
stopifnot(identical(expr(2), rust_step(2, 3) + 1),
          accelerate:::loop_stats(expr)[[1L]]["runs"] == 1)
rm(.Call)
# The extendr wrapper rejects logical arguments, including computed ones.
comparison <- accelerate(function(x) rust_step(x > 0, 3) + 1)
default_call <- accelerate(function(x) rust_step(x) + 1)
logical_error <- tryCatch(rust_step(TRUE, 3), error = conditionMessage)
stopifnot(is.character(logical_error),
          identical(tryCatch(expr(TRUE), error = conditionMessage), logical_error),
          identical(tryCatch(comparison(2), error = conditionMessage), logical_error),
          identical(tryCatch(default_call(2), error = conditionMessage), logical_error),
          accelerate:::loop_stats(expr)[[1L]]["runs"] == 1,
          accelerate:::loop_stats(comparison)[[1L]]["runs"] == 0)
f <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- rust_step(x[i], 3)
    y
}
g <- accelerate(f)
x <- c(-1, 0, 3.5)
counts <- function() accelerate:::loop_stats(g)[[1L]]
# extendr rejects NA for f64. A failed guard must reach that same error.
missing_input <- function(fun) tryCatch(fun(c(NA_real_, x)), error = conditionMessage)
stopifnot(identical(f(x), 2 * x + 3), identical(g(x), f(x)),
          counts()["runs"] == 1, !"iterations" %in% names(counts()),
          identical(missing_input(g), missing_input(f)), counts()["retries"] == 1)
dyn.unload(path)
stopifnot(inherits(try(expr(2), silent = TRUE), "try-error"),
          accelerate:::loop_stats(expr)[[1L]]["runs"] == 1)
stopifnot(inherits(try(g(x), silent = TRUE), "try-error"), counts()["runs"] == 1)
native_unregister("rust_step")
