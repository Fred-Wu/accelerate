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
rust_step <- function(x, offset) .Call(wrap__rust_step, x, offset)
rust_functions <- function() .Call(wrap__rust_functions)

native_register(rust_functions)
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
stopifnot(inherits(try(g(x), silent = TRUE), "try-error"), counts()["runs"] == 1)
native_unregister("rust_step")
