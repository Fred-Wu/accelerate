# From the package root: Rscript --vanilla tools/benchmark-loops.R [n]
# Or run source("tools/benchmark-loops.R") in R. No warm-up calls.
# The source tree uses devtools. Outside it the script loads installed accelerate.
# Rcpp and a C++ compiler build the two example functions. Run via Rscript
# to keep their registrations and the benchmark seed in a separate session.

local({
    args <- if (!interactive()) commandArgs(trailingOnly = TRUE) else character()
    n <- if (length(args)) as.numeric(args[1L]) else 1e6
    stopifnot(is.finite(n), n >= 1, n <= .Machine$integer.max, n == floor(n))
    n <- as.integer(n)

    if (file.exists("inst/include/accelerate.h")) {
        devtools::load_all(".", quiet = TRUE, export_all = FALSE)
        header <- normalizePath("inst/include/accelerate.h", winslash = "/")
    } else {
        library(accelerate)
        header <- system.file("include", "accelerate.h", package = "accelerate", mustWork = TRUE)
    }

    # Both functions expose a typed address in addition to their Rcpp export.
    # Only the scalar calculation is in C++. All loops below are written in R.
    setup <- system.time({
        Rcpp::sourceCpp(env = environment(), code = sprintf('
            #include <Rcpp.h>
            #include <cmath>
            #include "%s"

            // [[Rcpp::export]]
            double bench_sqrt(double x) { return std::sqrt(x); }

            // [[Rcpp::export]]
            double bench_gelu(double x) { return x * R::pnorm(x, 0, 1, 1, 0); }

            // [[Rcpp::export]]
            Rcpp::List bench_scalars() {
                return Rcpp::List::create(
                    Rcpp::_["bench_sqrt"] = accelerate::scalar(&bench_sqrt),
                    Rcpp::_["bench_gelu"] = accelerate::scalar(&bench_gelu));
            }
        ', header))
        accelerate::native_register(bench_scalars)
    })

    # Two independent calculations with direct vectorised R equivalents.
    root_loop <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- sqrt(x[i])
        y
    }
    gelu_loop <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            z <- x[i]
            y[i] <- z * pnorm(z)
        }
        y
    }
    gelu <- function(z) z * pnorm(z)

    # Each step uses the previous result. Applying gelu(x) would change it.
    recurrent_loop <- function(x) {
        y <- numeric(length(x))
        state <- 0
        for (i in seq_along(x)) {
            z <- x[i] + 0.5 * state
            state <- z * pnorm(z)
            y[i] <- state
        }
        y
    }

    compare <- function(x, inline, step, cpp_step, vectorised = NULL) {
        force(x)
        force(step)
        force(cpp_step)
        # The same loop calls either the ordinary R helper or its locally
        # mapped, registered C++ equivalent. Only the binding changes.
        if (is.null(vectorised)) {
            with_step <- function(x) {
                y <- numeric(length(x))
                state <- 0
                for (i in seq_along(x)) {
                    state <- step(x[i] + 0.5 * state)
                    y[i] <- state
                }
                y
            }
        } else {
            with_step <- function(x) {
                y <- numeric(length(x))
                for (i in seq_along(x)) y[i] <- step(x[i])
                y
            }
        }

        # R may leave a local closure interpreted on its first invocation.
        # Include R byte-compilation in both pure R loop timings. Likewise
        # include accelerate() and the first native compilation for accelerate.
        baseline <- system.time(expected <- compiler::cmpfun(inline)(x))
        measure <- function(f, path, native = NULL) {
            force(f)
            accelerated <- path %in% c("native", "callback", "scalar")
            elapsed <- system.time({
                if (path == "loop") f <- compiler::cmpfun(f)
                if (path == "scalar") {
                    step_fast <- accelerate::accelerate(step)
                    environment(f) <- list2env(list(step = step_fast), parent = environment(f))
                }
                if (accelerated) f <- accelerate::accelerate(f, native = native)
                result <- f(x)
            })
            stopifnot(identical(result, expected))
            if (accelerated) {
                counters <- accelerate:::loop_stats(f)
                stopifnot(length(counters) == 1L)
                counts <- counters[[1L]]
                stopifnot(counts["runs"] == 1, counts["retries"] == 0,
                          ("iterations" %in% names(counts)) == (path != "native"))
                if (path == "scalar") {
                    stopifnot(counts["iterations"] == length(x), counts["inlined"] == length(x),
                              counts["direct"] == 0,
                              accelerate:::loop_stats(step_fast)[[1L]]["runs"] == 0)
                }
                if (path == "callback") {
                    stopifnot(counts["iterations"] == length(x), counts["direct"] == length(x))
                }
            }
            elapsed[["elapsed"]]
        }
        1000 * c(
            "Pure R loop, inline" = baseline[["elapsed"]],
            "Pure R loop, R helper" = measure(with_step, "loop"),
            "Vectorised R" = if (is.null(vectorised)) NA_real_ else measure(vectorised, "vector"),
            "accelerate, delegated Rcpp" = measure(inline, "native"),
            "accelerate, R helper" = measure(with_step, "callback"),
            "accelerate, accelerated R helper" = measure(with_step, "scalar"),
            "accelerate, registered Rcpp" = measure(with_step, "native", list(step = cpp_step))
        )
    }

    set.seed(42)
    x <- rnorm(n)
    cat(sprintf("R %s on %s, accelerate %s, Rcpp %s, R JIT %d, n = %d\n",
                getRversion(), R.version$platform, packageVersion("accelerate"),
                packageVersion("Rcpp"), compiler::enableJIT(-1L), n))
    cat(sprintf("Separate Rcpp setup and registration: %.3f s\n", setup[["elapsed"]]))
    times <- cbind(
        sqrt = compare(abs(x), root_loop, function(z) sqrt(z), bench_sqrt, sqrt),
        GELU = compare(x, gelu_loop, gelu, bench_gelu, gelu),
        recurrent_GELU = compare(x, recurrent_loop, gelu, bench_gelu)
    )
    cat("First-call elapsed milliseconds, including cmpfun() or accelerate() for loops.\n")
    cat("All results identical to the inline R loop.\n")
    print(round(times, 3), na.print = "n/a")
    cat("GELU is z * pnorm(z). The recurrence uses z = x[i] + 0.5 * previous output.\n")
    invisible(times)
})
