library(accelerate)

# Verify registration through the generated entry point, including the
# package's requirement that callers use native symbols.
dll <- getLoadedDLLs()[["accelerate"]]
providers <- getDLLRegisteredRoutines(dll)[[".Call"]][["wrap__rcpp_providers"]]
stopifnot(!dll[["dynamicLookup"]], length(.Call(providers)) > 0L,
          inherits(try(.Call("wrap__rcpp_providers", PACKAGE = "accelerate"),
                       silent = TRUE), "try-error"))

# One registration function supplies multiple scalar addresses in a single DLL.
# sourceCpp starts a child R session in its build directory.
startup <- Sys.getenv("R_TESTS")
if (file.exists(startup)) Sys.setenv(R_TESTS = normalizePath(startup))
before <- names(getLoadedDLLs())
header <- system.file("include", "accelerate.h", package = "accelerate", mustWork = TRUE)
Rcpp::sourceCpp(code = sprintf('
#include <Rcpp.h>
#include "%s"

// [[Rcpp::export]]
double cpp_step(double x) { return 2.0 * x; }

// [[Rcpp::export]]
double cpp_shift(double x, double offset = 1.0) { return x + offset; }

// Instrument a scalar calculation to count evaluations in compiled code.
static int evaluations = 0;

// [[Rcpp::export]]
double measured(double x) { ++evaluations; return x + 1.0; }

// [[Rcpp::export]]
int evaluation_count() { return evaluations; }

// [[Rcpp::export]]
Rcpp::List measure_provider() {
    return Rcpp::List::create(Rcpp::_["measured"] = accelerate::scalar(&measured));
}

// [[Rcpp::export]]
Rcpp::NumericVector cpp_exp(Rcpp::NumericVector x) { return Rcpp::exp(x); }

static int copies = 0;

// [[Rcpp::export]]
SEXP cpp_copy(SEXP x) {
    ++copies;
    return Rcpp::clone(x);
}

// [[Rcpp::export]]
int copy_count() { return copies; }

// [[Rcpp::export]]
Rcpp::List cpp_functions() {
    return Rcpp::List::create(
        Rcpp::_["cpp_step"] = accelerate::scalar(&cpp_step),
        Rcpp::_["cpp_shift"] = accelerate::scalar(&cpp_shift)
    );
}

// [[Rcpp::export]]
Rcpp::List step_provider() {
    return Rcpp::List::create(Rcpp::_["cpp_step"] = accelerate::scalar(&cpp_step));
}

// [[Rcpp::export]]
Rcpp::List wrong_arity() {
    return Rcpp::List::create(
        Rcpp::_["cpp_step"] = accelerate::scalar(&cpp_step),
        Rcpp::_["cpp_shift"] = accelerate::scalar(&cpp_step)
    );
}
', header))

fails <- function(expr) inherits(try(force(expr), silent = TRUE), "try-error")
stopifnot(fails(native_register(wrong_arity)),
          fails(native_register(function() list())),
          fails(native_register(1)),
          is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))))
local({
    cpp_step <- function(x) x
    cpp_shift <- get("cpp_shift", envir = .GlobalEnv)
    stopifnot(fails(native_register(cpp_functions)))
})

x <- c(-2, 0, 0.125, 2)
mapped <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- test_fun(x[i])
    y
}
apply_fun <- function(x, fun) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- fun(x[i])
    y
}
stats_of <- function(g) accelerate:::loop_stats(g)[[1L]]

# A nested export and an explicit assignment both run the export once and
# compile the arithmetic on its result. A retry reuses the saved value.
local({
    copy <- cpp_copy
    native <- list(copy = cpp_copy)
    assigned <- accelerate(function(x) {
        y <- copy(x)
        y + 1
    }, native = native)
    nested <- accelerate(function(x) copy(x) + 1, native = native)
    argument <- accelerate(function(x, copy) copy(x) + 1, native = native)
    symbol <- body(cpp_copy)[[2L]]
    direct <- accelerate(function(x) .Call(symbol, x) + 1)
    for (g in list(assigned, nested, argument, direct)) {
        for (value in list(3, 1:9, matrix(1:12, 4))) {
            n <- copy_count()
            runs <- stats_of(g)["runs"]
            stopifnot(identical(g(value), value + 1), copy_count() == n + 1L,
                      stats_of(g)["runs"] == runs + 1)
        }
    }
    retry <- accelerate(function(x) sqrt(copy(x)), native = native)
    n <- copy_count()
    stopifnot(is.nan(suppressWarnings(retry(-1))), copy_count() == n + 1L,
              stats_of(retry)["retries"] == 1)
    native_register(copy = cpp_copy)
    on.exit(native_unregister("copy"))
    combined <- accelerate(function(x) sqrt(copy(x) + 1) * 2)
    probability <- accelerate(function(x) stats::pnorm(copy(x)) + 1)
    pair <- accelerate(function(x, y) copy(x) - copy(y))
    n <- copy_count()
    stopifnot(identical(combined(3), 4), stats_of(combined)["runs"] == 1,
              identical(probability(x), stats::pnorm(x) + 1), stats_of(probability)["runs"] == 1,
              identical(pair(8, 3), 5), stats_of(pair)["runs"] == 1,
              copy_count() == n + 4L)
    # A matrix shape error stops the calculation before the next export.
    add <- function(a, b, c) copy(a) + b + copy(c)
    g <- accelerate(add)
    a <- matrix(1:4, 2)
    b <- matrix(1:4, 1)
    expected <- tryCatch(add(a, b, a), error = conditionMessage)
    n <- copy_count()
    stopifnot(identical(tryCatch(g(a, b, a), error = conditionMessage), expected),
              copy_count() == n + 1L, identical(g(a, a, a), add(a, a, a)))
    table <- data.frame(x = 1:3)
    for (fn in list(assigned, nested)) {
        message <- tryCatch(fn(NULL), error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported data type for numerical computation: NULL"))
    }
    n <- copy_count()
    shifted <- accelerate(function(x, y) copy(x) + y)
    message <- tryCatch(shifted(x, table), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported data type for numerical computation: data.frame"),
              copy_count() == n, identical(shifted(x, 2), x + 2))
    # The first calculation supplies the offset for the second argument.
    state <- environment()
    offset <- 0
    measure <- function(value) {
        state$offset <- mean(value)
        value
    }
    stopifnot(identical(shifted(measure(x), offset), x + mean(x)))
    n <- copy_count()
    message <- tryCatch(pair(table, x), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported data type for numerical computation: data.frame"),
              copy_count() == n + 1L)
    assigned_missing <- function(x) {
        z <- copy(x)
        z + NA_real_
    }
    # Literal inputs to arithmetic on exports are checked before the kernel.
    # A separate calculation earlier in the expression keeps its own plan.
    n <- copy_count()
    for (f in list(function(x) copy(x) + NA_real_, function(x) copy(x) + NaN,
                   function(x) copy(x) + NA_integer_, function(x) copy(x) + NA)) {
        stopifnot(summary(accelerate(f))$coverage == "fallback")
    }
    staged <- accelerate(function(x) x * 2 + copy(x) + NA_real_)
    info <- summary(staged)
    stopifnot(identical(info$coverage, "partial"), copy_count() == n,
              identical(info$parts$code[info$parts$plan == "Native"], "x * 2"),
              identical(staged(x), x * 2 + x + NA_real_), copy_count() == n + 1L)
    for (f in list(assigned_missing, function(x) copy(x) + NA_real_,
                   function(x, y = NA_real_) copy(x) + y,
                   function(x) sqrt(copy(x) + NA_integer_),
                   function(x) stats::dnorm(copy(x), log = TRUE),
                   function(x) copy(x) / 2 + 1)) {
        g <- accelerate(f)
        n <- copy_count()
        message <- tryCatch(g(table), error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported data type for numerical computation: data.frame"),
                  copy_count() == n + 1L)
        stopifnot(identical(g(x), f(x)), copy_count() == n + 3L)
    }
    stopifnot(identical(accelerate(function(x) copy(x))(table), table))
    n <- copy_count()
    stopifnot(fails(pair(stop("first"), 2)), copy_count() == n)
    `+` <- function(a, b) b
    stopifnot(identical(nested(2), 1), copy_count() == n, stats_of(nested)["runs"] == 3)
})

# A scalar address cannot replace a wrapper that must evaluate PACKAGE.
local({
    sym <- body(cpp_step)[[2L]]
    cpp_step <- function(x) .Call(sym, x, PACKAGE = pkg)
    pkg <- "example"
    native_register(step_provider)
    on.exit(native_unregister("cpp_step"))
    g <- accelerate(function(x) cpp_step(x) + 1)
    stopifnot(identical(g(3), 7), stats_of(g)["runs"] == 1)
    rm(pkg)
    stopifnot(fails(g(3)), stats_of(g)["runs"] == 1)
})

# An external scalar provider retains R's call order across columns.
local({
    f <- function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- x[i] + test_fun(a[i, j])
        a
    }
    g <- accelerate(f, native = list(test_fun = step_provider))
    a <- matrix(1, length(x), 8L)
    stopifnot(identical(g(a, x), a * 2 + x), stats_of(g)["runs"] == 1,
              stats_of(g)["jammed_by_2"] == 0, stats_of(g)["jammed_by_4"] == 0)
})

# A factory can use a provider defined with its exports in another frame.
factory <- function(provider) accelerate(mapped, native = list(test_fun = provider))
created <- factory(step_provider)
stopifnot(identical(created(x), x * 2), stats_of(created)["runs"] == 1,
          fails(native_register(step_provider, envir = new.env())),
          fails(native_register(test_fun = step_provider, envir = new.env())))
local({
    native_register(step_provider)
    stopifnot(!is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))))
    native_unregister("cpp_step")
})

# A session alias applies to calls, including in formal defaults. An
# ordinary variable or a captured expression must retain its value.
local({
    native_register(scale = cpp_step)
    on.exit(native_unregister("scale"))
    scale <- 5
    default <- function(x, scale = 2) x * scale
    data <- function(x) list(x * scale, quote(scale(3)), base::quote(scale(4)))
    nested <- function(x) { inner <- function() scale(x); x * scale }
    stopifnot(identical(accelerate(default)(3), default(3)),
              identical(accelerate(data)(3), data(3)),
              identical(accelerate(nested)(3), nested(3)),
              identical(accelerate(function(x = scale(3)) x)(), 6),
              identical(accelerate(function(x, scale) scale(x))(3), 6))
})

# Evaluate arithmetic in the selected mode before passing the result to
# a provider, a built-in routine or an accelerated function. Ordinary functions
# keep the enclosing loop and its argument arithmetic in R.
local({
    saved <- options("accelerate.numeric.mode")
    on.exit(options(saved))
    x <- c(2 * (1 + 2^-27), 1 - 2^-27)
    multiply <- accelerate(function(a, b) a * b - 1)
    direct <- accelerate(function(a, b) pnorm(1, lower.tail = a * b - 1))
    indirect <- accelerate(function(a, b) {
        z <- a * b - 1
        read <- function() z
        value <- read()
        pnorm(1, lower.tail = value)
    })
    provider <- accelerate(function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- test_fun(x[1L] * x[2L] - 1)
        y
    }, native = list(test_fun = step_provider))
    apply <- accelerate(function(x, fun) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- fun(x[1L] * x[2L] - 1)
        y
    })
    probability <- function(z) pnorm(1, 0, 1, z)
    compiled <- accelerate(probability)
    a <- x[1L]
    b <- x[2L]
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        value <- multiply(a, b)
        expected <- probability(value)
        stopifnot(identical(provider(x), rep(cpp_step(value), length(x))),
                  identical(direct(a, b), expected), identical(indirect(a, b), expected),
                  identical(apply(x, probability), rep(probability(a * b - 1), length(x))),
                  identical(apply(x, compiled), rep(expected, length(x))))
    }
    for (fun in list(multiply, provider, direct, indirect)) {
        for (s in accelerate:::loop_stats(fun))
            stopifnot(s["runs"] == 3, s["kernels"] == 3, s["retries"] == 0)
    }
    s <- stats_of(apply)
    stopifnot(s["runs"] == 3, s["retries"] == 0,
              s["inlined"] == 3 * length(x))
})

# Compare scalar calls with Rcpp and vector calls with R. Check exp directly
# because its rounding at the final input can disappear in the sum.
local({
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    z <- c(1, 0.2, 0, 1e-8)
    scalar <- accelerate(function(x) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- exp(-x[i])
        out
    })
    stopifnot(identical(scalar(z), cpp_exp(-z), num.eq = FALSE),
              stats_of(scalar)["runs"] == 1, stats_of(scalar)["retries"] == 0)
    e <- accelerate(function(x) exp(-x))
    g <- accelerate(function(x) sqrt(x) * pnorm(x) + exp(-x))
    expected <- exp(-z)
    stopifnot(identical(e(z), expected, num.eq = FALSE),
              stats_of(e)["runs"] == 1, stats_of(e)["retries"] == 0)
    first <- g(z)
    second <- g(z)
    counts <- stats_of(g)
    stopifnot(identical(first, sqrt(z) * pnorm(z) + expected),
              identical(first, second), counts["kernels"] == 1,
              counts["runs"] == 2, counts["retries"] == 0)
})

stopifnot(fails(accelerate(mapped, native = cpp_step)),
          fails(accelerate(mapped, native = list(cpp_step))),
          fails(accelerate(mapped, native = list(test_fun = 1))),
          fails(accelerate(mapped, native = list(test_fun = cpp_step, test_fun = cpp_shift))),
          fails(accelerate(mapped, native = list(test_fun = wrong_arity))))

# No session registration is required to call an export under a local alias.
direct <- accelerate(mapped, native = list(test_fun = cpp_step))
shift <- accelerate(mapped, native = list(test_fun = cpp_shift))
stopifnot(identical(direct(x), x * 2), identical(shift(x), x + 1),
          identical(direct(x), x * 2), fails(mapped(x)), fails(accelerate(mapped)(x)),
          !exists("test_fun", inherits = FALSE))
local_fun <- accelerate(apply_fun, native = list(fun = cpp_step))
stopifnot(identical(local_fun(x), x * 2), identical(local_fun(x, cpp_shift), x + 1),
          identical(local_fun(x, function(z) z - 7), x - 7))

# Standalone calls keep aliases out of the caller, including during retries.
out <- numeric(length(x))
accelerate(for (i in seq_along(x)) out[i] <- test_fun(x[i]),
           native = list(test_fun = cpp_shift))
stopifnot(identical(out, x + 1), !exists("test_fun", inherits = FALSE))
test_fun <- "preserved"
code <- accelerate:::prepare_loop(quote(for (i in seq_along(x)) out[i] <- test_fun(x[i])),
                                 list(test_fun = step_provider), environment())
eval(code, envir = environment())
stopifnot(identical(out, 2 * x), identical(test_fun, "preserved"),
          identical(accelerate:::stats(code[[2L]])[1:3], c(1, 1, 0)))
values <- c(NA_real_, 1, 2, 3)
accelerate({
    quoted <- base::quote(test_fun(values[i]))
    for (i in seq_along(values)) out[i] <- base::abs(test_fun(values[i]))
}, native = list(test_fun = step_provider))
stopifnot(identical(out, abs(values * 2)), identical(test_fun, "preserved"),
          identical(quoted, quote(test_fun(values[i]))))
rm(test_fun)
mapped_return <- function(x) {
    accelerate(for (i in seq_along(x)) return(test_fun(x[i])),
               native = list(test_fun = step_provider))
    99
}
stopifnot(identical(mapped_return(x), x[1L] * 2))

# An inline scalar provider gives the alias a direct machine-code target.
typed <- accelerate(mapped, native = list(test_fun = step_provider))
stopifnot(identical(typed(x), x * 2), stats_of(typed)["runs"] == 1,
          !"iterations" %in% names(stats_of(typed)),
          identical(typed(c(NA_real_, x)), c(NA_real_, x * 2)),
          stats_of(typed)["retries"] == 1,
          is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))))
# Registering an alias also makes the scalar available as an argument by identity.
native_register(test_fun = step_provider)
session_map <- accelerate(apply_fun)
stopifnot(identical(session_map(x, cpp_step), x * 2),
          stats_of(session_map)["runs"] == 1,
          !"iterations" %in% names(stats_of(session_map)))
native_register(cpp_functions)

# Loop-free expressions use the registered address only for scalar arguments.
scalar_call <- accelerate(function(x) cpp_shift(cpp_step(x)) + 1)
local_call <- accelerate(function(x) step(x) + 1, native = list(step = step_provider))
cell <- matrix(3, 1, 1)
stopifnot(identical(scalar_call(3), 8), stats_of(scalar_call)["runs"] == 1,
          identical(local_call(3), 7), stats_of(local_call)["runs"] == 1,
          identical(local_call(cell), cpp_step(cell) + 1),
          stats_of(local_call)["runs"] == 1,
          identical(local_call(4), 9), stats_of(local_call)["kernels"] == 1,
          stats_of(local_call)["runs"] == 2)

# Each argument and local calculation has one value per call. Distinct
# invocations, including successive loop iterations, evaluate independently.
local({
    native_register(measure_provider)
    on.exit(native_unregister("measured"))
    square <- accelerate(function(x) x * x)
    reused <- accelerate(function(x) {
        z <- measured(x)
        z * z
    })
    check <- function(f, x, expected, calls) {
        force(x)
        fast <- accelerate(f)
        before <- evaluation_count()
        stopifnot(identical(fast(x), expected), evaluation_count() - before == calls,
                  stats_of(fast)["runs"] == 1)
    }
    check(function(x) reused(x) + 1, 2, 10, 1)
    check(function(x) square(measured(x)) + 1, 2, 10, 1)
    check(function(x) square(square(measured(x))) + 1, 2, 82, 1)
    nested <- accelerate(function(x) square(measured(x)))
    check(function(x) nested(x) + nested(x + 1), 2, 25, 2)
    check(function(x) if (x > 0) nested(x) else 0, -1, 0, 0)
    check(function(x) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- nested(x[i])
        out
    }, 1:4, c(4, 9, 16, 25), 4)

    # R uses one scalar result for the whole vector or matrix.
    broadcast <- accelerate(function(x, y) square(measured(x)) + y)
    conditional <- accelerate(function(x, y, enabled) if (enabled) reused(x) + y else y + 0)
    before <- evaluation_count()
    for (y in list(1:100, matrix(as.double(1:15), 5))) {
        stopifnot(identical(broadcast(2, y), 9 + y), evaluation_count() == before + 1L,
                  identical(conditional(3, y, FALSE), y + 0), evaluation_count() == before + 1L,
                  identical(conditional(3, y, TRUE), 16 + y), evaluation_count() == before + 2L)
        before <- evaluation_count()
    }
    stopifnot(stats_of(broadcast)["runs"] == 2, stats_of(conditional)["runs"] == 4)
})

# A symbolic default and a forwarded function select the same registered
# scalar addresses as explicit arguments, including after a change of target.
local({
    step <- cpp_step
    map <- accelerate(function(x, fn = step) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- fn(x[i])
        y
    })
    forward <- function(x, ...) map(x, ..1)
    forced <- function(x, ...) {
        force(..2)
        map(x, ..2)
    }
    stopifnot(identical(map(x), 2 * x),
              identical(forward(x, cpp_step), 2 * x),
              identical(forced(x, stop("unused"), cpp_shift), x + 1))
    step <- cpp_shift
    stopifnot(identical(map(x), x + 1), stats_of(map)["runs"] == 4,
              stats_of(map)["kernels"] == 2, stats_of(map)["retries"] == 0)
})

# A prior write in the loop can change a lazy default before its first
# call. An explicit argument still resolves in the caller's environment.
local({
    fn <- function(z) z + 20
    map <- function(n, x, fn = cpp_step) {
        y <- numeric(n)
        for (i in seq_len(n)) {
            cpp_step <- x[i]
            y[i] <- fn(x[i])
        }
        y
    }
    fast <- accelerate(map)
    values <- c(1, 2)
    stopifnot(identical(fast(2, values, cpp_step), c(2, 4)),
              identical(fast(2, values), map(2, values)),
              identical(fast(2, values), c(21, 22)),
              stats_of(fast)["runs"] == 1)
})

f <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        y[i] <- cpp_shift(cpp_step(x[i])) + cpp_shift(offset = 2, x = x[i])
    }
    y
}
g <- accelerate(f)
counts <- function() accelerate:::loop_stats(g)[[1L]]
stopifnot(identical(g(x), f(x)), identical(g(1:3), f(1:3)),
          counts()["runs"] == 2, !"iterations" %in% names(counts()),
          counts()["retries"] == 0)

# Both session and local mappings reuse the address belonging to the export.
native_register(test_fun = cpp_shift)
accelerate(for (i in seq_along(x)) out[i] <- test_fun(x[i]))
stopifnot(identical(out, x + 1), !exists("test_fun", inherits = FALSE))
accelerate(for (i in seq_along(x)) out[i] <- test_fun(x[i]),
           native = list(test_fun = cpp_step))
stopifnot(identical(out, 2 * x), !exists("test_fun", inherits = FALSE))
session_fun <- accelerate(mapped)
override <- accelerate(mapped, native = list(test_fun = cpp_step))
stopifnot(identical(session_fun(x), x + 1), identical(override(x), x * 2),
          identical(accelerate(mapped)(x), x + 1),
          stats_of(session_fun)["runs"] == 1, stats_of(override)["runs"] == 1,
          fails(mapped(x)))
native_register(list(test_fun = cpp_step))
stopifnot(identical(accelerate(mapped)(x), 2 * x), identical(session_fun(x), x + 1))

# Select and cache a different plan for each function argument.
ordinary <- accelerate(function(x, cpp_step = abs) {
    for (i in seq_along(x)) x[i] <- cpp_step(x[i])
    x
})
stopifnot(any(grepl("at call time", summary(ordinary)$parts$note)),
          identical(ordinary(x), abs(x)), stats_of(ordinary)["runs"] == 0)
progress <- accelerate(function(x, fun) {
    for (i in seq_along(x)) {
        print(i)
        x[i] <- fun(x[i])
    }
    x
}, native = list(fun = cpp_step))
stopifnot(summary(progress)$coverage == "fallback",
          any(grepl("checked against registrations", summary(progress)$parts$note)))
dynamic <- accelerate(apply_fun, native = list(fun = cpp_step))
planned <- summary(dynamic)
stopifnot(identical(planned$coverage, "partial"),
          any(grepl("registered function argument by default", planned$parts$note)),
          stats_of(dynamic)["kernels"] == 0)
stopifnot(identical(dynamic(x), 2 * x),
          identical(dynamic(x, fun = cpp_shift), x + 1),
          identical(dynamic(x, cpp_step), 2 * x),
          identical(dynamic(x, abs), abs(x)),
          stats_of(dynamic)["runs"] == 3, stats_of(dynamic)["kernels"] == 2,
          identical(dynamic(numeric(), stop("unused")), numeric()),
          identical(summary(dynamic), planned))
unmapped <- accelerate(apply_fun)
stopifnot(identical(unmapped(x, cpp_step), x * 2),
          identical(unmapped(x, cpp_shift), x + 1), stats_of(unmapped)["runs"] == 2)
calls <- 0L
stopifnot(identical(unmapped(x, {calls <<- calls + 1L; cpp_shift}), x + 1),
          calls == 1L, stats_of(unmapped)["runs"] == 2)

# Promise reads are committed only when a call actually ran.
local({
    selected <- cpp_step
    check <- accelerate(function(x, fun) {
        out <- numeric(length(x))
        for (i in seq_along(x)) if (x[i] > 0) out[i] <- fun(x[i])
        selected <<- cpp_shift
        fun(3)
    })
    stopifnot(identical(check(c(-2, -1), selected), 4))
    selected <- cpp_step
    stopifnot(identical(check(x, selected), 6), stats_of(check)["runs"] == 2)
})

# Replacing the R function invalidates the native call even with a cached loop.
saved <- cpp_step
cpp_step <- function(x) x + 100
stopifnot(identical(g(x), f(x)), counts()["runs"] == 2)
cpp_step <- saved
stopifnot(identical(g(x), f(x)), counts()["runs"] == 3)

# Validate the entire request before removing any session mappings.
stopifnot(fails(native_unregister("test_fun", NA_character_)),
          fails(native_unregister("test_fun", "")), fails(native_unregister(NULL)),
          fails(native_unregister(1)), identical(accelerate(mapped)(x), 2 * x))

# Removing an alias leaves the provider registered and the library loaded.
native_unregister("test_fun")
native_unregister("test_fun")
stopifnot(fails(accelerate(mapped)(x)), identical(cpp_step(3), 6),
          identical(session_fun(x), x + 1), identical(override(x), 2 * x),
          identical(typed(x), 2 * x),
          !is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))))

# Remove one scalar from a multi-function provider. A previously compiled
# loop keeps running, and the other scalar remains available to new plans.
native_unregister("cpp_step")
stopifnot(is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))),
          !is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_shift(v)))),
          identical(g(x), f(x)), counts()["runs"] == 4)

# Re-registration and removal by name also work for an overridden built-in.
native_register(cpp_functions)
native_register(sqrt = cpp_step, test_fun = cpp_shift)
root <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- sqrt(x[i])
    y
}
masked <- accelerate(root)
stopifnot(identical(masked(x), 2 * x), stats_of(masked)["runs"] == 1)
native_unregister(c("sqrt", "test_fun"))
restored <- accelerate(root)
stopifnot(identical(restored(c(4, 9)), c(2, 3)), stats_of(restored)["runs"] == 1,
          identical(masked(x), 2 * x), fails(accelerate(mapped)(x)))
native_register(test_fun = cpp_step)
native_unregister("test_fun", "cpp_shift")
stopifnot(fails(accelerate(mapped)(x)),
          is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_shift(v)))),
          !is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))))

# Clearing all registrations leaves local mappings and built-ins intact.
native_register(test_fun = cpp_step, sqrt = cpp_step)
native_unregister()
stopifnot(is.null(accelerate:::plan(quote(for (v in x) s <- s + cpp_step(v)))),
          fails(accelerate(mapped)(x)), identical(typed(x), 2 * x),
          identical(accelerate(root)(c(4, 9)), c(2, 3)),
          identical(accelerate(mapped, native = list(test_fun = cpp_step))(x), 2 * x))
native_register(cpp_functions)

# After unloading, the original calls reach R's invalid-symbol error.
dlls <- setdiff(names(getLoadedDLLs()), before)
dll <- grep("^sourceCpp_", dlls, value = TRUE)
stopifnot(length(dll) == 1L)
dyn.unload(getLoadedDLLs()[[dll]][["path"]])
stopifnot(fails(scalar_call(3)), fails(local_call(3)),
          stats_of(scalar_call)["runs"] == 1, stats_of(local_call)["runs"] == 2,
          fails(f(x)), fails(g(x)), counts()["runs"] == 4,
          fails(override(x)), fails(dynamic(x, cpp_step)),
          stats_of(dynamic)["runs"] == 3)

# Drop the unloaded test DLL's mappings when sourcing tests in one R session.
native_unregister("cpp_step", "cpp_shift")
