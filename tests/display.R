library(accelerate)

previous <- options(deparse.cutoff = 100L, accelerate.showPlan = FALSE)

# Check console display and explicit print() separately.
display <- function(x) capture.output(methods::show(x))
f <- function(x, y = 42) x + y
auto <- display(accelerate(f))
stopifnot(length(auto) == 2L, trimws(auto[1L]) == "function (x, y = 42)",
          grepl("^\\.accelerate\\(<pointer: (0[xX])?[[:xdigit:]]+>, x, y\\)$", auto[2L]))
g <- accelerate(f)
stopifnot(identical(as.character(class(g)), "accelerate"), typeof(g) == "closure",
          is.function(g), !is.object(f), identical(body(f), quote(x + y)))
address <- function(f) deparse(accelerate:::closure_pointer(f))
expected <- function(f) c("function (x, y = 42)",
                          paste0(".accelerate(", address(f), ", x, y)"))
out <- display(g)
printed <- capture.output(result <- withVisible(print(g)))
stopifnot(identical(printed, out), !result$visible, identical(result$value, g))

# The session setting applies to the same closure on its next display.
options(accelerate.showPlan = TRUE)
verbose <- display(g)
stopifnot(identical(verbose, display(asS3(g))),
          identical(capture.output(print(g)), verbose),
          any(grepl("scalar_result", verbose, fixed = TRUE)))
options(accelerate.showPlan = FALSE)
stopifnot(identical(trimws(out), expected(g)),
          identical(display(g), out),
          identical(capture.output(print(g)), out),
          identical(formals(g), formals(f)), identical(environment(g), environment(f)),
          accelerate:::loop_stats(g)[[1L]]["kernels"] == 0,
          identical(g(1), 43), identical(g(1L, 2L), 3L),
          identical(display(g), out),
          accelerate:::loop_stats(g)[[1L]]["runs"] == 2)

copy <- unserialize(serialize(g, NULL))
stopifnot(!identical(address(copy), address(g)),
          identical(trimws(display(copy)), expected(copy)),
          identical(copy(1), 43))

# Function dispatch and tracing must continue to work on the displayed object.
stopifnot(methods::is(g, "function"), identical(methods::as(g, "function")(1), 43))
traced <- g
called <- FALSE
trace(traced, quote(called <<- TRUE), print = FALSE)
stopifnot(identical(traced(1), 43), called)
untrace(traced)
stopifnot(identical(traced, g), identical(display(traced), out))

# R quotes names, preserves defaults and leaves promises alone.
odd <- accelerate(function(`a b`, y = stop("unused"), ...) `a b` + 1)
stopifnot(identical(trimws(display(odd)),
                    c('function (`a b`, y = stop("unused"), ...)',
                      paste0(".accelerate(", address(odd), ", `a b`, y, ...)"))),
          identical(odd(3), 4))
zero <- accelerate(function() {
    s <- 0
    for (i in 1:3) s <- s + i
    s
})
stopifnot(identical(trimws(display(zero)),
                    c("function ()", paste0(".accelerate(", address(zero), ")"))),
          identical(zero(), 6))

# A single display covers multiple plans and function-valued defaults.
mixed <- function(x, fun) {
    y <- x + 1
    for (i in seq_along(x)) y[i] <- y[i] + x[i]
    fun(y)
}
formals(mixed)$fun <- g
fast <- accelerate(mixed)
stopifnot(length(accelerate:::loop_stats(fast)) == 2L,
          identical(trimws(display(fast)),
                    c(paste0("function (x, fun = ", address(g), ")"),
                      paste0(".accelerate(", address(fast), ", x, fun)"))),
          identical(formals(fast), formals(mixed)),
          identical(fast(c(1, 2)), mixed(c(1, 2))))

# The display class alone cannot qualify a callback for native execution.
each <- accelerate(function(x, fun) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- fun(x[i])
    y
})
twice <- function(z) z * 2
helper <- accelerate(twice)
counts <- function() accelerate:::loop_stats(each)[[1L]]
x <- c(1, 2, 3)
stopifnot(identical(each(x, helper), 2 * x), counts()["inlined"] == length(x))
custom <- accelerate(structure(twice, class = "custom"))
class(twice) <- class(helper)
stopifnot(identical(each(x, twice), 2 * x), inherits(custom, "custom"),
          identical(each(x, custom), 2 * x), counts()["runs"] == 1)
class(twice) <- iconv("caf\u00e9", from = "UTF-8", to = "latin1")
stopifnot(identical(each(x, twice), 2 * x),
          counts()["runs"] == 1)

plain <- function(x) sum(x)
stopifnot(identical(asS3(accelerate(plain)), plain), identical(accelerate(sum), sum))

# The original application class must still select its own S4 method.
methods::setOldClass("step")
methods::setGeneric("run_step", function(x) 0)
methods::setMethod("run_step", "step", function(x) x(2))
step <- structure(function(x) x + 1, class = "step")
step_fast <- accelerate(step)
stopifnot(identical(run_step(step_fast), 3), identical(run_step(step_fast), run_step(step)))

options(previous)
