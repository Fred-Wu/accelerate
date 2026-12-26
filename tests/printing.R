library(accelerate)

# Both console auto-printing and explicit print() use the live closure's address.
f <- function(x, y = 42) x + y
auto <- capture.output(accelerate(f))
stopifnot(length(auto) == 2L, trimws(auto[1L]) == "function (x, y = 42)",
          grepl("^\\.accelerate\\(<pointer: (0[xX])?[[:xdigit:]]+>, x, y\\)$", auto[2L]))
g <- accelerate(f)
address <- function(f) deparse(accelerate:::closure_pointer(f))
expected <- function(f) c("function (x, y = 42)",
                          paste0(".accelerate(", address(f), ", x, y)"))
out <- capture.output(result <- withVisible(print(g)))
stopifnot(identical(trimws(out), expected(g)),
          identical(capture.output(g), out),
          identical(capture.output(print(g, FALSE)), out),
          !result$visible, identical(result$value, g),
          identical(formals(g), formals(f)), identical(environment(g), environment(f)),
          accelerate:::loop_stats(g)[[1L]]["kernels"] == 0,
          identical(g(1), 43), identical(g(1L, 2L), 3L),
          identical(capture.output(g), out),
          accelerate:::loop_stats(g)[[1L]]["runs"] == 2)

copy <- unserialize(serialize(g, NULL))
stopifnot(!identical(address(copy), address(g)),
          identical(trimws(capture.output(copy)), expected(copy)),
          identical(copy(1), 43))

# Function dispatch and tracing must continue to work on the displayed object.
stopifnot(methods::is(g, "function"), identical(methods::as(g, "function")(1), 43),
          identical(capture.output(methods::show(g)), out))
traced <- g
called <- FALSE
trace(traced, quote(called <<- TRUE), print = FALSE)
stopifnot(identical(traced(1), 43), called)
untrace(traced)
stopifnot(identical(traced, g), identical(capture.output(traced), out))

# R quotes names, preserves defaults and leaves promises alone.
odd <- accelerate(function(`a b`, y = stop("unused"), ...) `a b` + 1)
stopifnot(identical(trimws(capture.output(odd)),
                    c('function (`a b`, y = stop("unused"), ...)',
                      paste0(".accelerate(", address(odd), ", `a b`, y, ...)"))),
          identical(odd(3), 4))
zero <- accelerate(function() {
    s <- 0
    for (i in 1:3) s <- s + i
    s
})
stopifnot(identical(trimws(capture.output(zero)),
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
          identical(trimws(capture.output(fast)),
                    c(paste0("function (x, fun = ", address(g), ")"),
                      paste0(".accelerate(", address(fast), ", x, fun)"))),
          identical(formals(fast), formals(mixed)),
          identical(fast(c(1, 2)), mixed(c(1, 2))))

# The print class alone cannot qualify a callback for native execution.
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
stopifnot(identical(accelerate(plain), plain), identical(accelerate(sum), sum))
