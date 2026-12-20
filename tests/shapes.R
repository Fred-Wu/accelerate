library(accelerate)

counts <- function(g) accelerate:::loop_stats(g)[[1L]]
native <- function(f, ...) {
    g <- accelerate(f)
    inputs <- list(...)
    actual <- do.call(g, inputs)
    stopifnot(identical(actual, do.call(f, inputs), num.eq = FALSE),
              counts(g)["runs"] == 1, counts(g)["retries"] == 0)
    invisible(g)
}

# One function accepts scalars, vectors and matrices. A contiguous traversal
# can reuse its code across different lengths, ranks and matrix dimensions.
affine <- function(x, scale, shift = 0.5) {
    scaled <- x * scale
    scaled + shift
}
g <- accelerate(affine)
x <- as.double(1:6)
m <- matrix(x, 2, 3)
before <- serialize(m, NULL)
for (input in list(2, x, m, matrix(x, 3, 2), matrix(1, 1, 1), numeric(),
                   matrix(numeric(), 0, 3), matrix(numeric(), 2, 0), x[1:3])) {
    stopifnot(identical(g(input, 2), affine(input, 2)))
}
stopifnot(counts(g)["kernels"] == 2, counts(g)["runs"] == 9,
          identical(before, serialize(m, NULL)))

# Scalars broadcast in either position. Vectors recycle down matrix columns.
combine <- function(x, y) x + y * 2
g <- accelerate(combine)
for (y in list(2, c(10, 20), c(10, 20, 30), x, m)) {
    stopifnot(identical(g(m, y), combine(m, y)),
              identical(g(y, m), combine(y, m)))
}
stopifnot(counts(g)["runs"] == 10, counts(g)["kernels"] == 5)
native(function(x, y, z) (x + y) * z, 1:2, 1:4, 1:8)
native(function(x) x / length(x), m)
native(function(x) x * nrow(x) + ncol(x), m)
native(function(x) nrow(x) * ncol(x), m)
native(function(x) length(x), numeric())
native(function(x) length(x), 2)
native(function(x) { x <- x + 1L; x * x }, matrix(1:6, 3))
native(function(x, y) { y <- y + 1; y * x }, m, 3)
native(function(x, flip) if (flip) -x else x, m, TRUE)
native(function(x) if (length(x) > 1L) x + 1 else x - 1, m)

# Scalar promotion and R's storage mode apply to every output element.
native(function(x) x * 2L + 1L, matrix(1:6, 2))
native(function(x) +x, c(TRUE, FALSE))
native(function(x) x / 2L, 1:6)
native(function(x) !x, matrix(c(TRUE, FALSE), 1))
native(function(x) x > 1 & x <= 5, m)
native(function(x) xor(x > 2, x < 4), m)
native(function(x) abs(x) %% 3L, -6:6)
native(function(x) x %/% 2L, -6:6)
native(function(x) sqrt(x ^ 2 + 1), m)
native(function(x) stats::pnorm(x, mean = 2, sd = 0.5), m)
native(function(x) is.na(x) | is.infinite(x), matrix(c(NA, NaN, Inf, -Inf, 2, 0), 2))
native(function(x) is.finite(x), c(1L, NA_integer_, 3L))
native(function(x) -x, c(0, -0, Inf, -Inf))

# R retains its conditions, attributes and reduction / short-circuit semantics.
observe <- function(f, inputs) {
    warnings <- character()
    result <- withCallingHandlers(
        tryCatch(do.call(f, inputs), error = function(e) list(error = conditionMessage(e))),
        warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
    list(result, warnings)
}
fallback <- function(f, ...) {
    inputs <- list(...)
    g <- accelerate(f)
    stopifnot(identical(observe(g, inputs), observe(f, inputs), num.eq = FALSE),
              counts(g)["runs"] == 0)
}
fallback(combine, m, matrix(x, 3, 2))
fallback(combine, m, 1:4)
fallback(combine, 1:2, 1:3)
fallback(combine, matrix(1), x)
fallback(function(a, b, c) (a + b) * c, 1:2, 1:3, 1:6)
fallback(function(x) x + 1, setNames(x, letters[1:6]))
fallback(function(x) x + 1, matrix(x, 2, dimnames = list(c("a", "b"), NULL)))
fallback(function(x) x + 1, array(x, c(1, 2, 3)))
fallback(function(x) x + 1, as.Date("2020-01-01") + 1:3)
fallback(function(x) x + 1L, c(1L, .Machine$integer.max))
fallback(function(x) x + 1, c(1, 2, NA, NaN))
fallback(function(x) x + 1L, c(1L, NA_integer_))
fallback(function(x) sqrt(x), matrix(c(1, 4, 9, -1), 2))
fallback(function(x) x + sqrt(-1), numeric())
fallback(function(x) if (x > 0) x else -x, x)
fallback(function(x) x > 1 && x < 5, x)
fallback(function(x) max(x, 0), m)
fallback(function(x) min(x, 0), m)
fallback(function(x) nrow(x), x)
fallback(function(x, tail) pnorm(x, lower.tail = tail), x, c(TRUE, FALSE))
fallback(function(x, y) if (y) x else 0, m, FALSE)

# Failing in a later element cannot publish any partially filled result.
root <- accelerate(function(x) sqrt(x))
bad <- matrix(c(4, 9, 16, -1), 2)
copy <- serialize(bad, NULL)
stopifnot(identical(root(m), sqrt(m)),
          identical(observe(root, list(bad)), observe(sqrt, list(bad))),
          identical(copy, serialize(bad, NULL)),
          identical(root(x), sqrt(x)), counts(root)["runs"] == 2,
          counts(root)["kernels"] == 1, counts(root)["retries"] == 1)
fallback(function(x, digits) round(x, digits), numeric(), numeric())

# Inline constructors run once, in the same order as in the original call.
add <- accelerate(function(x, y) x + y)
stopifnot(identical(add(matrix(1:6, 2), c(1, 2)), matrix(1:6, 2) + c(1, 2)),
          counts(add)["runs"] == 1)
local({
    log <- character()
    value <- function(label) {
        log <<- c(log, label)
        1:3
    }
    stopifnot(identical(add(y = value("y"), x = value("x")), c(2L, 4L, 6L)),
              identical(log, c("x", "y")))
    x <- c(2, 3)
    change <- function() {
        x <<- c(8, 9)
        c(1, 1)
    }
    stopifnot(identical(add(x, change()), c(3, 4)), identical(x, c(8, 9)))
})
first <- accelerate(function(x, y) x * 2)
skip <- accelerate(function(x, y) if (x) 1 else y)
stopifnot(identical(first(1:2, stop("unused")), c(2, 4)),
          identical(skip(TRUE, stop("unused")), 1))
local({
    f <- accelerate(function(x, y) x + y)
    `+` <- function(x, y) x
    stopifnot(identical(f(m, stop("unused")), m), counts(f)["runs"] == 0)
})

# R resolves an operator before evaluating its arguments. Argument code can
# alter the binding for subsequent calls without affecting the current one.
local({
    f <- accelerate(function(x) x + 1)
    result <- f({ `+` <- function(a, b) a - b; c(1, 2) })
    stopifnot(identical(result, c(2, 3)), identical(f(c(1, 2)), c(0, 1)))
})
local({
    f <- accelerate(function(x) {
        y <- unbound_local + x
        unbound_local <- 2
        y
    })
    warned <- FALSE
    result <- withCallingHandlers(try(f(matrix(1:5, 2)), silent = TRUE),
        warning = function(w) {
            warned <<- TRUE
            invokeRestart("muffleWarning")
        })
    stopifnot(inherits(result, "try-error"), !warned)
})
