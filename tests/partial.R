library(accelerate)

plans <- function(g) accelerate:::loop_stats(g)
runs <- function(g) unname(vapply(plans(g), `[[`, numeric(1), "runs"))
check <- function(f, ..., expected) {
    inputs <- list(...)
    g <- accelerate(f)
    answer <- do.call(g, inputs)
    stopifnot(identical(answer, do.call(f, inputs), num.eq = FALSE),
              identical(runs(g), expected))
    invisible(g)
}

# Matrix algebra and summaries are ordinary R operations. There is no
# native execution to report when these are the only operations.
set.seed(123)
x <- cbind(1, matrix(rnorm(256), 64, 4))
y <- x %*% (1 / seq_len(ncol(x))) + rnorm(nrow(x))
product <- function(x, y) {
    xt <- t(x)
    (xt %*% x) %*% (xt %*% y)
}
equation <- function(x, y) solve(crossprod(x), crossprod(x, y))
for (f in list(product, equation)) {
    g <- check(f, x, y, expected = numeric())
    stopifnot(identical(body(f), body(g)))
}
for (f in list(function(x) t(x), function(x) tcrossprod(x), function(x) rowSums(x),
               function(x) colMeans(x), function(x) sum(x), function(x) mean(x))) {
    stopifnot(identical(body(accelerate(f)), body(f)))
}

# The product, cross-products and solve keep their dispatch. Both the
# subtraction using a product and the following assignment run natively.
residuals_sq <- function(x, y) {
    a <- crossprod(x)
    b <- crossprod(x, y)
    beta <- solve(a, b)
    residual <- y - x %*% beta
    residual * residual
}
g <- check(residuals_sq, x, y, expected = c(1, 1))
stopifnot(identical(g(x, y), residuals_sq(x, y)), identical(runs(g), c(2, 2)),
          all(vapply(plans(g), `[[`, numeric(1), "kernels") == 1))
check(function(x, y) sum((y - x %*% solve(crossprod(x), crossprod(x, y)))^2),
      x, y, expected = 1)
check(function(x) crossprod(x + 1, x * 2), x, expected = c(1, 1))
check(function(x) sum((x - mean(x))^2), x, expected = 1)
check(function(x) sqrt((rev(x) + 1)^2 + 2), 1:10, expected = 1)
check(function(x) stats::median(x) + 1, 1:10, expected = 1)
check(function(x) sqrt(sum((x + 1) * 2)), x, expected = c(1, 1))

# Local assignments and method dispatch stay in R. An R operation between
# compiled statements can inspect or change its calling frame.
local({
    calls <- 0L
    inspect <- function(z) {
        calls <<- calls + 1L
        frame <- parent.frame()
        stopifnot(identical(substitute(z), quote(a)), identical(frame$a, z))
        frame$extra <- 3
        rev(z)
    }
    mixed <- function(x) {
        a <- x * 2 + 1
        b <- inspect(a)
        b + extra * 2
    }
    g <- accelerate(mixed)
    stopifnot(identical(g(1:10), rev((1:10) * 2 + 1) + 6),
              calls == 1L, identical(runs(g), c(1, 1)))
})
check(function(x, fun) {
    z <- x + 1
    b <- fun(z)
    b * 2
}, x, t, expected = c(1, 1))
check(function(x, fun) {
    z <- x + 1
    if (fun(z)) return(z * 2)
    z - 1
}, x, function(z) TRUE, expected = c(1, 1, 0))
check(function(x) {
    z <- rev(x)
    out <- numeric(length(z))
    for (i in seq_along(z)) out[i] <- z[i] + 1
    out * 3
}, as.double(1:9), expected = c(1, 1))

# Each operand is evaluated once in R's order. A failed shape or numerical
# guard can only retry the arithmetic on the values already produced.
local({
    events <- character()
    take <- function(label, x) {
        events <<- c(events, label)
        x
    }
    f <- function(x, y) take("left", x) + take("right", y)
    g <- accelerate(f)
    stopifnot(identical(g(1:4, 1:2), 1:4 + 1:2),
              identical(events, c("left", "right")), identical(runs(g), 1))
    events <- character()
    warnings <- character()
    answer <- withCallingHandlers(g(1:3, 1:2), warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    stopifnot(identical(answer, suppressWarnings(1:3 + 1:2)), length(warnings) == 1,
              identical(events, c("left", "right")), identical(runs(g), 1))
    events <- character()
    roots <- accelerate(function(x) sqrt(take("root", x)))
    stopifnot(identical(suppressWarnings(roots(c(4, -1))), c(2, NaN)),
              identical(events, "root"), plans(roots)[[1L]]["retries"] == 1)
    events <- character()
    stopifnot(inherits(try(g(stop("error"), stop("unused")), silent = TRUE), "try-error"),
              identical(events, "left"))
})
local({
    x <- 1:4
    change <- function() {
        assign("x", 10:13, envir = parent.frame())
        2
    }
    f <- function(x) x + change()
    check(f, x, expected = 1)
})
local({
    g <- accelerate(function(x) rev(x) + sqrt(x * 2))
    stopifnot(identical(g(1:4), rev(1:4) + sqrt(1:4 * 2)))
    `+` <- function(a, b) substitute(b)
    stopifnot(identical(g(stop("unused")), quote(sqrt(x * 2))))
})
local({
    g <- accelerate(function(x) sum(x + 1))
    sum <- function(x) substitute(x)
    stopifnot(identical(g(stop("unused")), quote(x + 1)), identical(runs(g), 0))
})

# Calls that capture syntax, skipped branches and non-local exits stay in R.
capture <- function(x) substitute(x)
stopifnot(identical(accelerate(function(x) capture(x * 2))(stop("unused")), quote(x * 2)),
          identical(accelerate(function(x) quote(x + 1))(stop("unused")), quote(x + 1)),
          identical(accelerate(function(x) FALSE && rev(x) > 1)(stop("unused")), FALSE),
          identical(accelerate(function(x) sum(return(x * 2)) + 1)(1:3), (1:3) * 2))
copy <- unserialize(serialize(accelerate(residuals_sq), NULL))
stopifnot(identical(copy(x, y), residuals_sq(x, y)))

# Operator lookup precedes argument evaluation. A later mask cannot
# affect a retry on a named or missing value.
local({
    f <- function(x) {
        change <- function(z) {
            assign("+", function(a, b) 0, envir = parent.frame())
            z
        }
        change(x) + 1
    }
    g <- accelerate(f)
    for (input in list(NA_real_, c(a = 1), 2))
        stopifnot(identical(g(input), f(input)))
})

# Explicit qualification bypasses a mask. A named result can stay in R
# while a later expression on plain storage uses its own compiled plan.
local({
    sum <- function(x) stop("masked")
    check(function(x) base::sum((x - mean(x))^2), x, expected = 1)
    check(function(x) base::sqrt(rev(x) + 1), 1:5, expected = 1)
    check(function(x) {
        a <- x + 1
        plain <- unname(a)
        plain * 2
    }, c(a = 1, b = 2), expected = c(0, 1))
})
