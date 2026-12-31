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

set.seed(123)
x <- cbind(1, matrix(rnorm(256), 64, 4))
y <- x %*% (1 / seq_len(ncol(x))) + rnorm(nrow(x))

# Cheap branches and arithmetic on individual cells need no independent
# plans. Only the loop reads its data on the path that reaches it.
local({
    normalize <- function(z, enabled, limit) {
        if (!length(z)) return(z)
        if (!enabled) return(z)
        if (abs(z[1L, 1L]) <= limit) return(z)
        scale <- 1 / z[1L, 1L]
        for (i in seq_along(z)) z[i] <- scale * z[i]
        z
    }
    z <- structure(as.double(1:12), dim = c(rows = 3L, cols = 4L))
    g <- check(normalize, z, TRUE, 0, expected = 1)
    empty <- matrix(numeric(), 0L, 3L)
    stopifnot(identical(g(empty, stop("unused"), stop("unused")), empty),
              identical(g(z, FALSE, stop("unused")), z),
              identical(g(z, TRUE, 1), z), identical(runs(g), 1))
    for (bad in list(NA, logical(), c(TRUE, FALSE)))
        stopifnot(inherits(try(g(z, bad, 0), silent = TRUE), "try-error"))
    `<=` <- function(x, y) TRUE
    masked <- accelerate(function(z, limit) {
        if (z[1L, 1L] <= limit) return(z)
        for (i in seq_along(z)) z[i] <- 0
        z
    })
    stopifnot(identical(masked(z, stop("unused")), z), identical(runs(masked), 0))
})
# Combine R matrix operations with compiled arithmetic.
residuals_sq <- function(x, y) {
    a <- crossprod(x)
    b <- crossprod(x, y)
    beta <- solve(a, b)
    residual <- y - x %*% beta
    residual * residual
}
g <- accelerate(residuals_sq)
stopifnot(identical(g(x, y), residuals_sq(x, y)), any(runs(g) > 0))
check(function(x, y) {
    prediction <- x %*% solve(crossprod(x), crossprod(x, y))
    squared <- (y - prediction)^2
    sum(squared)
}, x, y, expected = 1)
check(function(x) {
    first <- x[, 1L]
    2 * first
}, x, expected = 1)

# A dimension query or empty loop can leave NULL for a later plan.
# A skipped assignment still leaves its incoming argument unsupported.
local({
    measure <- function(x) {
        n <- nrow(x)
        y <- n + 1
        list(y)
    }
    counter <- function(x, i, run) {
        if (run) for (i in seq_along(x)) y <- 1
        i + 1
    }
    g <- accelerate(counter)
    rows <- accelerate(function(x) nrow(x))
    wrapped <- function(x) { n <- rows(x); y <- n + 1; list(y) }
    grouped <- function(x) { n <- (nrow(x)); y <- n + 1; list(y) }
    stopifnot(identical(accelerate(measure)(1:3), measure(1:3)),
              identical(accelerate(wrapped)(1:3), wrapped(1:3)),
              identical(accelerate(grouped)(1:3), grouped(1:3)),
              identical(g(integer(), 3L, TRUE), counter(integer(), 3L, TRUE)),
              startsWith(tryCatch(g(integer(), NULL, FALSE), error = conditionMessage),
                         "Unsupported numerical input: NULL"))
})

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

# Leave mixed expressions, captured syntax and non-local exits intact.
for (f in list(
    function(x, y, fun) fun(x) + fun(y),
    function(x, fun) sqrt(fun(x)),
    function(x) sum(x + 1),
    function(x, fun) fun(x * 2),
    function(x) quote(x + 1),
    function(x) FALSE && rev(x) > 1,
    function(x) sum(return(x * 2)) + 1,
    function(x) sqrt(x = rev(x) * 2),
    function(x) (sqrt(rev(x)) + 2) * 3
)) stopifnot(identical(accelerate(f), f))

copy <- unserialize(serialize(accelerate(residuals_sq), NULL))
stopifnot(identical(copy(x, y), residuals_sq(x, y)))

# Validate each numerical operand, including an intermediate produced in R.
local({
    f <- function(x, offset) {
        result <- x + offset
        list(result, offset)
    }
    g <- check(f, 1:4, 3, expected = 1)
    table <- data.frame(a = 1:4)
    reject <- function(expr) {
        message <- tryCatch({ force(expr); "" }, error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported numerical input: "))
    }
    reject(g(table, 3))
    reject(g(3, table))
    stopifnot(identical(runs(g), 1),
              identical(g(1:4, 3), f(1:4, 3)), identical(runs(g), 2),
              plans(g)[[1L]]["kernels"] == 1)
    check(function(data) {
        x <- data$a
        x * 2
    }, table, expected = 1)
    for (f in list(function(i) {
        value <- mean(x[i])
        (value + 1) * 2
    }, function(i) {
        value <- stats::median(x[i])
        (value + 1) * 2
    })) {
        x <- 1:10
        g <- check(f, 1:10, expected = 1)
        x <- as.difftime(1:10, units = "mins")
        reject(g(1:10))
        x <- as.Date("2020-01-01") + 1:10
        reject(g(1:10))
        stopifnot(identical(runs(g), 1))
    }
})

# A named result can stay in R while a later expression on plain
# storage uses its own compiled plan.
local({
    check(function(x) {
        a <- x + 1
        plain <- unname(a)
        plain * 2
    }, c(a = 1, b = 2), expected = c(0, 1))
})
