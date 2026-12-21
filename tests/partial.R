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

# R handles the matrix operations and binds the residual. Subtraction
# and squaring each compile once and reuse their own code on the next call.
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
if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
    stopifnot(all(vapply(plans(g), `[[`, numeric(1), "simd_elements") == 2 * length(y)))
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

# A compact expression compiles once. Separate R assignments retain
# ordinary values even when only an external helper inspects the frame.
local({
    probe <- function() substitute(a, parent.frame())
    separate <- function(x) {
        a <- x + 1
        b <- a * a
        list(value = b, expr = probe())
    }
    input <- c(2, 3, 4)
    g <- check(separate, input, expected = c(1, 1))
    stopifnot(identical(g(input)$expr, c(3, 4, 5)))
    compact <- check(function(x) sum((x + 1)^2), input, expected = 1)
    if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
        stopifnot(plans(compact)[[1L]]["simd_elements"] == 2)
})

# Every right-hand side has its own plan, including after R supplies
# a value or when the expression is inside a branch or return().
check(function(x, beta, y) {
    fitted <- x %*% beta
    residual <- y - fitted
    residual * residual
}, x, 1 / seq_len(ncol(x)), y, expected = c(1, 1))
chain <- function(x, scale) {
    z <- rev(x)
    delta <- x - z
    scaled <- delta / scale
    return(scaled * scaled + delta)
}
for (input in list(1:6, matrix(as.double(1:6), 3L), numeric(), matrix(numeric(), 0, 3)))
    check(chain, input, 2, expected = c(1, 1, 1))
check(function(x) {
    centered <- x - mean(x)
    square <- centered * centered
    sum(square)
}, 1:8, expected = c(1, 1))
check(function(x) {
    scaled <- x * 2
    shifted <- scaled + 1
    z <- rev(shifted)
    delta <- z - shifted
    delta * delta
}, 1:8, expected = rep(1, 4))
check(function(x) {
    z <- rev(x)
    if (length(z) > 0L) {
        v <- z + 1
        v * v
    } else 0
}, 1:8, expected = c(1, 1, 1))

# Private parameters cannot shadow user inputs. A later independent input
# still comes from the caller, including on a failed guard.
collision <- function(x, lhs, rhs) {
    lhs.1 <- rev(x) + lhs
    rhs.1 <- lhs.1 * rhs
    rhs.1 + lhs.1
}
check(collision, 1:6, 2, 1:2, expected = c(1, 1, 1))
check(collision, 1:6, 2, c(NA_real_, 3), expected = c(1, 0, 0))
check(collision, 1:6, 2, setNames(1:6, letters[1:6]), expected = c(1, 0, 0))
for (f in list(function(x) { a <- x * 2; b <- a + 1 },
               function(x) { a <- rev(x) * 2; b <- a + 1 })) {
    g <- accelerate(f)
    for (v in list(1:5, c(1, NA_real_), c(a = 2, b = 3)))
        stopifnot(identical(withVisible(g(v)), withVisible(f(v))))
    stopifnot(identical(runs(g), c(1, 1)))
}

# An intermediate used beyond a chain must remain available in R.
check(function(x) {
    a <- x + 1
    b <- a * a
    sum(a, b)
}, 1:6, expected = c(1, 1))
local({
    observed <- NULL
    f <- function(x) {
        on.exit(observed <<- a)
        a <- x + 1
        a * a
    }
    g <- accelerate(f)
    stopifnot(identical(g(1:3), (1:3 + 1)^2), identical(observed, 1:3 + 1))
    install <- function() {
        makeActiveBinding("a", function(v) {
            if (missing(v)) observed else observed <<- v
        }, parent.frame())
    }
    f <- function(x) {
        install()
        a <- x + 2
        a * a
    }
    g <- accelerate(f)
    stopifnot(identical(g(1:3), (1:3 + 2)^2), identical(observed, 1:3 + 2),
              identical(runs(g), c(1, 0)))
})

# A helper can save its caller's environment. Reading a temporary later
# must use the original operands even if another binding was changed.
local({
    frame <- NULL
    calls <- 0L
    take <- function(x) {
        calls <<- calls + 1L
        frame <<- parent.frame()
        x
    }
    f <- function(x, y) {
        a <- take(x) + y
        b <- a * 2
        b * a
    }
    g <- accelerate(f)
    stopifnot(identical(g(1:4, 2), (1:4 + 2)^2 * 2), identical(runs(g), c(1, 1, 1)))
    frame$x <- 10
    stopifnot(identical(frame$a, 1:4 + 2))
    frame$a <- 0
    stopifnot(identical(frame$b, (1:4 + 2) * 2), calls == 1L)
})

# A failed shape check or a late numerical retry resumes from the saved
# operands. The first warning and the number of calls must match R.
local({
    events <- character()
    take <- function(label, value) {
        events <<- c(events, label)
        value
    }
    f <- function(x, y) {
        a <- take("left", x) + take("right", y)
        return(sqrt(a) * a)
    }
    g <- accelerate(f)
    observe <- function(fun, args) {
        events <<- character()
        warnings <- character()
        value <- withCallingHandlers(
            tryCatch(do.call(fun, args), error = conditionMessage),
            warning = function(w) {
                warnings <<- c(warnings, conditionMessage(w))
                invokeRestart("muffleWarning")
            })
        list(value, warnings, events)
    }
    for (args in list(list(1:3, 1:2), list(c(2, -5), 1), list(1:4, 1:2),
                      list(matrix(1:6, 2), matrix(1:6, 3)))) {
        stopifnot(identical(observe(g, args), observe(f, args), num.eq = FALSE))
    }
    stopifnot(identical(runs(g), c(2, 2)), plans(g)[[2L]]["retries"] == 1)
    events <- character()
    `+` <- function(x, y) 5
    stopifnot(identical(g(stop("skip"), stop("skip")), sqrt(5) * 5),
              length(events) == 0L)
})

# If an operand changes an operator, the first call keeps the primitive
# already resolved while later expressions see the new binding.
local({
    change <- function(x) {
        assign("+", function(x, y) 42, envir = parent.frame())
        x
    }
    f <- function(x) {
        a <- change(x) + 1
        b <- a + 2
        b * a
    }
    check(f, 1:5, expected = c(0, 0, 1))
})

# Once an expression has read an input, a later R call cannot change the
# value of that argument by rebinding its source in the caller.
local({
    source_value <- 1:3
    change <- function() source_value <<- 99
    f <- function(x) {
        a <- x + 1
        b <- a * a
        change()
        list(b, x)
    }
    g <- accelerate(f)
    stopifnot(identical(g(source_value), list((1:3 + 1)^2, 1:3)),
              identical(runs(g), c(1, 1)), identical(source_value, 99))

    # A skipped read must still see the changed value on its first use.
    source_value <- TRUE
    skipped <- accelerate(function(x, y) {
        a <- x + (FALSE && y)
        change()
        list(a, y)
    })
    input <- c(1, 2)
    stopifnot(identical(skipped(input, source_value), list(input, 99)),
              identical(runs(skipped), 1))
})

# R supplies the fitted values. Further input reads and arithmetic consume
# that buffer directly, including operands on either side of the product.
local({
    fit <- list(fitted.values = x %*% (1 / seq_len(ncol(x))))
    weight <- seq(0.5, 1.5, length.out = nrow(x))
    check(function(fit, y, weight) {
        ((y - fit$fitted.values) * weight + y) / weight
    }, fit, y, weight, expected = 1)
    check(function(x, y, beta, weight) {
        weighted <- (y - x %*% beta) * weight
        weighted * weighted
    }, x, y, 1 / seq_len(ncol(x)), weight, expected = c(1, 1))
    check(function(x, y, beta, weight) {
        weight * (y - x %*% beta)
    }, x, y, 1 / seq_len(ncol(x)), weight, expected = 1)
    check(function(y, w) (y - mean(y)) * (y + w), y, weight, expected = 1)
    check(function(y, w) rev(y) + (y * w), weight, weight, expected = 1)
    check(function(.operand, .operand.1, .operand.2) {
        .operand * (.operand.1 - rev(.operand.2)) + .operand.2
    }, weight, weight, weight, expected = 1)
})

# A leading argument keeps its original value. A later read of the same
# name must see any change made by the call that supplied an operand.
local({
    calls <- 0L
    change <- function() {
        calls <<- calls + 1L
        assign("w", 10, envir = parent.frame())
        1
    }
    f <- function(x, w) w * (x - change()) + w
    g <- accelerate(f)
    stopifnot(identical(g(1:5, 2), 2 * (1:5 - 1) + 10),
              identical(runs(g), 1), calls == 1L)
    # An effectful first promise can change the next operator lookup.
    scope <- environment()
    input <- function() {
        assign("-", function(x, y) 4, envir = scope)
        2
    }
    stopifnot(identical(g(1:5, input()), 10), calls == 1L)
})

# Only primitives already resolved before take() are fixed on fallback.
# The later '+' in the right operand sees the replacement.
local({
    take <- function(x) {
        assign("+", function(x, y) 3, envir = parent.frame())
        x
    }
    f <- function(x, w) (take(x) + 1) * (w + 1)
    check(f, as.double(1:4), 9, expected = 0)
})

# Shape and arithmetic retries must respect lazy reads and evaluate each
# external operand just once, even in a longer chain.
local({
    events <- character()
    take <- function(x) {
        events <<- c(events, "take")
        x
    }
    weight <- function() {
        events <<- c(events, "weight")
        2
    }
    f <- function(x, y, w) ((x - take(y)) * w + x) / w
    g <- accelerate(f)
    x <- matrix(1:6, 2, 3)
    y <- matrix(1:6, 3, 2)
    stopifnot(inherits(try(g(x, y, weight()), silent = TRUE), "try-error"),
              identical(events, "take"))
    events <- character()
    y <- x + 1
    y[3] <- NA_real_
    answer <- g(x, y, weight())
    stopifnot(identical(events, c("take", "weight")),
              identical(answer, ((x - y) * 2 + x) / 2))
    events <- character()
    stopifnot(identical(g(c(a = 2), 3, 2), c(a = 0)), identical(events, "take"))
})
