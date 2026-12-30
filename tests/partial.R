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

# Mixed expressions retain R's order, warnings and lazy evaluation.
local({
    events <- character()
    take <- function(label, x) {
        events <<- c(events, label)
        x
    }
    f <- function(x, y) take("left", x) + take("right", y)
    g <- accelerate(f)
    stopifnot(identical(g(1:4, 1:2), 1:4 + 1:2),
              identical(events, c("left", "right")))
    events <- character()
    warnings <- character()
    answer <- withCallingHandlers(g(1:3, 1:2), warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    stopifnot(identical(answer, suppressWarnings(1:3 + 1:2)), length(warnings) == 1,
              identical(events, c("left", "right")))
    events <- character()
    roots <- accelerate(function(x) sqrt(take("root", x)))
    stopifnot(identical(suppressWarnings(roots(c(4, -1))), c(2, NaN)),
              identical(events, "root"))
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
    stopifnot(identical(accelerate(f)(x), f(x)))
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
    stopifnot(identical(g(stop("unused")), quote(x + 1)))
})

# Calls that capture syntax, skipped branches and non-local exits stay in R.
capture <- function(x) substitute(x)
stopifnot(identical(accelerate(function(x) capture(x * 2))(stop("unused")), quote(x * 2)),
          identical(accelerate(function(x) quote(x + 1))(stop("unused")), quote(x + 1)),
          identical(accelerate(function(x) FALSE && rev(x) > 1)(stop("unused")), FALSE),
          identical(accelerate(function(x) sum(return(x * 2)) + 1)(1:3), (1:3) * 2))
copy <- unserialize(serialize(accelerate(residuals_sq), NULL))
stopifnot(identical(copy(x, y), residuals_sq(x, y)))

# An input class can change between calls. Methods see the original
# argument expressions and the frame that owns the local assignment.
local({
    `+.partial_value` <- function(e1, e2) {
        frame <- parent.frame()
        frame$offset <- frame$offset + 1
        list(substitute(e1), substitute(e2), e2 + frame$offset, sys.call())
    }
    f <- function(x) {
        offset <- 3
        result <- x + 3
        list(result, offset)
    }
    g <- accelerate(f)
    value <- structure(1, class = "partial_value")
    stopifnot(identical(g(1:4), f(1:4)), identical(g(value), f(value)),
              identical(g(structure(1, class = "partial_value")), f(value)),
              identical(g(1:4), f(1:4)), identical(runs(g), 2))
    nested <- function(x, y) {
        offset <- 1
        x + sum(y * 2)
    }
    stopifnot(identical(accelerate(nested)(value, 1:3), nested(value, 1:3)))
    literal <- function(x) x
    body(literal) <- substitute({
        offset <- 1
        LEFT + sum(x * 2)
    }, list(LEFT = value))
    stopifnot(identical(accelerate(literal)(2), literal(2)))
    obj <- structure(2, delta = value)
    attr_call <- function(x) {
        offset <- 1
        attr(x, "delta") + sum(x * 2)
    }
    stopifnot(identical(accelerate(attr_call)(obj), attr_call(obj)))
    reads <- 0L
    makeActiveBinding("delta", function() {
        reads <<- reads + 1L
        value
    }, environment())
    inherited <- function(x) {
        offset <- 1
        delta + sum(x * 2)
    }
    stopifnot(identical(accelerate(inherited)(2), inherited(2)), reads == 2L)
    mean.numeric <- function(x, ...) value
    generic <- function(x) {
        offset <- 1
        mean(x) + sum(x * 2)
    }
    stopifnot(identical(accelerate(generic)(2), generic(2)))
    rm(mean.numeric)
    mean.NULL <- function(x, ...) value
    empty <- function(x) {
        offset <- 1
        mean(NULL) + x
    }
    stopifnot(identical(accelerate(empty)(2), empty(2)))
    constructed <- function(x) {
        offset <- 1
        mean(x) + 2
    }
    stopifnot(identical(accelerate(constructed)(c()), constructed(c())))
})

# A package function can pick up an unregistered global S3 method after
# its arithmetic plans were prepared. Preserve the original call for Ops.
local({
    f <- function(x) (mean(x) + 1) * 2
    environment(f) <- asNamespace("stats")
    g <- accelerate(f)
    assign("mean.numeric", function(x, ...) structure(1, class = "partial_global"), globalenv())
    assign("*.partial_global", function(e1, e2) substitute(e1), globalenv())
    on.exit(rm(list = c("mean.numeric", "*.partial_global"), envir = globalenv()))
    stopifnot(identical(g(1), f(1)))
})

# An arbitrary R call can produce a classed result after another call
# has already run. A retry must preserve both promises without replay.
local({
    events <- character()
    take <- function(id, value) {
        events <<- c(events, id)
        value
    }
    `+.partial_result` <- function(e1, e2) {
        list(substitute(e1), substitute(e2), e1, e2, parent.frame()$offset, sys.call())
    }
    object <- function(x) structure(x, class = "partial_result")
    f <- function(x) {
        offset <- 3
        take("left", x) + take("right", object(x))
    }
    expected <- f(2)
    events <- character()
    g <- accelerate(f)
    stopifnot(identical(g(2), expected), identical(events, c("left", "right")))
    for (fn in list(function(x) object(x) + sum(x * 2), function(x) x + object(x)))
        stopifnot(identical(accelerate(fn)(2), fn(2)))
    rm(`+.partial_result`)
    `*.partial_result` <- function(e1, e2) substitute(e1)
    nested <- function(x) (object(x) + 2L) * x
    stopifnot(identical(accelerate(nested)(2), nested(2)))
})

# A helper may change a later operand's class. Keep the original
# expression available for a method on either the inner or outer call.
local({
    `*.partial_changed` <- function(e1, e2) substitute(e1)
    change <- function() {
        assign("x", structure(4, class = "partial_changed"), envir = parent.frame())
        3
    }
    nested <- function(x) (change() + x) * 2
    stopifnot(identical(accelerate(nested)(1), nested(1)))
    y <- 2
    makeActiveBinding("trigger", function(value) {
        y <<- structure(value, class = "partial_changed")
    }, environment())
    write <- function() {
        trigger <<- 4
        3
    }
    active <- function(x) (write() + y) * x
    expected <- active(2)
    y <- 2
    stopifnot(identical(accelerate(active)(2), expected))
    `+.partial_changed` <- function(e1, e2) sys.call()
    direct <- function(x) change() + x
    stopifnot(identical(accelerate(direct)(1), direct(1)))
})

# A generic can acquire a registered method after the plan is cached.
local({
    `*.partial_method` <- function(e1, e2) substitute(e1)
    mean.environment <- function(x, ...) structure(4, class = "partial_method")
    f <- function(x) (mean(x) + 1) * 2
    g <- accelerate(f)
    mid <- function(x) (stats::median(x) + 1) * 2
    h <- accelerate(mid)
    stopifnot(identical(g(1:10), f(1:10)), identical(g(new.env()), f(new.env())))
    table <- get(".__S3MethodsTable__.", .BaseNamespaceEnv)
    previous <- table$mean.integer
    on.exit(if (is.null(previous)) rm("mean.integer", envir = table) else
        registerS3method("mean", "integer", previous, envir = .BaseNamespaceEnv))
    registerS3method("mean", "integer", mean.environment, envir = .BaseNamespaceEnv)
    stopifnot(identical(g(1:10), f(1:10)), identical(h(1:10), mid(1:10)))
})

# A warning can run R code between arguments, after the input checks.
local({
    y <- 2
    `+.partial_warning` <- function(e1, e2) list(substitute(e1), sys.call())
    run <- function(fn) {
        y <<- 2
        withCallingHandlers(fn(-1), warning = function(w) {
            y <<- structure(2, class = "partial_warning")
            invokeRestart("muffleWarning")
        })
    }
    f <- function(x) sum(sqrt(x)) + y
    g <- accelerate(f)
    stopifnot(identical(run(f), run(g)))
})

# Mixed expressions retain the original call in warnings and errors.
local({
    observe <- function(expr) {
        messages <- list()
        value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
            messages[[length(messages) + 1L]] <<- w
            invokeRestart("muffleWarning")
        }), error = identity)
        list(value, messages)
    }
    for (f in list(function(x) sqrt(x = rev(x) * 2), function(x) (sqrt(rev(x)) + 2) * 3)) {
        g <- accelerate(f)
        x <- c(-9876.5, 123, 457)
        stopifnot(identical(observe(g(x)), observe(f(x))),
                  identical(observe(g("private")), observe(f("private"))))
    }
})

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

# A named result can stay in R while a later expression on plain
# storage uses its own compiled plan.
local({
    check(function(x) {
        a <- x + 1
        plain <- unname(a)
        plain * 2
    }, c(a = 1, b = 2), expected = c(0, 1))
})

# The R interpreter and byte compiler can differ on scalar math. When
# automatic byte compilation is disabled R retains its own evaluation mode.
local({
    old <- compiler::enableJIT(0L)
    on.exit(compiler::enableJIT(old))
    f <- function(x) {
        out <- list()
        for (i in seq_along(x)) out[[i]] <- 1 / sin(x[i])
        out
    }
    apply <- function(x, fun) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- fun(1 / sin(x[i]))
        out
    }
    fast <- accelerate(apply)
    compiled <- compiler::cmpfun(apply)
    preserved <- accelerate(compiled)
    stopifnot(identical(accelerate(f)(-0), f(-0)),
              identical(fast(-0, identity), apply(-0, identity)),
              identical(compiler::cmpfun(fast)(-0, identity), compiled(-0, identity)),
              identical(preserved(-0, identity), compiled(-0, identity)),
              accelerate:::loop_stats(preserved)[[1L]]["runs"] == 0)

    # An independent numerical statement still runs natively alongside
    # the byte-compiled R loop.
    mixed <- compiler::cmpfun(function(x) {
        z <- x * 2
        out <- list()
        for (i in seq_along(x)) out[[i]] <- 1 / sin(x[i])
        list(z, out)
    })
    fast <- accelerate(mixed)
    x <- c(-0, 0, 0.25)
    stopifnot(identical(fast(x), mixed(x), num.eq = FALSE),
              accelerate:::loop_stats(fast)[[1L]]["runs"] == 1)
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
              calls == 1L)
    # An effectful first promise can change the next operator lookup.
    scope <- environment()
    input <- function() {
        assign("-", function(x, y) 4, envir = scope)
        2
    }
    stopifnot(identical(g(1:5, input()), 10), calls == 1L)
})

# R resolves the first primitive before take().
# The later '+' in the right operand sees the replacement.
local({
    take <- function(x) {
        assign("+", function(x, y) 3, envir = parent.frame())
        x
    }
    f <- function(x, w) (take(x) + 1) * (w + 1)
    stopifnot(identical(accelerate(f)(as.double(1:4), 9), f(as.double(1:4), 9)))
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
