library(accelerate)

# Check a compiled numerical loop, including the type of the last result.
# A callback driver can also report a successful run, but counts iterations.
native <- function(f, ...) {
    g <- accelerate(f)
    inputs <- list(...)
    actual <- do.call(g, inputs)
    expected <- do.call(f, inputs)
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(identical(actual, expected), !is.null(counts), counts["runs"] == 1,
              counts["retries"] == 0, !"iterations" %in% names(counts))
    invisible(g)
}

# Construct ordinary R calls with a fixed function name in the loop body.
mapped <- function(call) {
    f <- function(x) {
        out <- numeric(length(x))
        for (i in seq_along(x)) {
            value <- CALL
            out[i] <- value
        }
        list(out, value)
    }
    body(f) <- do.call(substitute, list(body(f), list(CALL = call)))
    f
}

x <- c(0.001, 0.1, 0.25, 0.5, 0.9, 0.99999)
for (op in c("abs", "sqrt", "floor", "ceiling", "sign", "trunc", "round",
             "signif", "exp", "expm1", "log", "log1p", "log2", "log10",
             "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh",
             "tanh", "asinh", "acosh", "atanh")) {
    native(mapped(call(op, quote(x[i]))), if (op == "acosh") x + 1 else x)
}
native(mapped(quote(abs(x[i]))), -3:3)
native(mapped(quote(base::abs(x[i]))), c(TRUE, FALSE))
native(mapped(quote(round(x[i], digits = 0))), c(-2.5, -1.5, 1.5, 2.5))
native(mapped(quote(signif(digits = 3, x = x[i]))), x)
native(mapped(quote(atan2(x = 0.5, y = x[i]))), x)
native(mapped(quote(x[i] ^ 1.5)), x)
for (op in c("%%", "%/%")) {
    for (divisor in c(3L, -3L)) {
        expr <- call(op, quote(x[i]), divisor)
        native(mapped(expr), -8:8)
        native(mapped(expr), c(-4.5, -0, 0, 0.5, 3.5, 7))
    }
    for (divisor in c(0.1, -0.2, -3.1)) {
        f <- mapped(call(op, quote(x[i]), divisor))
        values <- c(-1, -1e-100, -0, 0, 1e-100, 0.3, 0.5, 1)
        g <- native(f, values)
        stopifnot(identical(g(values), f(values), num.eq = FALSE))
    }
}
native(mapped(quote(max(x[i], 2L))), -3:3)
native(mapped(quote(base::min(0.25, x[i]))), x)
native(mapped(quote(xor(y = x[i] > 0, x = x[i] < 3))), -4:4)
for (expr in alist(is.na(x[i]), is.nan(x[i]), base::is.infinite(x[i]), is.finite(x[i]))) {
    for (v in list(c(-Inf, 1, NA_real_, NaN, 0, Inf), c(1L, NA_integer_), c(TRUE, NA)))
        native(mapped(expr), v)
}
for (v in list(c(1, NA_real_, NaN, Inf), c(1L, NA_integer_), c(TRUE, NA))) {
    native(function(x) {
        n <- 0L
        for (value in x) if (is.na(value)) n <- n + 1L
        list(n, value)
    }, v)
}
native(function(x) {
    total <- 0
    for (i in seq_along(x)) {
        if (!is.finite(x[i])) next
        total <- total + max(-1, min(x[i], 1))
    }
    total
}, c(NA_real_, Inf, 1, -5, 0.25, NaN))
native(mapped(quote(logb(x[i]))), x)
native(mapped(quote(log(x[i], base = 3))), x)
native(mapped(quote(logb(7, base = x[i]))), c(2, 2.5, 3, 10))
for (op in c("gamma", "lgamma", "digamma", "trigamma", "psigamma",
             "factorial", "lfactorial", "sinpi", "cospi", "tanpi")) {
    native(mapped(call(op, quote(x[i]))), x[x != 0.5])
}
native(mapped(quote(base::psigamma(x[i], deriv = 2L))), x)
for (op in c("choose", "lchoose", "beta", "lbeta")) {
    native(mapped(call(op, quote(x[i]), 2)), 2:7)
}
for (op in c("besselI", "besselJ", "besselK", "besselY")) {
    native(mapped(call(op, quote(x[i]), nu = 1.5)), x)
}
native(mapped(quote(besselI(x[i], 1, expon.scaled = TRUE))), x)
native(mapped(quote(besselK(x[i], 2, TRUE))), x)

# Tiny arguments keep the scalar routine's rounding, including signed zero.
# Byte-compiling the R wrapper must not change the result or force a retry.
local({
    old <- compiler::enableJIT(0L)
    on.exit(compiler::enableJIT(old))
    eps <- .Machine$double.eps
    z <- c(-0, 0, eps, -eps, sqrt(eps), -sqrt(eps), 0.0002, -1e-8)
    limits <- c(eps, sqrt(eps), sqrt(3 * eps), sqrt(1.5 * eps), sqrt(sqrt(12 * eps)))
    near <- c(limits * (1 - eps), limits, limits * (1 + eps))
    points <- c(-0, 0, near, -near)
    for (op in c("log1p", "expm1", "exp", "sin", "asin", "atan", "tan", "cos",
                 "sinh", "asinh", "tanh", "atanh")) {
        f <- mapped(call(op, quote(x[i])))
        g <- accelerate(f)
        actual <- g(z)
        expected <- f(z)[[1L]]
        stopifnot(all(abs(actual[[1L]] - expected) <= 2 * eps * abs(expected)),
                  identical(actual, compiler::cmpfun(g)(z), num.eq = FALSE))
        counts <- accelerate:::loop_stats(g)[[1L]]
        stopifnot(counts["runs"] == 2, counts["retries"] == 0,
                  !"iterations" %in% names(counts))

        # R's vector math primitives use different small-argument formulas.
        vector <- function(x) NULL
        body(vector) <- call(op, quote(x))
        for (input in list(points, matrix(points, 2L))) {
            compiled <- native(vector, input)
            stopifnot(identical(compiled(input), vector(input), num.eq = FALSE))
        }
    }
    native(function(x) log1p(x + 0) / x, rep(eps, 3L))
})

# Every density, probability and quantile, including R's alternative
# parameterizations. Use integer observations for discrete mass functions.
families <- list(
    norm = list(), lnorm = list(), unif = list(), logis = list(),
    cauchy = list(), weibull = list(shape = 1.5), exp = list(rate = 2),
    gamma = list(shape = 2.5, rate = 3), beta = list(shape1 = 2, shape2 = 3),
    chisq = list(df = 5), f = list(df1 = 4, df2 = 7), t = list(df = 5),
    pois = list(lambda = 2), binom = list(size = 6, prob = 0.4),
    nbinom = list(size = 3, prob = 0.6), geom = list(prob = 0.3),
    hyper = list(m = 6, n = 8, k = 5), wilcox = list(m = 3, n = 4),
    signrank = list(n = 4)
)
for (family in names(families)) {
    for (prefix in c("d", "p", "q")) {
        expr <- as.call(c(list(as.name(paste0(prefix, family)), quote(x[i])), families[[family]]))
        values <- if (prefix == "d" && family %in%
            c("pois", "binom", "nbinom", "geom", "hyper", "wilcox", "signrank")) 0:4 else x
        native(mapped(expr), values)
        if (family %in% c("beta", "chisq", "f", "t")) {
            expr$ncp <- 0.5
            native(mapped(expr), values)
        } else if (family == "nbinom") {
            expr$prob <- NULL
            expr$mu <- 1.5
            native(mapped(expr), values)
        } else if (family == "gamma") {
            expr$rate <- NULL
            expr$scale <- 2
            native(mapped(expr), values)
        }
    }
}
native(mapped(quote(ptukey(x[i], nmeans = 4, df = 11, nranges = 2))), x)
native(mapped(quote(qtukey(x[i], 5, 12, lower.tail = FALSE))), c(0.1, 0.4, 0.9))
# These functions use the original stats exports inside a compiled expression.
native(mapped(quote(pbirthday(x[i]))), 1:12)
native(mapped(quote(stats::qbirthday(prob = x[i]))), c(0.1, 0.5, 0.9))
native(mapped(quote(nextn(x[i], factors = c(2, 3)))), 3:12)
native(mapped(quote(stats::qsmirnov(x[i], sizes = c(3, 4)))), c(0.1, 0.5, 0.9))
native(function(x, sizes) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- 1 - psmirnov(x[i], sizes)
    y
}, c(0.1, 0.3, 0.7), c(3, 4))
native(mapped(quote(stats::pgamma(shape = 2, q = x[i], log.p = TRUE))), x)
native(mapped(quote(stats::dexp(x[i]))), x)
native(mapped(quote(qnbinom(x[i], 3, mu = 6, lower.tail = FALSE))), x)
native(mapped(quote(qchisq(x[i], 3, ncp = 0))), x)
native(mapped(quote(pt(x[i], 5, , FALSE, TRUE))), x)
native(mapped(quote(dbinom(x[i], 6, prob = 0.4, log = TRUE))), 0:4)
native(mapped(quote(pexp(x[i], rate = x[i] + 1, lower.tail = FALSE))), x)
native(mapped(quote(dgamma(x[i], 3, log = TRUE))), x)
native(mapped(quote(pgamma(x[i], 2, rate = 1 + x[i]) + log1p(x[i]^2))), x)
native(mapped(quote(stats::pnorm(x[i], lower.tail = FALSE))), x)
native(mapped(quote(qnorm(log(x[i]), mean = 2, sd = 0.8, log.p = TRUE))), x)
native(mapped(quote(stats::dnorm(log = TRUE, x[i], sd = 1.5))), x)
native(mapped(quote(pnorm(q = x[i], mean = 3, lower.tail = FALSE, log.p = TRUE))),
       c(-Inf, -2, 0, 2, Inf))
native(function(x, shift, scale, lower) {
    s <- 0
    for (v in x) {
        if (v < 0) next
        s <- s + pnorm(v, shift, scale, lower.tail = lower)
    }
    s
}, c(-1, x), 0.5, 2, FALSE)

# stats truncates numeric distribution options to C integers. Exercise
# literals, supplied flags and changing flags in a single compiled loop.
local({
    old <- options("accelerate.numeric.mode")
    on.exit(options(old))
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        native(function(x) pnorm(x, lower.tail = 0.5), 1)
        native(function(x) dnorm(x, log = -0.5), 1)
        for (flag in list(TRUE, FALSE, 0L, 1L))
            native(function(x, flag) pnorm(x, lower.tail = flag), x, flag)
        native(mapped(quote(pnorm(1, lower.tail = x[i]))), c(TRUE, FALSE))
        native(mapped(quote(dnorm(1, log = x[i] > 0))), c(-1, 1))
        native(function(x, flag) stats::pnorm(x, log.p = flag), x, 0.75)
        native(mapped(quote(pnorm(1, lower.tail = x[i], log.p = -x[i]))),
               c(-2.5, -1, -0.5, 0, 0.5, 1, 1.5, 2147483647.5))
        native(mapped(quote(qexp(0.25, lower.tail = x[i]))), c(0.5, -0.5, 1))
        native(mapped(quote(dbinom(1, 3, 0.4, log = x[i]))), c(-1.5, 0.5, 2))
    }
})

# A cached kernel must respect changed bindings, including active bindings.
local({
    f <- mapped(quote(pnorm(x[i])))
    environment(f) <- environment()
    g <- accelerate(f)
    stopifnot(identical(g(x), f(x)))
    pnorm <- function(q) q + 100
    stopifnot(identical(g(x), f(x)), accelerate:::loop_stats(g)[[1L]]["runs"] == 1)
    qualified <- mapped(quote(stats::pnorm(x[i])))
    environment(qualified) <- environment()
    native(qualified, x)
    rm(pnorm)
    calls <- 0L
    makeActiveBinding("pnorm", function() {
        calls <<- calls + 1L
        function(q) q + 3
    }, environment())
    stopifnot(identical(g(x)[[1L]], x + 3), calls == length(x))
})

# Invalid domains and missing observations must preserve R's warnings and
# retry with the original data, even after earlier iterations wrote results.
observe <- function(f, x) {
    force(x)
    messages <- character()
    ans <- withCallingHandlers(f(x), warning = function(w) {
        messages <<- c(messages, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    list(ans, messages)
}

# A one-ulp difference can cross the integer boundary of an Rmath flag.
# Compare results and warnings with ordinary and byte-compiled R, including
# a producer that would otherwise run in a separate vector kernel.
local({
    old <- options("accelerate.numeric.mode")
    on.exit(options(old))
    eps <- rep(.Machine$double.eps, 3L)
    computed <- function(call) {
        f <- function(x) {
            u <- log1p(x)
            y <- numeric(length(x))
            for (i in seq_along(x)) y[i] <- CALL
            y
        }
        body(f) <- do.call(substitute, list(body(f), list(CALL = call)))
        f
    }
    cases <- list(
        computed(quote(pnorm(1, lower.tail = u[i] / x[i]))),
        computed(quote(stats::dnorm(1, log = u[i] / x[i]))),
        computed(quote(qnorm(0.1, log.p = u[i] / x[i]))),
        computed(quote(stats::pnorm(1, , , u[i] / x[i]))),
        function(x) {
            flag <- log1p(x) / x
            alias <- flag
            pnorm(1, lower.tail = alias[1L])
        },
        function(x) {
            "flag" <- log1p(x) / x
            (stats::pnorm)(1, lower.tail = flag[1L])
        },
        function(x, flag = u[1L]) {
            u <- log1p(x) / x
            pnorm(1, lower.tail = flag)
        },
        function(x) {
            flag <- numeric(length(x))
            u <- log1p(x)
            for (i in seq_along(x)) flag[i] <- u[i] / x[i]
            for (i in seq_along(x)) x[i] <- pnorm(1, lower.tail = flag[i])
            x
        })
    check <- function(f, x) {
        expected <- observe(f, x)
        g <- accelerate(f)
        stopifnot(identical(observe(compiler::cmpfun(f), x), expected),
                  identical(observe(g, x), expected))
        accelerate:::loop_stats(g)
    }
    ran_natively <- function(counts, n = 2L) {
        stopifnot(length(counts) == n, all(vapply(counts, function(s)
            s["runs"] == 1 && s["retries"] == 0 && !"iterations" %in% names(s),
            logical(1))))
    }
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        counts <- lapply(cases, check, x = eps)
        ran_natively(counts[[1L]])
        ran_natively(counts[[2L]])
        # The invalid quantile returns to R once for its warnings.
        stopifnot(counts[[3L]][[1L]]["runs"] == 1,
                  counts[[3L]][[2L]]["retries"] == 1)
        native(function(x) pnorm(1, lower.tail = base::log1p(x) / x), eps[1L])
        native(mapped(quote(pnorm(1, lower.tail = base::log1p(x[i]) / x[i]))), eps)
    }
})

local({
    f <- function(flag) pnorm(1, lower.tail = flag)
    g <- accelerate(f)
    for (flag in c(2^31, -2^31, Inf, -Inf, NA_real_, NaN))
        stopifnot(identical(observe(g, flag), observe(f, flag)))
    stopifnot(identical(g(0.5), f(0.5)))
})
for (expr in alist(stats::pnorm(x[i], lower.tail = FALSE), pnorm(x[i], sd = -1),
                   qnorm(x[i]), log(x[i]), sqrt(x[i]), gamma(x[i]),
                   dpois(x[i], 2), choose(5, x[i]), dgamma(x[i], 3, rate = -1))) {
    f <- mapped(expr)
    g <- accelerate(f)
    values <- c(0.5, -1, 2, NA_real_)
    stopifnot(identical(observe(g, values), observe(f, values)),
              accelerate:::loop_stats(g)[[1L]]["retries"] == 1)
}

# A finite answer can carry an Rmath warning. Deliver it exactly once even
# when a missing value later in the input would also trigger a retry.
f <- mapped(quote(stats::dbinom(x[i], 4, 0.3)))
g <- accelerate(f)
values <- c(1, 0.5, NA_real_)
expected <- observe(f, values)
stopifnot(length(expected[[2L]]) == 1L, identical(observe(g, values), expected),
          accelerate:::loop_stats(g)[[1L]]["retries"] == 1)
stopifnot(identical(g(0:3), f(0:3)), accelerate:::loop_stats(g)[[1L]]["runs"] == 1)

# A warning must unwind through the generated frame even when R promotes
# it to an error. The same kernel must still work on the following call.
local({
    old <- options(warn = 2)
    on.exit(options(old))
    message_for <- function(fun) tryCatch(fun(c(1, 0.5)), error = conditionMessage)
    expected <- message_for(f)
    stopifnot(is.character(expected), identical(message_for(g), expected),
              identical(g(0:3), f(0:3)))
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(counts["retries"] == 2, counts["runs"] == 2)
})

# R owns the diagnostics when callers supply mutually exclusive parameters.
f <- mapped(quote(pgamma(x[i], 2, rate = 2, scale = 0.5)))
stopifnot(identical(observe(accelerate(f), x), observe(f, x)))
for (expr in alist(dgamma(x[i], 2, rate = 2, scale = 4),
                   pnbinom(x[i], 2, prob = 0.3, mu = 4), qnbinom(x[i], 2))) {
    f <- mapped(expr)
    message_for <- function(fun) tryCatch(fun(x), error = conditionMessage)
    expected <- message_for(f)
    stopifnot(is.character(expected), identical(message_for(accelerate(f)), expected))
}
