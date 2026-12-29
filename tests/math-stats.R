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
    tail <- function(z) pnorm(1, 0, 1, z)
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
    # The separate multiplication rounds to one. Contracting the sum
    # rounds down to its predecessor on machines with fused arithmetic.
    values <- c(1 + 2^-27, 1 - 2^-27, -2^-54)
    staged <- function(a, b, c) {
        raw <- a * b + c
        flags <- raw
        y <- numeric(length(a))
        for (i in seq_along(a)) y[i] <- pnorm(1, lower.tail = flags[i])
        y
    }
    stored <- function(a, b, c) {
        flags <- numeric(length(a))
        for (i in seq_along(a)) flags[i] <- a[i] * b[i] + c[i]
        y <- numeric(length(a))
        for (i in seq_along(a)) y[i] <- pnorm(1, lower.tail = flags[i])
        y
    }
    skipped <- function(a, b, c) {
        test <- a * b + c
        flags <- numeric(length(a))
        for (i in seq_along(a)) {
            if (test[i] < 1) next
            flags[i] <- 1
        }
        pnorm(1, lower.tail = flags[1L])
    }
    stopped <- function(a, b, c) {
        for (i in seq_along(a))
            if (a[i] * b[i] + c[i] < 1) break
        pnorm(1, lower.tail = i - 1)
    }
    bounded <- function(a, b, c) {
        n <- 2 * (a * b + c)
        for (i in seq_len(n)) last <- i
        pnorm(1, lower.tail = i - 1)
    }
    conditional <- function(a, b, c) {
        test <- a * b + c
        i <- 0L
        if (test >= 1) for (i in seq_along(a)) last <- i
        pnorm(1, lower.tail = i)
    }
    guarded <- function(a, b, c) {
        flag <- 0
        for (i in seq_along(a))
            if (a[i] * b[i] + c[i] >= 1) flag <- sum(a[i])
        pnorm(1, lower.tail = flag)
    }
    branch <- function(a, b, c) {
        flag <- 0
        if (a * b + c >= 1) "flag" <- 1
        pnorm(1, lower.tail = flag)
    }
    forwarded <- function(a, b, c, ...) {
        flags <- a * b + c
        pnorm(1, lower.tail = flags[1L], ...)
    }
    aliased <- function(a, b, c) {
        cdf <- stats::pnorm
        flags <- a * b + c
        cdf(1, lower.tail = flags[1L])
    }
    positional <- function(a, b, c, cdf = stats::pnorm) {
        flags <- a * b + c
        cdf(1, 0, 1, flags[1L])
    }
    reduced <- function(x) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        pnorm(1, lower.tail = s - 1)
    }
    through <- function(x, fun) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- fun(x[1L] * x[2L] + x[3L])
        out
    }
    mapped_tail <- accelerate(through)
    helpers <- list(tail, accelerate(tail))
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        counts <- lapply(cases, check, x = eps)
        ran_natively(counts[[1L]])
        ran_natively(counts[[2L]])
        # The invalid quantile returns to R once for its warnings.
        stopifnot(counts[[3L]][[1L]]["runs"] == 1,
                  counts[[3L]][[2L]]["retries"] == 1)
        check(function(x) pnorm(1, lower.tail = x[1L] * x[2L] + x[3L]), values)
        native(function(x) pnorm(1, lower.tail = base::log1p(x) / x), eps[1L])
        native(mapped(quote(pnorm(1, lower.tail = base::log1p(x[i]) / x[i]))), eps)
        scalar <- function(a, b, c) pnorm(1, lower.tail = a * b + c)
        do.call(native, c(list(scalar), as.list(values)))
        g <- do.call(native, c(list(bounded), as.list(values)))
        ran_natively(accelerate:::loop_stats(g), 3L)
        do.call(native, c(list(conditional), as.list(values)))
        do.call(native, c(list(branch), as.list(values)))
        native(guarded, c(0, values[1L], 0), rep(values[2L], 3L), rep(values[3L], 3L))
        for (f in list(forwarded, aliased, positional))
            do.call(native, c(list(f), lapply(values, rep, 3L)))
        native(mapped(quote(psmirnov(0.5, c(3, 4),
            lower.tail = x[1L] * x[2L] + x[3L] >= 1))), values)
        for (f in list(staged, stored, skipped, stopped)) {
            for (args in list(lapply(values, rep, 17L), lapply(values, matrix, 3L, 5L))) {
                g <- do.call(native, c(list(f), args))
                ran_natively(accelerate:::loop_stats(g))
            }
        }
        ran_natively(check(reduced, c(1e16, 1, -1e16, 1, numeric(13L))))
        for (fun in helpers)
            stopifnot(identical(mapped_tail(values, fun), through(values, fun)))
        out <- numeric(length(values))
        accelerate(for (i in seq_along(values))
            out[i] <- pnorm(1, lower.tail = values[1L] * values[2L] + values[3L]))
        stopifnot(identical(out, through(values, tail)))
    }
})

# An intervening R call can hide either end of a flag dependency. The
# producer must continue to run natively, including on cached invocations.
local({
    old <- options("accelerate.numeric.mode")
    on.exit(options(old))
    a <- 2 * (1 + 2^-27)
    b <- 1 - 2^-27
    check <- function(f, ..., plans = 1L) {
        values <- list(...)
        expected <- do.call(f, values)
        stopifnot(identical(do.call(compiler::cmpfun(f), values), expected))
        g <- accelerate(f)
        for (mode in c("strict", "ordered", "relaxed")) {
            options(accelerate.numeric.mode = mode)
            stopifnot(identical(do.call(g, values), expected))
        }
        counts <- accelerate:::loop_stats(g)
        stopifnot(length(counts) == plans, all(vapply(counts, function(s)
            s["runs"] == 3 && s["retries"] == 0 && !"iterations" %in% names(s),
            logical(1))))
    }
    check(function(a, b) {
        z <- a * b - 1
        read_flag <- function() z
        flag <- read_flag()
        pnorm(1, lower.tail = flag)
    }, a, b, plans = 2L)
    check(function(a, b) {
        z <- a * b - 1
        assign("flag", z)
        pnorm(1, lower.tail = flag)
    }, a, b, plans = 2L)
    # Neither the consumer nor the binding it reads appears in the kernel.
    # Exercise contraction and reduction order across the same boundary.
    product_tail <- function() stats::pnorm(1, lower.tail = get("z", parent.frame()))
    sum_tail <- function() stats::pnorm(1, lower.tail = get("s", parent.frame()) - 1)
    check(function(a, b) {
        z <- a * b - 1
        product_tail()
    }, a, b)
    check(function(x) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        sum_tail()
    }, c(1e16, 1, -1e16, 1, numeric(13L)))
    check(function(a, b, key) {
        z <- a * b - 1
        flag <- get(key)
        dnorm(1, log = flag)
    }, a, b, "z", plans = 2L)
    check(function(a, b) {
        z <- a * b - 1
        read_flag <- function(value = z) value
        pnorm(1, log.p = read_flag())
    }, a, b)
    check(function(a, b) {
        z <- a * b - 1
        read_flag <- function(value = get("z")) value
        pnorm(1, lower.tail = read_flag())
    }, a, b)
    check(function(a, b) {
        z <- a * b - 1
        (function() pnorm(1, lower.tail = z))()
    }, a, b)
    check(function(a, b, fun) {
        z <- a * b - 1
        fun(1, 0, 1, z)
    }, a, b, pnorm)
    check(function(a, b, fetch) {
        z <- a * b - 1
        flag <- fetch("z")
        pnorm(1, lower.tail = flag)
    }, a, b, get, plans = 2L)
    check(function(a, b) {
        z <- a * b - 1
        pnorm <- stats::pexp
        (pnorm)(1, 1, z)
    }, a, b)
    check(function(a, b, key, fun) {
        z <- a * b - 1
        assign(key, fun)
        sum(1, 1, z)
    }, a, b, "sum", stats::pexp)
    # A distribution can replace another distribution or a base function
    # after planning, changing which position contains the flag.
    local({
        f <- function(a, b) {
            z <- a * b - 1
            pnorm(1, 1, z[1L])
        }
        g <- accelerate(f)
        h <- function(a, b) {
            z <- a * b - 1
            sum(1, 1, z)
        }
        k <- accelerate(h)
        pnorm <- stats::pexp
        sum <- stats::pexp
        x <- rep(a, 3L)
        for (mode in c("strict", "ordered", "relaxed")) {
            options(accelerate.numeric.mode = mode)
            stopifnot(identical(g(x, b), f(x, b)), identical(k(a, b), h(a, b)))
        }
        counts <- accelerate:::loop_stats(g)[[1L]]
        stopifnot(counts["runs"] == 3, counts["retries"] == 0)
    })
    check(function(a, b, normal) {
        z <- a * b - 1
        cdf <- if (normal) stats::pnorm else stats::plogis
        cdf(1, lower.tail = z)
    }, a, b, TRUE)
    check(function(a, b) {
        z <- a * b - 1
        cdf <- if (z >= 1) function(q, flag) stats::pnorm(q, lower.tail = flag) else
            function(q, flag) stats::pnorm(q, lower.tail = !flag)
        cdf(1, TRUE)
    }, a, b)
    check(function(a, b) {
        z <- a * b - 1
        vapply(z, function(flag) pnorm(1, lower.tail = flag), numeric(1))
    }, matrix(a, 3L, 5L), b)
    check(function(a, b) {
        z <- a * b - 1
        vapply(1:3, pnorm, numeric(1), lower.tail = z)
    }, a, b)
    check(function(a, b) {
        z <- a * b - 1
        first <- second <- 0
        (z >= 1) && (first <- 1)
        (z < 1) || (second <- 1)
        pnorm(1, lower.tail = first, log.p = second)
    }, a, b, plans = 2L)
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
