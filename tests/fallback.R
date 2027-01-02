library(accelerate)

observe <- function(f, ...) {
    warnings <- character()
    value <- withCallingHandlers(
        tryCatch(f(...), error = function(e) list(error = conditionMessage(e))),
        warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
    list(value, warnings)
}
compare <- function(f, ...) {
    g <- accelerate(f)
    stopifnot(identical(observe(f, ...), observe(g, ...)))
    invisible(g)
}

arith <- function(x) {
    y <- x
    for (i in seq_along(x)) y[i] <- y[i] + 1L
    y
}
for (x in list(c(2L, .Machine$integer.max, 0L), c(1, NA_real_, 3),
               c(1, NaN, 3), c(Inf, -Inf), c(1L, NA_integer_),
               c(TRUE, FALSE, NA),
               structure(1:4, note = "custom"), numeric())) {
    compare(arith, x)
}

local({
    table <- data.frame(a = 1:3)
    reject <- function(expr) {
        message <- tryCatch({
            force(expr)
            ""
        }, error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported data type for numerical computation: "))
    }
    g <- accelerate(arith)
    for (bad in list(table, factor(c("a", "b")), as.Date("2020-01-01"), list(1)))
        reject(g(bad))
    reject(accelerate(for (v in table) total <- v + 1))
    for (f in list(function(x) {
        for (i in seq_along(x)) x[i] <- x[i] + NA_real_
        x
    }, function(x) {
        for (i in seq_along(x)) x[i] <- x[i] + NA_integer_
        x
    })) {
        g <- accelerate(f)
        reject(g(table))
        stopifnot(identical(g(1:3), f(1:3)))
    }
    store <- accelerate(function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] + 1
        y
    })
    filtered <- accelerate(function(n, x) {
        s <- 0
        for (i in seq_len(n)) if (i > 1L) s <- s + x
        list(s, x)
    })
    stopifnot(identical(filtered(1L, 3), list(0, 3)))
    reject(filtered(2L, table))
    reject(filtered(2L, data.frame(a = 1:3)))
    reject(store(1:3, table))
    reject(store(1:3, identity(table)))
    stopifnot(identical(store(1:3, numeric(3)), 1:3 + 1))
})

compare(function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        if (x[i] > 0) y[i] <- x[i]
    }
    y
}, c(1, NA_real_))

compare(function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- sqrt(x[i])
    y
}, c(1, -1))

# The dispatcher passes the original loop to R for both a failed
# numerical calculation and an input with names.
local({
    roots <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- sqrt(x[i])
        y
    }
    g <- accelerate(roots)
    stopifnot(identical(body(g)[[3L]][[3L]], body(roots)[[3L]]))
    for (x in list(c(1, -1), setNames(c(1, 4), c("a", "b"))))
        stopifnot(identical(observe(g, x), observe(roots, x)))
    stopifnot(accelerate:::loop_stats(g)[[1L]]["retries"] == 1)
})

# Optional inputs belong to the branch that uses them.
local({
    average <- function(x, w = NULL) {
        weighted <- !is.null(w)
        total <- 0
        for (i in seq_along(x)) {
            if (weighted) total <- total + x[i] * w[i]
            else total <- total + x[i]
        }
        if (weighted) total / sum(w) else total / length(x)
    }
    fast <- accelerate(average)
    x <- 1:4
    empty <- NULL
    stopifnot(identical(fast(1:4), 2.5), identical(fast(x, empty), 2.5),
              identical(fast(x, x), 3), identical(fast(x), average(x)),
              accelerate:::loop_stats(fast)[[1L]]["runs"] > 0)
    table <- data.frame(a = x)
    message <- tryCatch(fast(x, table), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported data type for numerical computation: data.frame"))

    adjust <- accelerate(function(x, offset, enabled) if (enabled) x + offset else x)
    positive <- accelerate(function(enabled, x) enabled && x > 0)
    stopifnot(identical(adjust(x, table, FALSE), x), !positive(FALSE, empty),
              identical(adjust(x, stop("unused"), FALSE), x))
    message <- tryCatch(positive(TRUE, empty), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported data type for numerical computation: NULL"))

    # The same checks apply when R selects the branch between assignments.
    adjust <- accelerate(function(x, enabled = TRUE) {
        y <- 1
        if (enabled && x + 1 > 0) y <- y + 1
        y
    })
    magnitude <- accelerate(function(x) {
        y <- 1
        if (abs(x) > 0) y + 1 else y
    })
    bad <- data.frame(a = 1)
    stopifnot(identical(adjust(bad, FALSE), 1), identical(adjust(stop("unused"), FALSE), 1),
              identical(adjust(1), 2), identical(magnitude(-2), 2))
    for (f in list(adjust, magnitude)) {
        message <- tryCatch(f(bad), error = conditionMessage)
        computed <- tryCatch(f(identity(bad)), error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported data type for numerical computation: data.frame"),
                  identical(computed, message))
    }

    accumulate <- accelerate(function(n, increment) {
        total <- 0
        while (n > 0) {
            total <- total + increment
            n <- n - 1
        }
        total
    })
    stopifnot(identical(accumulate(0, empty), 0), identical(accumulate(3, 2), 6))

    # A default can read an input initialized by the function body.
    span <- function(x, restart = TRUE, lo = NULL, hi = lo) {
        if (restart) lo <- x
        if (x > hi) hi <- x
        if (x < lo) lo <- x
        hi - lo
    }
    fast <- accelerate(span)
    stopifnot(identical(fast(3, lo = empty), 0), identical(fast(3, FALSE, 1, 5), 4))
})

# A running maximum can be initialized by the first iteration. Neither
# an enclosing function nor an unused initial value is numerical input.
local({
    maximum <- function(x) {
        for (i in seq_along(x)) {
            if (i == 1L) max <- x[i] else if (x[i] > max) max <- x[i]
        }
        max
    }
    fast <- accelerate(maximum)
    x <- c(3, 2, 4, 1)
    named <- setNames(x, letters[1:4])
    stopifnot(identical(fast(x), maximum(x)), identical(fast(c(3, 2, 4, 1)), 4),
              identical(fast(named), maximum(named)))
    optional <- function(x) {
        best <- NULL
        for (i in seq_along(x)) if (i == 1L || x[i] > best) best <- x[i]
        best
    }
    fast <- accelerate(optional)
    stopifnot(identical(fast(x), 4), is.null(fast(numeric())))
    # Start a new batch or continue from a previous maximum.
    running <- accelerate(function(x, best = NULL, restart = TRUE) {
        for (i in seq_along(x)) {
            if ((restart && i == 1L) || x[i] > best) best <- x[i]
        }
        best
    })
    empty <- NULL
    stopifnot(identical(running(x, empty), 4), identical(running(x, NULL), 4),
              is.null(running(numeric(), empty)), identical(running(x, 7, FALSE), 7))
    message <- tryCatch(running(x, empty, FALSE), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported data type for numerical computation: NULL"))
    # Setup may have already inspected the initial value.
    resume <- accelerate(function(x, best = NULL) {
        restart <- is.null(best)
        for (i in seq_along(x)) {
            if ((restart && i == 1L) || x[i] > best) best <- x[i]
        }
        best
    })
    stopifnot(identical(resume(x, empty), 4), identical(resume(x, 7), 7))
    # If the loop reads the inherited value, its type is still checked.
    offset <- data.frame(a = 1)
    total <- accelerate(function(x, reset) {
        for (i in seq_along(x)) {
            if (reset) offset <- 0
            offset <- offset + x[i]
        }
        offset
    })
    message <- tryCatch(total(x, FALSE), error = conditionMessage)
    stopifnot(identical(total(x, TRUE), 1),
              startsWith(message, "Unsupported data type for numerical computation: data.frame"))
})

# A default stays omitted after a loop, including when the loop is empty.
local({
    centered <- function(x, mu = mean(x)) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- x[i] - mu
        list(out, missing(mu), i)
    }
    fast <- accelerate(centered)
    for (x in list(1:3, numeric())) {
        stopifnot(identical(fast(x), centered(x)),
                  identical(fast(x, mean(x)), centered(x, mean(x))))
    }
    # The default reads the first cell after the loop has updated it.
    adjust <- function(x, offset = x[1L]) {
        for (i in seq_along(x)) {
            if (i == 1L) x[i] <- x[i] * 2 else x[i] <- x[i] - offset
        }
        x
    }
    stopifnot(identical(accelerate(adjust)(1:4), adjust(1:4)))
})

# Random draws follow the calculation's order, including on R fallback.
local({
    f <- function(x, y) exp(1) * y + x
    combine <- accelerate(function(x, y) {
        z <- y * 2
        z + x
    })
    nested <- function(x, y) combine(x, y) + 1
    for (fn in list(f, nested)) {
        g <- accelerate(fn)
        set.seed(1)
        expected <- fn(rnorm(1), rnorm(1))
        set.seed(1)
        stopifnot(identical(g(rnorm(1), rnorm(1)), expected))
    }
    total <- accelerate(function(n, m, x) {
        s <- 0
        for (i in seq_len(n)) for (j in seq_len(m)) s <- s + x[i, j]
        s
    })
    changes <- accelerate(function(n, x) {
        s <- 0
        for (i in seq_len(n - 1L)) s <- s + x[i + 1L] - x[i]
        s
    })
    before <- .Random.seed
    stopifnot(identical(total(2, 0, matrix(rnorm(2), 2)), 0),
              identical(changes(1L, rnorm(1)), 0), identical(.Random.seed, before))
})

# A failed subscript guard must discard *all* earlier native writes.
grow <- function(x) {
    y <- x
    for (i in seq_along(x)) y[i + 1L] <- y[i] + 1
    y
}
g <- compare(grow, c(4, 0, 0))
stopifnot(accelerate:::loop_stats(g)[[1]]["retries"] == 1)
compare(function(x) {
    for (i in seq_along(x)) x[i] <- x[i - 1L]
    x
}, c(1, 2))
compare(function(x) {
    y <- integer(length(x))
    for (i in seq_along(x)) y[i] <- x[i] / 3
    y
}, 1:5)

# R sets the induction variable to NULL on a zero-trip for loop.
compare(function(x) {
    i <- 99L
    for (i in seq_along(x)) x[i] <- 1
    i
}, numeric())

compare(function(x) {
    v <- 99L
    for (v in x) v2 <- v
    v
}, numeric())

# Iteration reads the original sequence, even if the loop modifies x.
compare(function(x) {
    s <- 0
    for (v in x) {
        s <- s + v
        x[2L] <- 100
    }
    list(x, s, v)
}, c(1, 2, 3))

compare(function(x) {
    s <- 0
    for (v in x) s <- s + v
    list(s, v)
}, c(1, NA, 3))

compare(function(x) {
    s <- 0
    for (i in 3:0) s <- s + x[i]
    s
}, 1:3)

for (step in list(0, -1, 0.2, 1)) {
    compare(function(step) {
        total <- 0
        for (v in seq.int(-3L, 0L, by = step)) total <- total + v
        list(total, v)
    }, step)
}

local({
    seq.numeric <- function(...) c(6, 3)
    f <- function(n) {
        s <- 0
        for (i in seq(1, n, by = 2)) s <- s + i
        s
    }
    g <- accelerate(f)
    stopifnot(identical(g(10), f(10)), accelerate:::loop_stats(g)[[1]]["runs"] == 0)
})

local({
    `-` <- function(x) 2
    g <- accelerate(function(step) {
        s <- 0
        for (v in seq(1, 5, by = step)) s <- s + v
        s
    })
    stopifnot(identical(g(-2), 9))
})

local({
    order <- character()
    f <- function(a, b) {
        s <- 0
        for (v in seq.int(to = b, from = a, by = 2)) s <- s + v
        s
    }
    run <- function(fn) {
        order <<- character()
        result <- fn({ order <<- c(order, "from"); 1 }, { order <<- c(order, "to"); 5 })
        list(result, order)
    }
    stopifnot(identical(run(accelerate(f)), run(f)))
})

calls <- 0L
custom <- function(x) {
    calls <<- calls + 1L
    x * 2
}
with_callback <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- custom(x[i])
    y
}
stopifnot(identical(accelerate(with_callback)(1:3), c(2, 4, 6)), calls == 3L)
quoted <- function() quote(for (i in seq_along(x)) y[i] <- x[i])
stopifnot(identical(asS3(accelerate(quoted)), quoted))

masked <- local({
    `+` <- function(a, b) a - b
    function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- x[i] + 10
        y
    }
})
g <- compare(masked, 1:4)
stopifnot(accelerate:::loop_stats(g)[[1]]["runs"] == 0)

# Promises are evaluated at their original use sites.
lazy <- accelerate(function(x, a) {
    y <- numeric(length(x))
    for (i in seq_along(x)) if (x[i] > 0) y[i] <- a
    y
})
stopifnot(identical(lazy(-1:-3, stop("never used")), numeric(3)))
calls <- 0L
stopifnot(identical(lazy(1:3, { calls <<- calls + 1L; 4 }), rep(4, 3)),
          calls == 1L)

# Preserve R's active-binding reads, which can differ between interpreted
# and byte-compiled evaluation of a subassignment.
calls <- 0L
active <- function(x) {
    makeActiveBinding("a", function() { calls <<- calls + 1L; calls }, environment())
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- a
    y
}
active_fast <- accelerate(active)
expected <- active(1:4)
expected_calls <- calls
calls <- 0L
stopifnot(identical(active_fast(1:4), expected), calls == expected_calls)

# The second update must discard the first if a dynamic index or the
# resulting sum is invalid. Compare R's values and overflow warnings.
local({
    scatter <- function(rows, values) {
        y <- numeric(3)
        for (k in seq_along(values)) {
            i <- rows[k] + 1L
            y[i] <- y[i] + values[k]
        }
        list(y, i, k)
    }
    g <- accelerate(scatter)
    check <- function(rows, values) {
        force(rows)
        force(values)
        before <- accelerate:::loop_stats(g)[[1]]["retries"]
        stopifnot(identical(observe(g, rows, values), observe(scatter, rows, values)),
                  accelerate:::loop_stats(g)[[1]]["retries"] == before + 1)
    }
    for (bad in c(-2L, -1L, 3L, NA_integer_, .Machine$integer.max)) {
        check(c(0L, bad), c(1, 2))
    }
    check(0L, c(1, 2))
    check(c(0L, 0L), c(Inf, -Inf))
    check(c(0L, 1L), c(1, NA_real_))
    check(c(0L, 1L), c(1, NaN))
})

compare(function(rows, x) {
    y <- numeric(4)
    for (k in seq_along(rows)) {
        i <- rows[k]
        y[i] <- y[i] + x[i]
    }
    y
}, c(1L, 4L), c(2, 3))

for (x in list(c(3L, 1073741824L), c(3L, -1073741824L), c(3L, NA_integer_))) {
    compare(function(x) {
        for (v in x) doubled <- v * 2L
        doubled
    }, x)
}

# A late failure must undo every earlier write, even when several output
# buffers were eligible for reuse in the same invocation.
local({
    f <- function(x) {
        count <- integer(33L)
        seen <- logical(33L)
        sums <- matrix(0, 17L, 2L)
        for (i in seq_along(x)) {
            count[i] <- count[i] + 1L
            seen[i] <- !seen[i]
            sums[i, 1L] <- sums[i, 1L] + x[i]
        }
        list(count, seen, sums)
    }
    g <- accelerate(f)
    for (x in list(c(1, 2, 3), c(1, 2, NA_real_), c(1, 2, 4))) {
        stopifnot(identical(g(x), f(x)))
    }
    stats <- accelerate:::loop_stats(g)[[1]]
    stopifnot(stats["runs"] == 2, stats["retries"] == 1, stats["kernels"] == 1)
})

# Negative zero differs from the all-zero byte pattern. The last element
# lies beyond a full block and must retain its sign on retry.
local({
    f <- function(x) {
        y <- numeric(17L)
        y[17L] <- -0.0
        for (i in seq_along(x)) y[i] <- y[i] + x[i]
        list(y, 1 / y[17L])
    }
    x <- c(2, NA_real_)
    g <- compare(f, x)
    stopifnot(accelerate:::loop_stats(g)[[1]]["retries"] == 1)
})

# Even the final unit step must preserve R's overflow warning and
# subsequent missing-condition error.
local({
    up <- function(k, bound) {
        while (k <= bound) {
            k <- k + 1L
        }
        k
    }
    down <- function(k, bound) {
        while (k >= bound) {
            k <- k - 1L
        }
        k
    }
    limit <- .Machine$integer.max
    for (pair in list(list(up, limit), list(down, -limit))) {
        f <- pair[[1L]]
        k <- pair[[2L]]
        g <- compare(f, k, k)
        stopifnot(accelerate:::loop_stats(g)[[1]]["retries"] == 1)
    }
})
