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
        message <- tryCatch({ force(expr); "" }, error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported numerical input: "))
    }
    g <- accelerate(arith)
    for (bad in list(table, factor(c("a", "b")), as.Date("2020-01-01"), list(1)))
        reject(g(bad))
    reject(accelerate(for (v in table) total <- v + 1))
    store <- accelerate(function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] + 1
        y
    })
    reject(store(1:3, table))
    reject(store(1:3, identity(table)))
    stopifnot(identical(store(1:3, numeric(3)), 1:3 + 1))
    # Subassignment failures retain the original indices and RHS.
    diagonal <- function(x, y) {
        for (i in 1:2) y[i, i] <- x[i]
        y
    }
    failure <- function(f) {
        tryCatch(f(identity(1:2), identity(matrix(1))), error = conditionCall)
    }
    # Interpreted R can retain a promise for the already evaluated RHS.
    stopifnot(identical(deparse(failure(accelerate(diagonal))),
                        deparse(failure(diagonal))))
    sum_if <- accelerate(function(x, y) {
        total <- 0
        for (i in seq_along(x)) if (x[i] > 0) total <- total + y[i]
        total
    })
    stopifnot(identical(sum_if(-1, table), 0), identical(sum_if(numeric(), table), 0))
    reject(sum_if(1, table))

    # A local write can depend on an inherited value of the same name.
    y <- table
    inherited <- accelerate(function(v) {
        y <- y + v
        y
    })
    loop <- accelerate(function(v) {
        for (i in 1:2) y <- y + v
        y
    })
    reject(inherited(2))
    reject(loop(2))
    y <- 1L
    stopifnot(identical(inherited(2), 3), identical(loop(2), 5))

    # A zero-trip inner loop creates its own NULL counter in R.
    empty <- accelerate(function(x) {
        for (i in 1:2) {
            for (j in seq_along(x)) a <- j
            y <- j + 1
        }
        y
    })
    stopifnot(identical(empty(numeric()), numeric()))

    # A sequence can read the incoming counter. A skipped inner loop
    # leaves its earlier value available to the following expression.
    self <- accelerate(function(i) {
        v <- 0L
        for (i in seq_len(i + 1L)) v <- i
        v
    })
    conditional <- accelerate(function(i, run) {
        for (j in 1:2) {
            if (run) for (i in 1:2) z <- i
            v <- i + 1L
        }
        v
    })
    reject(self(table))
    reject(conditional(table, FALSE))
    reject(conditional(NULL, FALSE))
    stopifnot(identical(self(2L), 3L), identical(conditional(table, TRUE), 3L),
              identical(conditional(2.5, FALSE), 3.5))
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

# A numerical retry and a rejected layout can both use the unmodified
# loop. Check the actual choice without relying on wall-clock thresholds.
local({
    select <- function(expr, x, z = 1) {
        y <- numeric(length(x))
        s <- 0
        ptr <- accelerate:::plan(expr)
        stopifnot(!is.null(ptr))
        accelerate:::needs_r(ptr, environment(), TRUE)
    }
    x <- setNames(c(1, 2), c("a", "b"))
    z <- setNames(c(3, 4), c("c", "d"))
    add <- quote(for (i in seq_along(x)) y[i] <- x[i] + z[i])
    sum <- quote(for (i in seq_along(x)) s <- s + x[i])
    roots <- quote(for (i in seq_along(x)) y[i] <- sqrt(x[i]))
    conditional <- quote(for (i in seq_along(x)) if (x[i] != 0) s <- s + sqrt(x[i]))
    # Common counter and temporary names can shadow existing R functions.
    steps <- quote(for (t in seq_along(x)) {
        diff <- x[t] - z[t]
        s <- s + diff
    })
    bad <- c(1, -1)
    table <- data.frame(a = 1)
    stopifnot(isTRUE(select(roots, bad)), isTRUE(select(conditional, bad)),
              isTRUE(select(add, x, z)), isTRUE(select(sum, x)),
              isTRUE(select(steps, x, z)),
              is.character(select(add, x, table)),
              is.character(select(add, x, stop("unused"))))
})

# A calculated vector or scalar default is validated on its first use
# and reused. Empty loops and skipped branches need no second argument.
local({
    normalize <- function(x, n = length(x)) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- x[i] / n
        y
    }
    weighted <- function(x, weights) {
        s <- 0
        for (i in seq_along(x)) if (x[i] > 0) s <- s + x[i] * weights[i]
        s
    }
    x <- c(-1, 0, 2, 3)
    g <- accelerate(normalize)
    h <- accelerate(weighted)
    stopifnot(identical(g(x), normalize(x)), identical(h(x, x^2), weighted(x, x^2)),
              identical(g(numeric(), stop("unused")), numeric()),
              identical(h(c(-1, 0), stop("unused")), 0))
    calls <- 0L
    weights <- function(x) {
        calls <<- calls + 1L
        x^2
    }
    stopifnot(identical(h(x, weights(x)), weighted(x, x^2)), calls == 1L,
              startsWith(tryCatch(h(x, data.frame(a = x)), error = conditionMessage),
                         "Unsupported numerical input: data.frame"))
    ptr <- accelerate:::plan(quote(for (i in seq_along(x)) s <- s + x[i] * z[i]))
    path <- function(x, z) {
        s <- 0
        accelerate:::needs_r(ptr, environment(), TRUE)
    }
    stopifnot(identical(attr(path(x, x^2), "delayed"), "z"),
              identical(attr(path(x, rep(1, length(x))), "delayed"), "z"))
})

# The initial output can itself be a calculated argument. Keep updates
# local to this call and leave unused outputs untouched on an empty loop.
local({
    update <- function(x, y = numeric(length(x))) {
        for (i in seq_along(x)) y[i] <- sqrt(x[i]) + y[i]
        y
    }
    g <- accelerate(update)
    x <- c(1, 4, 9)
    stopifnot(identical(g(x), update(x)), identical(g(x, x^2), update(x, x^2)),
              identical(tryCatch(g(-1), warning = conditionCall),
                        tryCatch(update(-1), warning = conditionCall)))
    fill <- function(x, y = numeric(length(x))) {
        for (i in seq_along(x)) y[i] <- x[i] + 1
        if (length(x)) y else numeric()
    }
    f <- accelerate(fill)
    stopifnot(identical(f(x), fill(x)), identical(f(numeric(), stop("unused")), numeric()),
              startsWith(tryCatch(f(x, data.frame(a = x)), error = conditionMessage),
                         "Unsupported numerical input: data.frame"))
    ptr <- accelerate:::plan(quote(for (i in seq_along(x)) y[i] <- x[i] + 1))
    path <- function(x, y = numeric(length(x)))
        accelerate:::needs_r(ptr, environment(), TRUE)
    stopifnot(identical(attr(path(x), "delayed"), "y"))
})

# An indexed helper argument stays numerical when a missing element
# sends the enclosing loop back to R.
local({
    shift <- accelerate(function(x) x + 1)
    apply_shift <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- shift(x[i])
        y
    }
    x <- c(1, NA_real_, 3)
    g <- accelerate(apply_shift)
    stopifnot(identical(g(x), x + 1), accelerate:::loop_stats(g)[[1L]]["retries"] == 1)
    probe <- function(x) accelerate:::scalar_result(body(shift)[[2L]], environment())
    i <- 2L
    stopifnot(is.null(probe(x[i])), is.null(probe(x[[i]])))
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
stopifnot(identical(accelerate(quoted), quoted))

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

# The destination of a subassignment can also be an active binding.
local({
    write <- function(x) {
        reads <- writes <- 0L
        makeActiveBinding("y", function(v) {
            if (missing(v)) {
                reads <<- reads + 1L
                return(0)
            }
            writes <<- writes + 1L
        }, environment())
        for (i in seq_along(x)) y[i] <- x[i]
        c(reads, writes)
    }
    stopifnot(identical(accelerate(write)(3), write(3)))

    # R copies an inherited destination into the local frame on the
    # first write. Its active getter supplies the initial value once.
    calls <- 0L
    makeActiveBinding("y", function() {
        calls <<- calls + 1L
        calls + c(0, 10)
    }, environment())
    inherited <- function(x) {
        for (i in seq_along(x)) y[i] <- x[i]
        y
    }
    expected <- inherited(2)
    calls <- 0L
    stopifnot(identical(accelerate(inherited)(2), expected), calls == 1L)
})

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
