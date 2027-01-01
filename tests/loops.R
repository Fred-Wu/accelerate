library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

counters <- function(f, i = 1L) accelerate:::loop_stats(f)[[i]]

# The generated wrappers are internal, even when the caller uses their names.
stopifnot(!any(c("plan", "needs_r", "stats") %in% getNamespaceExports("accelerate")))
local({
    plan <- needs_r <- stats <- function(...) stop("called a masked function")
    f <- accelerate(function(x) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    stopifnot(identical(f(1:5), 15), counters(f)["runs"] == 1)
})

native <- function(f, ...) {
    g <- accelerate(f)
    inputs <- list(...)
    expected <- withVisible(do.call(f, inputs))
    actual <- withVisible(do.call(g, inputs))
    stopifnot(identical(actual, expected), counters(g)["runs"] == 1)
    invisible(g)
}

# A loop variable receives the value and storage type of its element.
elements <- function(x) {
    s <- 0
    for (v in x) s <- s + v
    list(s, v)
}
each <- accelerate(elements)
for (input in list(c(2.5, -1, 9.5), 6:2, c(TRUE, FALSE), matrix(1:6, 2))) {
    stopifnot(identical(each(input), elements(input)))
}
stopifnot(counters(each)["runs"] == 4, counters(each)["kernels"] == 3)

native(function(x) {
    s <- 0
    for (v in x) {
        if (v < 0) next
        if (v > 10) break
        s <- s + v
    }
    list(s, v)
}, c(2, -1, 5, 11, 20))

# A single cached range can change direction, cross zero or have one value.
range_loop <- function(a, b) {
    s <- 0
    for (i in a:b) s <- s * 2 + i
    list(s, i)
}
range_fast <- accelerate(range_loop)
for (n in c(10, 2, 1, 0, -3)) {
    stopifnot(identical(range_fast(2, n), range_loop(2, n)),
              identical(range_fast(n, 1), range_loop(n, 1)))
}
stopifnot(counters(range_fast)["runs"] == 10, counters(range_fast)["kernels"] == 1)

difference_fast <- native(function(x) {
    y <- x
    for (i in 2:length(x)) y[i] <- x[i] - x[i - 1L]
    for (j in length(x):1) {
        if (y[j] < 0) break
    }
    list(y, i, j)
}, c(1, 3, 2, 4, 9))
stopifnot(counters(difference_fast, 2)["runs"] == 1)

stepped <- function(a, b, step) {
    total <- 0
    for (i in seq(a, b, by = step)) total <- total + i
    list(total, i)
}
stride <- accelerate(stepped)
stopifnot(identical(stride(1, 10, 2), list(25, 9)),
          identical(stride(1L, 10L, 2L), list(25, 9L)),
          identical(stride(10, -1, -3), stepped(10, -1, -3)),
          identical(stride(0, 0.3, 0.1), stepped(0, 0.3, 0.1)),
          counters(stride)["runs"] == 4)

# Evaluate bounds once per entry, even if the body changes their bindings.
native(function(n, step) {
    s <- 0
    for (i in seq.int(by = step, to = 1L, from = n)) {
        n <- n - 1L
        step <- step - 1L
        if (i == 7L) next
        s <- s + i
        if (i == 3L) break
    }
    list(s, i, n, step)
}, 9L, -2L)

native(function(x) {
    s <- 0
    for (v in x) {
        for (i in v:1) {
            for (j in seq(0, i, 0.5)) s <- s + j
        }
        s <- s + i + j
    }
    list(s, v, i, j)
}, 1:5)

threshold <- function(x, threshold) {
    y <- numeric(length(x))
    s <- 0
    for (i in seq_along(x)) {
        if (x[i] > threshold) {
            s <- s + x[i]
        } else {
            s <- 0
        }
        y[i] <- s
    }
    y
}
before <- body(threshold)
fast <- accelerate(threshold)
stopifnot(identical(body(threshold), before),
          identical(formals(fast), formals(threshold)),
          identical(environment(fast), environment(threshold)),
          counters(fast)["kernels"] == 0)
x <- c(1, 2, -1, 4, 5, 0)
stopifnot(identical(fast(x, 0), c(1, 3, 0, 4, 9, 0)),
          identical(fast(x[1:3], 1), threshold(x[1:3], 1)),
          counters(fast)["kernels"] == 1, counters(fast)["runs"] == 2,
          identical(fast(1:20, 4), threshold(1:20, 4)),
          counters(fast)["kernels"] == 2,
          identical(fast(x, 0), threshold(x, 0)),
          counters(fast)["kernels"] == 2, counters(fast)["runs"] == 4)
stopifnot(identical(fast(numeric(), stop("unused")), numeric()))
stopifnot(identical(fast(numeric(), 1), numeric()))
stopifnot(identical(fast(setNames(x, letters[1:6]), 0), threshold(x, 0)))
stopifnot(counters(fast)["runs"] == 5, counters(fast)["retries"] == 0)
stopifnot(identical(unserialize(serialize(fast, NULL))(x, 0), threshold(x, 0)))
stopifnot(identical(accelerate(sum), sum), inherits(try(accelerate(1), silent = TRUE), "try-error"))

native(function(x) {
    y <- numeric(length(x))
    s <- 0
    for (i in seq_along(x)) {
        z <- x[i] * 1.5
        s <- 0.9 * s + z
        y[i] <- s
    }
    list(y, s, z, i)
}, 1:50)

native(function(x) {
    y <- numeric(length(x))
    for (i in 1:length(x)) {
        if (x[i] < 0) next
        if (x[i] > 10) break
        y[i] <- sqrt(x[i]) + abs(-x[i]) + floor(x[i]) - ceiling(x[i])
    }
    list(y, i)
}, c(-1, 2.5, 9, 12, 5))

native(function(x, new_chain) {
    result <- logical(length(x))
    state <- FALSE
    for (i in seq_along(x)) {
        if (new_chain[i]) state <- FALSE
        state <- state || x[i]
        result[i] <- state
    }
    result
}, c(TRUE, FALSE, FALSE, TRUE), c(FALSE, FALSE, TRUE, FALSE))

native(function(x) {
    y <- logical(length(x))
    for (i in seq_len(length(x))) {
        y[i] <- !(x[i] == 0) && (x[i] < 2 | x[i] >= 5) & x[i] != 9
    }
    y
}, 0:10)

native(function(x) {
    y <- matrix(0, nrow(x), ncol(x))
    for (j in seq_len(ncol(x))) {
        s <- 0
        for (i in seq_len(nrow(x))) {
            if (x[i, j] <= 0) next
            s <- s + x[i, j]
            y[i, j] <- s
        }
    }
    list(y, i, j, s)
}, matrix(-3:8, 3, 4))

native(function(x) {
    i <- 0L
    s <- 0
    while (i < length(x)) {
        i <- i + 1L
        if (x[i] <= 1) next
        s <- s + x[i]
    }
    list(s, i)
}, 1:10)

native(function(x) {
    i <- 0L
    y <- integer(length(x))
    repeat {
        i <- i + 1L
        y[i] <- x[i] * 3L
        if (i == length(x)) break
    }
    y
}, 1:5)

native(function(x) {
    for (i in seq_along(x)) x[i] <- x[i] / 2
}, c(1, 3, 5))

# Mixed execution, independent per-block caches and no duplicate side effects.
hits <- 0L
mixed <- function(x) {
    hits <<- hits + 1L
    a <- rowSums(x)
    y <- numeric(length(a))
    s <- 0
    for (i in seq_along(a)) {
        s <- 0.9 * s + a[i]
        y[i] <- s
    }
    for (j in seq_along(y)) y[j] <- y[j] + 2
    data.frame(a, y)
}
m <- matrix(1:12, 4)
g <- accelerate(mixed)
stopifnot(identical(g(m), mixed(m)), hits == 2L, counters(g)["runs"] == 1,
          counters(g, 2)["runs"] == 1)

# Copy-on-modify for both arguments and local aliases.
alias <- function(x) {
    y <- x
    for (i in seq_along(x)) y[i] <- y[i] + x[i]
    list(x, y)
}
x <- c(1, 2, 3)
native(alias, x)
stopifnot(identical(x, c(1, 2, 3)))

# Reuse one kernel with complete, partial and out-of-bounds writes.
fill <- function(x, y) {
    for (i in seq_along(x)) y[i] <- x[i] + i
    list(y, i)
}
fill_fast <- accelerate(fill)
y <- c(12, 34, 56)
short_y <- y[1:2]
stopifnot(identical(fill_fast(x, y), fill(x, y)),
          identical(fill_fast(x[1:2], y), fill(x[1:2], y)),
          identical(fill_fast(x, short_y), fill(x, short_y)),
          identical(fill_fast(c(1, NA, 3), y), fill(c(1, NA, 3), y)),
          identical(y, c(12, 34, 56)),
          counters(fill_fast)["kernels"] == 1,
          counters(fill_fast)["runs"] == 2,
          counters(fill_fast)["retries"] == 2)

native(function(y) {
    for (i in seq_along(y)) y[i] <- i
    y
}, 8:12)

prefix <- function(n, y) {
    for (i in seq_len(n)) y[i] <- i
    y
}
prefix_fast <- accelerate(prefix)
stopifnot(identical(prefix_fast(3, y), prefix(3, y)),
          identical(prefix_fast(1, y), prefix(1, y)),
          counters(prefix_fast)["runs"] == 2)

native(function(x, y) {
    for (i in seq_along(x)) {
        if (i == 2L) next
        if (i == 4L) break
        y[i] <- x[i]
    }
    list(y, i)
}, 1:5, 11:15)

# An index is only known to be in bounds for the dimension it came from.
transposed <- accelerate(function(x) {
    s <- 0
    for (i in seq_len(nrow(x))) {
        for (j in seq_len(ncol(x))) s <- s + x[j, i]
    }
    s
})
stopifnot(identical(transposed(matrix(1:4, 2)), 10),
          inherits(try(transposed(matrix(1:6, 2)), silent = TRUE), "try-error"),
          counters(transposed)["runs"] == 1,
          counters(transposed)["retries"] == 1)

# The outer sequence forces its input exactly once, even when another guard
# later selects R. A nested loop may never need its sequence.
sum_loop <- accelerate(function(x) {
    s <- 0
    for (i in seq_along(x)) s <- s + x[i]
    s
})
stopifnot(identical(sum_loop(1:10), 55), counters(sum_loop)["runs"] == 1)
# A direct argument completes in the first call through the extendr wrapper.
first_entry <- function(x) {
    s <- 0
    ptr <- accelerate:::plan(quote(for (i in seq_along(x)) s <- s + x[i]))
    stopifnot(identical(accelerate:::needs_r(ptr, environment(), TRUE), FALSE))
    list(s, i)
}
stopifnot(identical(first_entry(x), list(6, 3L)))
hits <- 0L
stopifnot(identical(sum_loop({ hits <<- hits + 1L; c(1, 2, NA) }), NA_real_),
          hits == 1L, counters(sum_loop)["retries"] == 1)
failure <- tryCatch(sum_loop(stop("sequence failed")), error = conditionMessage)
stopifnot(identical(failure, "sequence failed"),
          identical(sum_loop(1:10), 55), counters(sum_loop)["runs"] == 2)

# A list element supplied as a lazy argument can use the cached loop.
local({
    permute <- function(b, piv) {
        for (j in seq_len(ncol(b))) {
            for (k in seq_len(nrow(b))) {
                p <- piv[k]
                if (p != k) {
                    tmp <- b[k, j]
                    b[k, j] <- b[p, j]
                    b[p, j] <- tmp
                }
            }
        }
        b
    }
    g <- accelerate(permute)
    b <- matrix(as.double(1:20), 4L)
    parts <- list(b, c(3L, 4L, 3L, 4L))
    stopifnot(identical(g(parts[[1L]], parts[[2L]]), permute(b, parts[[2L]])))
    parts[[2L]] <- c(4L, 3L, 3L, 4L)
    stopifnot(identical(g(parts[[1]], parts[[2]]), permute(b, parts[[2L]])),
              identical(parts[[1L]], matrix(as.double(1:20), 4L)),
              counters(g)["runs"] == 2, counters(g)["kernels"] == 1,
              counters(g)["retries"] == 0)

    # Skipped reads keep the promise lazy. A real read captures its value.
    capture <- accelerate(function(x, y) {
        s <- 0
        for (i in seq_along(x)) if (x[i] > 0) s <- s + y[i]
        function() y
    })
    x <- c(-1, -2)
    skipped <- capture(x, parts[[2L]])
    x[2L] <- 1
    used <- capture(x, parts[[2L]])
    old <- parts[[2L]]
    parts[[2L]] <- c(1L, 2L)
    stopifnot(identical(skipped(), parts[[2L]]), identical(used(), old),
              counters(capture)["runs"] == 2)

    # A skipped invalid subscript must stay unevaluated.
    x[2L] <- -1
    invalid <- capture(x, parts[[3L]])
    stopifnot(inherits(try(invalid(), silent = TRUE), "try-error"))

    # Resolve masks and active bindings in the caller, once per promise.
    calls <- 0L
    local({
        `[[` <- function(x, i) {
            calls <<- calls + 1L
            old
        }
        stopifnot(identical(g(b, parts[[2L]]), permute(b, old)))
    })
    makeActiveBinding("active", function() {
        calls <<- calls + 1L
        list(old)
    }, environment())
    stopifnot(identical(g(b, active[[1L]]), permute(b, old)),
              calls == 2L, counters(g)["runs"] == 2)
})

# Lookup precedes argument evaluation. Only the outer calls on the path
# to x have been resolved when its promise changes the enclosing bindings.
lookup <- function(sequence, value, fast) {
    f <- function(x) {
        s <- 0
        for (i in SEQUENCE) s <- s + i
        s
    }
    body(f) <- do.call(substitute, list(body(f), list(SEQUENCE = sequence)))
    if (fast) {
        f <- accelerate(f)
        stopifnot(length(accelerate:::loop_stats(f)) == 1L)
    }
    f({
        seq_len <- seq_along <- length <- nrow <- function(x) 42L
        `:` <- function(x, y) 42L
        value
    })
}
for (sequence in alist(seq_along(x), seq_len(length(x)), seq_len(nrow(x)))) {
    value <- matrix(1:4, 2)
    stopifnot(identical(lookup(sequence, value, TRUE), lookup(sequence, value, FALSE)))
}
for (sequence in alist(seq_len(x), 1:x, x:1)) {
    stopifnot(identical(lookup(sequence, 3L, TRUE), lookup(sequence, 3L, FALSE)))
}

dependent_range <- function(x) {
    s <- 0
    for (i in x:length(x)) s <- s + i
    s
}
stopifnot(identical(asS3(accelerate(dependent_range)), dependent_range))

nested <- accelerate(function(x, y) {
    s <- 0
    for (i in seq_along(x)) {
        if (x[i] < 0) next
        for (j in seq_along(y)) s <- s + y[j]
    }
    s
})
stopifnot(identical(nested(-1:-5, stop("unused sequence")), 0))

# Reuse a compiled loop for 100 million iterations without allocating a
# large input. Check completion and the last index as well as the sum.
count <- accelerate(function(n) {
    s <- 0
    for (i in seq_len(n)) s <- s + 1
    list(s, i)
})
stopifnot(identical(count(1), list(1, 1L)),
          identical(count(1e8), list(1e8, 100000000L)),
          counters(count)["kernels"] == 1, counters(count)["runs"] == 2,
          counters(count)["retries"] == 0)

many <- accelerate(function() {
    s <- 0
    for (i in seq_len(10000L)) {
        j <- 0
        while (j < 5001) {
            j <- j + 1
            s <- s + 1
        }
    }
    s
})
stopifnot(identical(many(), 50010000), counters(many)["runs"] == 1,
          counters(many)["retries"] == 0)

# An index is also available as its final one-based R value after an inner loop.
native(function(x) {
    y <- matrix(0, nrow(x), ncol(x))
    for (i in seq_len(nrow(x))) {
        for (j in seq_len(ncol(x))) {
            if (x[i, j] > 4) break
            y[i, j] <- x[i, j]
        }
        y[i, j] <- y[i, j] + 1
    }
    y
}, matrix(1:12, 3))

# Repeated destinations must see earlier writes. Reuse the same kernel
# with different buffer lengths and preserve the last integer bindings.
local({
    scatter <- function(rows, values, n) {
        y <- numeric(n)
        for (k in seq_along(values)) {
            i <- rows[k] + 1L
            y[i] <- y[i] + values[k]
        }
        list(y, i, k)
    }
    g <- native(scatter, c(2L, 0L, 2L, 1L), c(1, 2, -1, 5), 3L)
    stopifnot(identical(do.call(g, list(c(0L, 0L), c(2, 3), 1L)), list(5, 1L, 2L)),
              counters(g)["kernels"] == 1, counters(g)["runs"] == 2,
              counters(g)["retries"] == 0)
})

# A checked position in y still needs a separate check in a different
# vector. The intermediate integer is also used after the update.
native(function(rows, x) {
    y <- numeric(4)
    for (k in seq_along(rows)) {
        i <- rows[k] - 1L
        y[i] <- y[i] - x[i]
        j <- i * 2L
    }
    list(y, i, j)
}, c(2L, 4L, 2L), c(1, 2, 3))

# Compressed columns can have empty intervals, including at either end.
native(function(p, values) {
    y <- numeric(length(p) - 1L)
    for (j in seq_along(y)) {
        k <- p[j] + 1L
        while (k <= p[j + 1L]) {
            y[j] <- y[j] + values[k]
            k <- k + 1L
        }
    }
    list(y, j, k)
}, c(0L, 0L, 2L, 2L, 3L, 3L), c(3, 4, 5))

native(function(x) {
    for (i in seq_along(x)) break
    i
}, 1:3)

# A cached kernel can receive either a unique output or a shared one.
# Check the buffer identity as well as the values when tracing is available.
local({
    update <- function(x, keep) {
        y <- numeric(length(x))
        if (keep) old <- y
        trace <- capabilities("profmem")
        if (trace) before <- tracemem(y)
        for (i in seq_along(x)) y[i] <- y[i] + x[i]
        if (trace) {
            stopifnot(identical(before, tracemem(y)) == !keep)
            untracemem(y)
            if (keep) untracemem(old)
        }
        if (keep) stopifnot(identical(old, numeric(length(x))))
        y
    }
    g <- accelerate(update)
    x <- as.double(1:33)
    for (keep in c(FALSE, TRUE, FALSE)) stopifnot(identical(g(x, keep), x))
    stopifnot(counters(g)["kernels"] == 1, counters(g)["runs"] == 3,
              counters(g)["retries"] == 0)
})

# Preserve the dimensions of a partially filled matrix and leave its
# untouched rows at zero.
native(function(x) {
    y <- matrix(0, 17L, 3L)
    for (i in seq_along(x)) y[i, 2L] <- y[i, 2L] + x[i]
    y
}, c(1, 3, 4, 5))

# Short inputs are valid when an access can be skipped. No speculative
# length test should turn these native loops into retries.
native(function(x, y) {
    s <- 0
    for (i in seq_along(x)) {
        s <- s + y[i]
        if (i == 2L) break
    }
    list(s, i)
}, 1:5, c(4, 5))

native(function(x, y) {
    s <- 0
    for (i in seq_along(x)) {
        if (i > 2L) next
        s <- s + y[i]
    }
    s
}, 1:5, c(4, 5))

native(function(x, y) {
    s <- 0
    for (i in seq_along(x)) {
        if (i <= 2L && y[i] > 0) s <- s + y[i]
    }
    s
}, 1:5, c(4, 5))

# Changing the bounds or direction must check both endpoints again.
local({
    f <- function(x, a, b) {
        s <- 0
        for (i in a:b) s <- s + x[i]
        list(s, i)
    }
    g <- accelerate(f)
    x <- c(1, 4, 7, 9)
    for (pair in list(c(2L, 4L), c(4L, 2L), c(1L, 1L), c(5L, 1L),
                      c(1L, 5L), c(3L, 0L), c(0L, 3L), c(3L, 1L))) {
        a <- pair[1L]
        b <- pair[2L]
        stopifnot(identical(g(x, a, b), f(x, a, b)))
    }
    stopifnot(counters(g)["kernels"] == 1, counters(g)["runs"] == 4,
              counters(g)["retries"] == 4)
})

# Equal total lengths do not establish either dimension of a matrix.
local({
    f <- function(shape, x) {
        s <- 0
        for (j in seq_len(ncol(shape))) {
            for (i in seq_len(nrow(shape))) s <- s + x[i, j]
        }
        s
    }
    shape <- matrix(1:6, 2L)
    g <- native(f, shape, shape)
    for (nr in c(1L, 3L)) {
        x <- matrix(1:6, nr)
        stopifnot(inherits(try(g(shape, x), silent = TRUE), "try-error"))
    }
    larger <- matrix(1:12, 3L)
    stopifnot(identical(g(shape, larger), f(shape, larger)),
              counters(g)["kernels"] == 1, counters(g)["runs"] == 2,
              counters(g)["retries"] == 2)
})

# A counted while captures its limit afresh for each nonempty interval.
# Reuse the same kernel across empty columns and changing vector lengths.
local({
    f <- function(p, x) {
        y <- numeric(length(p) - 1L)
        for (j in seq_along(y)) {
            k <- p[j] + 1L
            total <- 0
            while (k <= p[j + 1L]) {
                total <- total + x[k]
                k <- k + 1L
            }
            y[j] <- total
        }
        list(y, k)
    }
    g <- native(f, c(0L, 0L, 2L, 2L, 4L), c(2, 4, 1, 3))
    for (x in list(numeric(), c(6), c(7, NA_real_), c(1, 2, 3))) {
        p <- c(0L, length(x), length(x))
        stopifnot(identical(g(p, x), f(p, x)))
    }
    x <- c(2, 4)
    p <- c(0L, 1L, 3L)
    stopifnot(identical(g(p, x), f(p, x)),
              counters(g)["kernels"] == 1, counters(g)["runs"] == 4,
              counters(g)["retries"] == 2)
})

native(function(x) {
    k <- length(x)
    total <- 0
    while (k > 0L) {
        total <- total + x[k]
        k <- k - 1L
    }
    list(total, k)
}, c(2, 4, 8))

native(function(x) {
    k <- 1L
    total <- 0
    while (k < length(x)) {
        total <- total + x[k]
        k <- k + 1L
    }
    list(total, k)
}, c(2, 4, 8))

# A changed limit, selector or counter requires the ordinary while test.
native(function(p) {
    k <- 1L
    while (k <= p[1L]) {
        p[1L] <- p[1L] - 1L
        k <- k + 1L
    }
    list(p, k)
}, c(7L, 2L))

native(function(p) {
    k <- 1L
    j <- 1L
    while (k <= p[j]) {
        j <- 2L
        k <- k + 1L
    }
    list(j, k)
}, c(7L, 2L))

native(function(x) {
    k <- 1L
    s <- 0
    while (k <= length(x)) {
        if (k == 2L) k <- k + 1L
        s <- s + x[k]
        k <- k + 1L
    }
    list(s, k)
}, c(1, 2, 3, 4))

options(old_mode)
