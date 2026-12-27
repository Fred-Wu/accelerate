library(accelerate)

local({
    old <- options(accelerate.numeric.mode = "strict", accelerate.threads = 2L)
    on.exit(options(old))
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    counts <- function(g) accelerate:::loop_stats(g)[[1L]]
    same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)
    native <- function(g, calls) {
        s <- counts(g)
        stopifnot(s["runs"] == calls, s["kernels"] == 1, s["retries"] == 0)
    }

    # An empty for binds NULL. Skipping the entire statement leaves the
    # previous binding intact. Neither case executes any part of its body.
    direct <- function(x) {
        s <- -0
        for (v in x) s <- s - v
        list(s, v)
    }
    for (x in list(1:7, c(TRUE, FALSE), c(1, -0, 3))) {
        g <- accelerate(direct)
        for (v in list(x[0], x, x[0])) stopifnot(same(g(v), direct(v)))
        native(g, 3L)
    }
    i <- 12L
    s <- 3
    accelerate(for (i in seq_len(0L)) s <- s + i)
    stopifnot(is.null(i), identical(s, 3))
    accelerate(for (i in 1L:0L) s <- s + i)
    stopifnot(identical(i, 0L), identical(s, 4))

    # Sibling loops can rebind a counter in each iteration of a larger
    # loop. Only the last executed sequence supplies the visible binding.
    passes <- function(a, x) {
        i <- 88L
        j <- 0L
        while (j < ncol(a)) {
            j <- j + 1L
            for (i in seq_len(j - 1L)) a[i, j] <- a[i, j] - x[i]
            for (i in seq_along(x)) a[i, j] <- a[i, j] + x[i]
        }
        list(a, i, j)
    }
    g <- accelerate(passes)
    a <- matrix(seq_len(64L) / 8, 8L)
    x <- 1:8 / 4
    for (a in list(a[, 0L, drop = FALSE], a[, 1L, drop = FALSE], a))
        stopifnot(same(g(a, x), passes(a, x)))
    native(g, 3L)

    # A zero-row group still publishes the seed and the row counter.
    columns <- function(x, y) {
        i <- 11L
        s <- 17
        for (j in seq_len(ncol(x))) {
            s <- 3
            for (i in seq_len(nrow(x))) s <- s - x[i, j]
            y[j] <- s
        }
        list(y, i, j, s)
    }
    g <- accelerate(columns)
    for (n in c(0L, 1L, 9L)) for (m in c(0L, 1L, 4L, 9L)) {
        x <- matrix(as.double(seq_len(n * m)), n, m)
        y <- numeric(m)
        stopifnot(same(g(x, y), columns(x, y)))
    }
    native(g, 12L)
    if (packed) stopifnot(counts(g)["simd_elements"] > 0)
    # A vector has no ncol, even if the same kernel just saw a matrix.
    stopifnot(inherits(suppressWarnings(try(g(y, y), silent = TRUE)), "try-error"))

    # An unused argument must still see the caller's later assignment.
    # These two nests interchange the output and reduction axes.
    skipped <- list(
        function(a, x, n, p) {
            for (k in seq_len(nrow(x)))
                for (i in seq_len(n))
                    for (j in seq_len(p)) a[i, j] <- a[i, j] - x[k, i] * x[k, j]
            function() p
        },
        function(a, x, n, p) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(n))
                    for (k in seq_len(p)) a[i, j] <- a[i, j] + x[k, i] * x[k, j]
            function() p
        }
    )
    for (f in skipped) {
        g <- accelerate(f)
        p <- 8L
        later <- g(a, a, 0L, p)
        p <- 4L
        stopifnot(identical(later(), 4L))
        native(g, 1L)
    }

    # Numeric use of a NULL counter needs R's length-zero arithmetic.
    # The failed invocation must not publish an earlier counter value.
    reuse <- function(x) {
        s <- 0
        for (j in seq_len(2L)) {
            for (i in seq_len(j)) s <- s + i
            for (i in seq_along(x)) s <- s - x[i]
            s <- s + i
        }
        list(i, s)
    }
    g <- accelerate(reuse)
    for (x in list(c(1, 2), numeric(), c(2, 3)))
        stopifnot(same(g(x), reuse(x)))
    stopifnot(counts(g)["runs"] == 2, counts(g)["retries"] == 1)

    # The two loops can require different storage types for the same name.
    mixed <- function(x) {
        s <- 0
        for (j in seq_len(3L)) {
            for (i in seq_along(x)) s <- s + i
            for (i in x) s <- s - i
        }
        list(s, i)
    }
    h <- accelerate(mixed)
    for (input in list(1:8, x, 1:8)) stopifnot(same(h(input), mixed(input)))
    paths <- accelerate:::loop_stats(h)
    stopifnot(length(paths) == 3L, paths[[1L]]["runs"] == 2,
              paths[[2L]]["runs"] == 3, paths[[3L]]["runs"] == 3,
              Reduce(`+`, paths)["retries"] == 0)

    # A nested redefinition changes the enclosing R binding immediately.
    shadow <- function(x) {
        for (i in seq_len(length(x))) {
            for (i in seq_len(2L)) x[i] <- x[i] + 1
            x[i] <- x[i] * 2
        }
        list(i, x)
    }
    stopifnot(same(accelerate(shadow)(x), shadow(x)))
})

local({
    old <- options(accelerate.numeric.mode = "relaxed", accelerate.threads = 2L)
    on.exit(options(old))
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]

    # Exercise the same recurrence over each explicit traversal and storage
    # type. For term - s only the terms can be paired. The signs alternate.
    traversals <- list(
        quote(for (i in seq_len(n)) STEP),
        quote(for (i in 1L:n) STEP),
        quote(for (i in n:1L) STEP),
        quote(for (i in seq.int(n, 1L, by = -2L)) STEP),
        quote(for (i in seq(1L, n, by = 2L)) STEP),
        quote({i <- 1L; while (i <= n) {STEP; i <- i + 1L}}),
        quote({i <- 1L; repeat {if (i > n) break; STEP; i <- i + 1L}}),
        quote({i <- 1L; repeat {STEP; i <- i + 1L; if (i > n) break}})
    )
    n <- 65L
    y <- as.double(seq_len(n))
    for (cell in list(quote(x[i]), quote(x[i, 2L]), quote(x[2L, i]))) {
        for (op in list(quote(s - term), quote(term + s), quote(term - s),
                        quote(s * term), quote(s / term), quote(term / s))) {
            # Keep the divisor positive even with FALSE inputs.
            term <- if (op[[1L]] == as.name("/")) substitute(X + y[i], list(X = cell)) else
                substitute(X * y[i], list(X = cell))
            step <- substitute(s <- OP, list(OP = do.call(substitute, list(op, list(term = term)))))
            for (loop in traversals) {
                code <- do.call(substitute, list(loop, list(STEP = step)))
                f <- function(x, y, n) NULL
                body(f) <- substitute({s <- 17; LOOP; s}, list(LOOP = code))
                g <- accelerate(f)
                input <- seq_len(2L * n)
                for (x in list(input, input / 2, input %% 3L == 0L)) {
                    if (length(cell) == 3L) x <- x[seq_len(n)]
                    else dim(x) <- if (identical(cell[[3L]], quote(i))) c(n, 2L) else c(2L, n)
                    before <- stats(g)
                    stopifnot(identical(g(x, y, n), f(x, y, n)))
                    delta <- stats(g) - before
                    stopifnot(delta["runs"] == 1, delta["retries"] == 0)
                    if (packed) stopifnot(delta["simd_elements"] > 0)
                }
            }
        }
    }
    # Independent sums can split across workers. The accumulator seed
    # contributes once, and the last partial group retains its sign.
    add <- accelerate(function(x) {
        s <- 17
        for (i in seq_along(x)) s <- x[i] + s
        s
    })
    sub <- accelerate(function(x) {
        s <- 17
        for (i in seq_along(x)) s <- s - x[i]
        s
    })
    reverse <- accelerate(function(x) {
        s <- 17
        for (i in seq_along(x)) s <- x[i] - s
        s
    })
    x <- rep(1, 1048579L)
    stopifnot(add(x) == 17 + length(x), sub(x) == 17 - length(x), reverse(x) == -16,
              stats(reverse)["workers"] == 0, stats(add)["workers"] == stats(sub)["workers"])
})

local({
    old <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old))
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]

    # Both axes can read one matrix through different views. Exercise
    # the fixed rectangle, its padded fallback and reuse after a failure.
    gram <- function(a, x, n) {
        for (k in seq_len(nrow(x)))
            for (j in seq_len(n))
                for (i in seq_len(n)) a[i, j] <- a[i, j] - x[k, i] * x[k, j]
        a
    }
    for (n in 1:4) {
        g <- accelerate(gram)
        a <- diag(n)
        x <- matrix(seq_len(13L * n) / 13, 13L)
        bad <- x
        bad[13L, n] <- NA_real_
        for (b in list(x, bad, x))
            stopifnot(identical(g(a, b, n), gram(a, b, n), num.eq = FALSE))
        padded <- rbind(a, numeric(n))
        stopifnot(identical(g(padded, x, n), gram(padded, x, n), num.eq = FALSE),
                  stats(g)["fixed_updates"] == if (packed) 2 else 0,
                  stats(g)["runs"] == 3, stats(g)["retries"] == 1)
    }

    # All six loop permutations, including an empty middle or inner
    # sequence. Retain untouched bindings when the outer loop is empty.
    shapes <- list(c(3L, 5L, 7L), c(0L, 0L, 0L), c(0L, 5L, 7L), c(3L, 0L, 7L),
                   c(3L, 5L, 0L), c(1L, 1L, 1L), c(4L, 8L, 3L), c(5L, 17L, 9L))
    for (order in c("ijk", "jik", "ikj", "jki", "kij", "kji")) {
        code <- quote(a[i, j] <- y[j, k] * x[k, i] + a[i, j])
        limits <- list(i = quote(n), j = quote(m), k = quote(r))
        for (name in rev(strsplit(order, "")[[1L]]))
            code <- substitute(for (I in seq_len(N)) BODY,
                               list(I = as.name(name), N = limits[[name]], BODY = code))
        f <- function(a, x, y, n, m, r) NULL
        body(f) <- substitute({
            i <- 99L
            j <- 21L
            k <- 31L
            LOOPS
            list(a, i, j, k)
        }, list(LOOPS = code))
        g <- accelerate(f)
        for (d in shapes) {
            n <- d[1L]
            m <- d[2L]
            r <- d[3L]
            x <- matrix(seq_len(n * r) / 7, r, n)
            y <- matrix(seq_len(m * r) / 11, m, r)
            a <- matrix(1, n, m)
            stopifnot(identical(g(a, x, y, n, m, r), f(a, x, y, n, m, r), num.eq = FALSE))
        }
        stopifnot(stats(g)["runs"] == length(shapes), stats(g)["retries"] == 0)
    }
})

local({
    old <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old))
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    # Empty triangular boundaries at either end, including a descending
    # column traversal whose transformed stopping coordinate is zero.
    lower <- function(a, x) {
        for (i in nrow(a):1L)
            for (j in seq_len(i - 1L)) a[i, j] <- a[i, j] - x[j]
        list(a, i, j)
    }
    backward <- function(a, x) {
        for (i in seq_len(nrow(a))) {
            j <- i - 1L
            while (j >= 1L) {
                a[i, j] <- a[i, j] - x[j]
                j <- j - 1L
            }
        }
        list(a, i, j)
    }
    leading <- function(a, x) {
        for (i in seq_len(nrow(a))) {
            j <- 1L
            repeat {
                if (j >= i) break
                a[i, j] <- a[i, j] - x[j]
                j <- j + 1L
            }
        }
        list(a, i, j)
    }
    for (f in list(lower, backward, leading)) {
        g <- accelerate(f)
        for (n in c(1L, 16L, 257L)) {
            a <- diag(n)
            x <- as.double(seq_len(n))
            stopifnot(identical(g(a, x), f(a, x)))
        }
        stopifnot(stats(g)["runs"] == 3, stats(g)["update_panels"] > 0)
    }

    # The final pivot changes b but its empty row sequence must bind NULL.
    solve_upper <- function(a, b) {
        for (j in seq_len(ncol(b)))
            for (k in nrow(a):1L) {
                u <- b[k, j] / a[k, k]
                b[k, j] <- u
                for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
            }
        list(b, i, j, k, u)
    }
    a <- diag(257L) * 2
    a[upper.tri(a)] <- 1 / 256
    b <- matrix(seq_len(257L * 129L) / 7, 257L)
    g <- accelerate(solve_upper)
    stopifnot(identical(g(a, b), solve_upper(a, b), num.eq = FALSE),
              stats(g)["runs"] == 1, stats(g)["retries"] == 0)
    if (packed) stopifnot(stats(g)["packed_panels"] > 0)

    # A stepped counter and an ordinary count can have the same type.
    stepped <- function(x, n) {
        s <- 0
        for (k in seq_len(4L)) {
            for (i in seq.int(1L, n, by = 1L)) s <- s + x[i]
            for (i in seq_len(n)) s <- s - x[i]
        }
        list(s, i, k)
    }
    g <- accelerate(stepped)
    stopifnot(identical(g(x, n), stepped(x, n)), length(accelerate:::loop_stats(g)) == 1L,
              stats(g)["runs"] == 1)

    # Changes in storage and numerical mode must never permanently
    # disable a valid signature, even after a full cache.
    dot <- function(x, y) {
        s <- 1
        for (i in seq_along(x)) s <- s - x[i] * y[i]
        s
    }
    g <- accelerate(dot)
    y <- as.double(1:32)
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        for (x in list(y, 1:32, y > 4))
            stopifnot(identical(g(x, y), dot(x, y)))
    }
    stopifnot(stats(g)["runs"] == 9)
    y <- 1:32
    stopifnot(identical(g(x, y), dot(x, y)))
    before <- stats(g)
    stopifnot(identical(g(x, y), dot(x, y)), stats(g)["runs"] == 11,
              stats(g)["compile_seconds"] == before["compile_seconds"],
              stats(g)["retries"] == 0)
})
