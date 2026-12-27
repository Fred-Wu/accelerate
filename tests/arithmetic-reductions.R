library(accelerate)

local({
    opts <- options(accelerate.numeric.mode = "strict", accelerate.threads = 2L)
    on.exit(options(opts))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    check <- function(f, g, ..., path = "simd_elements") {
        expected <- f(...)
        before <- stats(g)
        result <- g(...)
        d <- stats(g) - before
        stopifnot(same(result, expected), d["runs"] == 1, d["retries"] == 0,
                  (d[path] > 0) == paired)
        invisible(d)
    }
    # Exercise each term and running operation independently. Reversing
    # both expressions tests two independent operand-order decisions.
    ops <- c("+", "-", "*", "/")
    values <- function(n) {
        i <- seq_len(n * n)
        list(a = matrix(1, n, n), x = matrix(1 + (i %% 11) / 32, n),
             y = matrix(0.5 + (i %% 7) / 32, n))
    }
    small <- values(9L)
    big <- values(35L)
    for (reverse in c(FALSE, TRUE)) for (op in ops) for (inner in ops) {
        binary <- function(name, x, y) if (reverse) call(name, y, x) else call(name, x, y)
        step <- function(x, y) binary(op, quote(s), binary(inner, x, y))
        vector <- eval(bquote(function(x, y) {
            s <- 1
            for (i in seq_along(x)) s <- .(step(quote(x[i]), quote(y[i])))
            list(s, i)
        }))
        check(vector, accelerate(vector), c(small$x), c(small$y))
        columns <- eval(bquote(function(a, x, y) {
            for (j in seq_along(a)) {
                s <- 1
                for (k in seq_len(nrow(x))) s <- .(step(quote(x[k, j]), quote(y[k, j])))
                a[j] <- s
            }
            list(a, s, j, k)
        }))
        d <- check(columns, accelerate(columns), double(8L), small$x, small$y)
        if (paired) stopifnot(d["simd_elements"] == 8L * 9L)
        cells <- eval(bquote(function(a, x, y) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 1
                    for (k in seq_len(nrow(x))) s <- .(step(quote(x[k, i]), quote(y[k, j])))
                    a[i, j] <- s
                }
            list(a, s, i, j, k)
        }))
        g <- accelerate(cells)
        d <- check(cells, g, small$a, small$x, small$y, path = "reduction_tiles")
        stopifnot(d["packed_panels"] == 0)
        check(cells, g, big$a, big$x, big$y, path = "packed_panels")
    }

    # Every loop order of an indexed update. Division promotes both
    # narrow operands and must keep the denominator on the same side.
    n <- nrow(big$a)
    x <- matrix(seq_len(n * n) %% 3L + 1L, n)
    y <- matrix(TRUE, n, n)
    for (order in list(c("i", "j", "k"), c("j", "i", "k"), c("k", "i", "j"),
                       c("k", "j", "i"), c("j", "k", "i"), c("i", "k", "j"))) {
        body <- quote(a[i, j] <- y[k, j] / x[i, k] - a[i, j])
        for (id in rev(order)) body <- call("for", as.name(id), quote(seq_len(n)), body)
        f <- eval(bquote(function(a, x, y, n) {
            .(body)
            list(a, i, j, k)
        }))
        check(f, accelerate(f), big$a, x, y, n, path = "packed_panels")

        # Changing the depth on a cached call must retain the same
        # packing decision for each physical loop order and input type.
        depth <- switch(paste0(order, collapse = ""), ijk = 1L, jik = 1L,
                        ikj = 2L, jki = 4L, kji = 4L, kij = 8L)
        body <- quote(a[i, j] <- a[i, j] + x[i, k] * y[k, j])
        for (id in rev(order)) {
            count <- if (id == "k") quote(seq_len(d)) else quote(seq_len(m))
            body <- call("for", as.name(id), count, body)
        }
        f <- eval(bquote(function(a, x, y, m, d) {
            .(body)
            list(a, i, j, k)
        }))
        g <- accelerate(f)
        m <- 128L
        for (type in list(2L, TRUE, 2)) {
            a <- matrix(1, m, m)
            lhs <- matrix(type, m, 8L)
            rhs <- matrix(3, 8L, m)
            for (d in unique(c(8L, max(1L, depth - 1L), depth, 7L))) {
                delta <- check(f, g, a, lhs, rhs, m, d)
                stopifnot((delta["packed_panels"] > 0) == (paired && d >= depth))
            }
        }
    }

    # A saved factor with a shifted row origin also goes through the
    # rectangular planner. The first row must stay untouched.
    window <- function(a, x, y, d) {
        for (j in seq_len(ncol(a)))
            for (k in seq_len(d)) {
                v <- y[k, j]
                for (i in 2L:nrow(a)) a[i, j] <- a[i, j] + v * x[i, k]
            }
        list(a, v, i, j, k)
    }
    g <- accelerate(window)
    for (d in c(4L, 3L, 7L)) {
        delta <- check(window, g, matrix(0, 129L, 128L), matrix(2, 129L, 7L),
                       matrix(seq_len(7L * 128L), 7L), d)
        stopifnot((delta["packed_panels"] > 0) == (paired && d >= 4L))
    }

    # The same indexed expression uses a short fixed tile and a packed
    # rectangle on successive calls. The third row and fifth column have tails.
    for (op in ops) for (inner in ops) {
        term <- call(inner, quote(y[j, k]), quote(x[i, k]))
        step <- call(op, term, quote(a[i, j]))
        f <- eval(bquote(function(a, x, y) {
            for (k in seq_len(ncol(x)))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- .(step)
            list(a, i, j, k)
        }))
        g <- accelerate(f)
        check(f, g, small$a[1:3, 1:5], small$x[1:3, ], small$y[1:5, ], path = "fixed_updates")
        check(f, g, big$a, big$x, big$y, path = "packed_panels")
    }

    # Four-byte inputs use their own row, column and pass strides.
    # Change the cached layout from fixed to register and panel sizes,
    # then retry a late missing value and reuse the original kernel.
    for (tx in c(FALSE, TRUE)) for (ty in c(FALSE, TRUE)) {
        lhs <- if (tx) quote(x[k, i]) else quote(x[i, k])
        rhs <- if (ty) quote(y[j, k]) else quote(y[k, j])
        f <- eval(bquote(function(a, x, y, depth) {
            for (k in seq_len(depth))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- .(rhs) / .(lhs) - a[i, j]
            list(a, i, j, k)
        }))
        g <- accelerate(f)
        for (size in list(c(3L, 7L, 17L), c(1L, 7L, 19L), c(2L, 5L, 16L),
                          c(9L, 17L, 13L), c(41L, 43L, 23L), c(3L, 7L, 4097L))) {
            m <- size[1L]
            cols <- size[2L]
            depth <- size[3L]
            a <- matrix(1, m, cols)
            x <- matrix(seq_len(m * depth) %% 7L + 1L, m)
            y <- matrix(seq_len(cols * depth) %% 3L != 0L, depth)
            if (tx) x <- t(x)
            if (ty) y <- t(y)
            path <- if (m == 3L) "fixed_updates" else if (m <= 2L) "register_columns" else
                if (m == 41L) "packed_panels" else "update_panels"
            check(f, g, a, x, y, depth, path = path)
        }
        before <- stats(g)
        bad <- y
        bad[length(bad)] <- NA
        stopifnot(same(g(a, x, bad, depth), f(a, x, bad, depth)),
                  stats(g)["retries"] == before["retries"] + 1)
        check(f, g, a, x, y, depth, path = "fixed_updates")
        check(f, g, a, x, y * 1, depth, path = "fixed_updates")
    }

    # A transposed triangular fold uses completed columns as inputs.
    # Both the diagonal band and the rectangle must respect term order.
    across <- function(a, b) {
        for (j in seq_len(nrow(b)))
            for (k in seq_len(ncol(b))) {
                s <- b[j, k]
                for (i in seq_len(k - 1L)) s <- s - b[j, i] / a[k, i]
                b[j, k] <- s
            }
        list(b, i, j, k, s)
    }
    coeff <- matrix(2 + seq_len(83L * 83L) %% 7, 83L)
    rhs <- matrix(seq_len(71L * 83L) / 127, 71L)
    check(across, accelerate(across), coeff, rhs, path = "packed_panels")
    backward <- function(a, b) {
        n <- nrow(b)
        for (j in seq.int(ncol(b), 1L, by = -1L))
            for (k in seq.int(n, 1L, by = -1L)) {
                s <- b[k, j]
                if (k < n)
                    for (i in seq.int(n, k + 1L, by = -1L)) s <- s - b[i, j] / a[i, k]
                b[k, j] <- s
            }
        list(b, i, j, k, s)
    }
    check(backward, accelerate(backward), coeff, t(rhs), path = "packed_panels")
    pivot <- function(a, b) {
        for (k in seq_len(nrow(b) - 1L))
            for (j in seq_len(ncol(b))) {
                u <- b[k, j]
                for (i in (k + 1L):nrow(b)) b[i, j] <- b[i, j] + u / a[i, k]
            }
        list(b, i, j, k, u)
    }
    check(pivot, accelerate(pivot), coeff, t(rhs), path = "packed_panels")
    # The dependent band reads original storage in both directions.
    # The remainder of the panel reads packed doubles.
    for (f in list(across, backward, pivot)) {
        g <- accelerate(f)
        b <- if (identical(f, across)) rhs else t(rhs)
        for (x in list(matrix(as.integer(coeff), 83L), matrix(TRUE, 83L, 83L))) {
            check(f, g, x, b, path = "packed_panels")
            bad <- x
            bad[if (identical(f, backward)) 83L else 2L, if (identical(f, backward)) 82L else 1L] <- NA
            before <- stats(g)
            stopifnot(same(g(bad, b), f(bad, b)), stats(g)["retries"] == before["retries"] + 1)
            check(f, g, x, b, path = "packed_panels")
        }
    }
    guarded <- function(a, b) {
        for (k in seq_len(nrow(b) - 1L))
            for (j in seq_len(ncol(b))) {
                u <- b[k, j]
                if (u != 0)
                    for (i in (k + 1L):nrow(b)) b[i, j] <- b[i, j] + a[i, k] / u
            }
        list(b, i, j, k, u)
    }
    options(accelerate.numeric.mode = "ordered")
    rhs[, 1L] <- 0
    rhs[seq(1L, 71L, 3L), 2L] <- 0
    # Sparse panels have a higher work threshold without hardware FMA.
    fused <- accelerate(function(x, y) 1 - x * y)
    fma <- fused(rep(1 + 2^-27, 2L), rep(1 - 2^-27, 2L))[1L] != 0
    check(guarded, accelerate(guarded), coeff, t(rhs),
          path = if (fma) "packed_panels" else "simd_elements")
    options(accelerate.numeric.mode = "strict")

    # A zero strip is observable in a quotient. An input shared by
    # both axes need not produce symmetric results.
    ratios <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, j] / x[k, i]
                a[i, j] <- s
            }
        list(a, s, i, j, k)
    }
    g <- accelerate(ratios)
    check(ratios, g, big$a, big$x, path = "packed_panels")
    zeros <- big$x
    zeros[1L, ] <- 0
    before <- stats(g)
    stopifnot(same(g(big$a, zeros), ratios(big$a, zeros)),
              stats(g)["retries"] == before["retries"] + 1)
    check(ratios, g, big$a, big$x, path = "packed_panels")

    # An enclosing element loop can supply a missing broadcast value
    # after earlier panels have already written the private output.
    broadcast <- function(a, x, y) {
        for (u in y)
            for (k in seq_len(20L))
                for (j in seq_len(ncol(a)))
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] * u
        list(a, u, k, j, i)
    }
    g <- accelerate(broadcast)
    for (y in list(c(1L, 2L, 3L), c(TRUE, FALSE, TRUE))) {
        a <- matrix(1, 8L, 9L)
        x <- rep(2, nrow(a))
        check(broadcast, g, a, x, y, path = "update_panels")
        bad <- y
        bad[2L] <- NA
        before <- stats(g)
        stopifnot(same(g(a, x, bad), broadcast(a, x, bad)),
                  stats(g)["retries"] == before["retries"] + 1, all(a == 1))
        check(broadcast, g, a, x, y, path = "update_panels")
    }

    # A scalar seed still sees integer overflow before promotion. The
    # checked loop preserves R's warning and the location of its NA.
    narrow <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 1
                for (k in seq_len(ncol(x))) s <- s - (x[i, k] + y[k, j])
                a[i, j] <- s
            }
        a
    }
    run <- accelerate(narrow)
    x <- matrix(1L, n, n)
    y <- matrix(TRUE, n, n)
    x[n, n] <- .Machine$integer.max
    warnings <- function(f) {
        seen <- character()
        value <- withCallingHandlers(f(big$a, x, y), warning = function(w) {
            seen <<- c(seen, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, seen)
    }
    expected <- warnings(narrow)
    stopifnot(length(expected[[2L]]) == n, same(warnings(run), expected),
              stats(run)["packed_panels"] == 0)

    # A standalone call uses the same kernel and publishes the final
    # counters and scalar. Preserve the signs of infinite and zero values.
    local({
        n <- 65L
        x <- matrix(2, n, n)
        x[1L, 1L] <- -0
        x[2L, 1L] <- -Inf
        y <- matrix(1, n, n)
        a <- matrix(0, n, n)
        probe <- function() NULL
        body(probe) <- accelerate:::prepare_loop(quote(
            for (j in seq_len(n))
                for (i in seq_len(n)) {
                    s <- 1
                    for (k in seq_len(n)) s <- s / (x[i, k] / y[k, j])
                    a[i, j] <- s
                }), NULL, environment())
        eval(body(probe), envir = environment())
        stopifnot(same(a[1L, 1L], -Inf), same(a[2L, n], -0), same(s, 2^-n),
                  i == n, j == n, k == n, stats(probe)["retries"] == 0,
                  (stats(probe)["packed_panels"] > 0) == paired)
    })

    # Keep the seed, every pass, final counters, scaled store and
    # observable temporary over a depth boundary and a partial column.
    deep <- function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) {
                s <- 2
                for (k in seq_len(ncol(x))) s <- (y[j, k] - x[i, k]) / s
                v <- 2 * s
                a[i, j] <- v + a[i, j]
            }
        list(a, s, i, j, k, v)
    }
    g <- accelerate(deep)
    lhs <- matrix(rep(c(0L, 1L), length.out = n * 517L), n)
    rhs <- matrix(2, n, ncol(lhs))
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        check(deep, g, big$a, lhs, rhs, path = "packed_panels")
    }
    bad <- lhs
    bad[n, ncol(bad)] <- NA_integer_
    before <- stats(g)
    stopifnot(same(g(big$a, bad, rhs), deep(big$a, bad, rhs)),
              stats(g)["retries"] == before["retries"] + 1)
    check(deep, g, big$a, lhs, rhs, path = "packed_panels")
})
