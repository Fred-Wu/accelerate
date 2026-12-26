library(accelerate)

local({
    saved <- options(accelerate.numeric.mode = "strict", accelerate.threads = 1L)
    on.exit(options(saved))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)
    verify <- function(f, args, split = TRUE, packed = FALSE) {
        g <- accelerate(f)
        expected <- do.call(f, args)
        result <- do.call(g, args)
        st <- stats(g)
        stopifnot(same(result, expected), st["runs"] == 1, st["retries"] == 0,
                  st["distributed_reductions"] == as.integer(split),
                  (st["packed_panels"] > 0) == (paired && packed))
        g
    }

    product <- function(a, x, y, alpha, beta) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                a[i, j] <- alpha * s + beta * a[i, j]
            }
        list(a, i, j, k, s)
    }
    # Reuse one kernel across different layouts, zero reduction lengths,
    # complete panels, odd edges and a failing post-reduction guard.
    data <- function(m, n, k) {
        list(matrix(cos(seq_len(m * n)), m, n), matrix(sin(seq_len(m * k)), m, k),
             matrix(cos(seq_len(n * k)), k, n), 1.25, -0.25)
    }
    args <- data(39L, 41L, 37L)
    g <- verify(product, args, packed = TRUE)
    cached <- function(case, split) {
        before <- stats(g)
        stopifnot(same(do.call(g, case), do.call(product, case)),
                  (stats(g) - before)["distributed_reductions"] == as.integer(split))
    }
    cached(data(5L, 3L, 0L), FALSE)
    cached(data(39L, 41L, 1L), FALSE)
    # Below the packing thresholds the inner vector still fits.
    before <- stats(g)
    cached(data(8L, 17L, 9L), TRUE)
    delta <- stats(g) - before
    stopifnot(delta["packed_panels"] == 0, delta["scratch_bytes"] == 8 * 8)
    cached(data(55L, 46L, 35L), TRUE)
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 5)
    bad <- args
    bad[[1L]][39L, 41L] <- NA_real_
    before <- stats(g)
    stopifnot(same(do.call(g, bad), do.call(product, bad)),
              stats(g)["retries"] > before["retries"], same(do.call(g, args), do.call(product, args)))
    for (mode in c("ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode, accelerate.threads = 2L)
        before <- stats(g)
        stopifnot(isTRUE(all.equal(do.call(g, args), do.call(product, args), tolerance = 1e-11)))
        delta <- stats(g) - before
        stopifnot(delta["runs"] == 1L, delta["retries"] == 0L, delta["distributed_reductions"] == 1L,
                  (delta["packed_panels"] > 0L) == paired)
    }
    options(accelerate.numeric.mode = "strict")

    # Reversed factors, transposed inputs and a triangular domain. The
    # original reduction value and every local remain observable on exit.
    triangular <- function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(i)) {
                s <- -0.5
                for (k in seq_len(nrow(x))) s <- s - y[j, k] * x[k, i]
                z <- abs(s) + i
                a[i, j] <- z / (j + 1) - s
            }
        list(a, i, j, k, s, z)
    }
    square <- data(43L, 43L, 39L)
    verify(triangular, list(square[[1L]], t(square[[2L]]), t(square[[3L]])), packed = TRUE)
    counted_triangle <- function(a, x) {
        for (j in seq_len(ncol(a))) {
            i <- 1L
            while (i <= j) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[i, k] * x[k, j]
                a[i, j] <- s / 2
                i <- i + 1L
            }
        }
        list(a, i, j, k, s)
    }
    verify(counted_triangle, list(square[[1L]], square[[1L]]), packed = TRUE)

    # A range or explicit sequence spanning a triangle has the same
    # footprint as a count. Braces can group any of the statements.
    grouped <- function(a, x) {
        for (j in 1:ncol(a))
            for (i in 1:j) {
                { s <- 0 }
                { for (k in 1:ncol(x)) s <- s + x[i, k] * x[j, k] }
                a[i, j] <- s + a[i, j]
            }
        a
    }
    wide <- list(matrix(1, 264L, 264L), matrix(2, 264L, 8L))
    verify(grouped, wide, packed = TRUE)
    explicit <- grouped
    body(explicit)[[2L]][[4L]][[3L]] <- quote(seq.int(1L, j, by = 1L))
    verify(explicit, wide, packed = TRUE)

    # At a zero singleton seq.int returns the 'to' endpoint. Away
    # from zero the type follows 'from', even with a double unit step.
    for (limit in list(0L, 0, 40L, 40)) {
        shift <- 40L - as.integer(limit)
        edge <- eval(bquote(function(a, x) {
            for (j in .(1L - shift):.(40L - shift))
                for (i in seq.int(j, .(limit), 1)) {
                    s <- 0
                    for (k in 1:40)
                        s <- s + x[i + .(shift), k] * x[k, j + .(shift)]
                    a[i + .(shift), j + .(shift)] <- s
                }
            list(a, i, j, k, s)
        }))
        h <- accelerate(edge)
        values <- rep(square[1L], 2L)
        stopifnot(same(do.call(h, values), do.call(edge, values)),
                  (stats(h)["packed_panels"] > 0) == (paired && !identical(limit, 0)))
    }

    # A descending diagonal traversal can reuse the final k only when
    # every reduction ends at the same index.
    diagonal <- function(a, x) {
        for (i in seq.int(nrow(a), 1L, by = -1L)) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k]
            a[i, i] <- s / k + a[i, i]
        }
        list(a, i, s, k)
    }
    prefix <- function(a, x) {
        for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(i)) s <- s + x[i, k]
            a[i, i] <- s / k + a[i, i]
        }
        list(a, i, s, k)
    }
    verify(diagonal, square[1:2])

    # The active diagonal fits in one vector for either aspect ratio.
    rectangular <- function(a, x) {
        for (j in seq_len(ncol(x))) {
            s <- 0
            for (k in seq_len(nrow(x))) s <- s + x[k, j]
            a[j, j] <- s + a[j, j]
        }
        list(a, j, k, s)
    }
    x <- matrix(sin(seq_len(256L * 50L)), 256L)
    a <- matrix(0, 1000L, 50L)
    h <- verify(rectangular, list(a, x))
    inputs <- list(t(a), x)
    stopifnot(same(do.call(h, inputs), do.call(rectangular, inputs)),
              stats(h)["kernels"] == 1, stats(h)["distributed_reductions"] == 2,
              stats(h)["scratch_bytes"] == 2 * 50 * 8)

    # A write-only result can hold the reduction in either store order.
    for (first in c(TRUE, FALSE)) {
        stores <- list(quote(a[j] <- 2 * s), quote(b[j] <- b[j] + s))
        if (!first) stores <- rev(stores)
        outputs <- eval(bquote(function(a, b, x) {
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, j]
                .(stores[[1L]])
                .(stores[[2L]])
            }
            list(a, b, j, k, s)
        }))
        h <- verify(outputs, list(numeric(50L), cos(1:50), x))
        stopifnot(stats(h)["scratch_bytes"] == 0)
    }
    verify(prefix, list(square[[1L]], square[[1L]]), split = FALSE)

    counted <- function(a, x, y) {
        for (j in seq_len(ncol(a))) {
            i <- 0L
            repeat {
                if (i >= nrow(a)) break
                i <- i + 1L
                s <- 0
                k <- 1L
                while (k <= ncol(x)) {
                    s <- s + x[i, k] * y[k, j]
                    k <- k + 1L
                }
                a[i, j] <- s / (1 + abs(a[i, j]))
            }
        }
        list(a, i, j, k, s)
    }
    h <- verify(counted, args[1:3], packed = TRUE)
    empty <- data(2L, 3L, 0L)[1:3]
    stopifnot(same(do.call(h, empty), do.call(counted, empty)))

    # A shifted while window must stay empty when its reset exceeds
    # the bound. A colon expression would visit a descending interval.
    window <- function(a, x, y, start) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                k <- start
                while (k <= ncol(x)) {
                    s <- s + x[i, k] * y[k, j]
                    k <- k + 1L
                }
                a[i, j] <- s / 2
            }
        list(a, i, j, k, s)
    }
    h <- verify(window, c(args[1:3], 2L), packed = TRUE)
    for (start in c(38L, 37L, 3L)) {
        inputs <- c(args[1:3], start)
        before <- stats(h)
        stopifnot(same(do.call(h, inputs), do.call(window, inputs)))
        delta <- stats(h) - before
        stopifnot(delta["kernels"] == 0, delta["runs"] == 1,
                  delta["distributed_reductions"] == as.integer(start == 3L),
                  (delta["packed_panels"] > 0) == (paired && start == 3L))
    }

    # Decreasing inductions keep their evaluation order, including
    # whether the step occurs before or after the reduction update.
    countdowns <- list(
        quote(while (k >= 1L) {
            s <- s + x[i, k] * y[k, j]
            k <- k - 1L
        }),
        quote(repeat {
            if (k <= 0L) break
            k <- k - 1L
            s <- s + x[i, k + 1L] * y[k + 1L, j]
        }),
        quote(repeat {
            s <- s + x[i, k] * y[k, j]
            k <- k - 1L
            if (k == 0L) break
        })
    )
    for (loop in countdowns) {
        reverse <- eval(bquote(function(a, x, y, n) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 0
                    k <- n
                    .(loop)
                    a[i, j] <- s / 2 + k
                }
            list(a, i, j, k, s)
        }))
        h <- verify(reverse, c(args[1:3], 37L))
        # The post-tested equality loop requires a positive start.
        start <- if (identical(loop[[1L]], as.name("while"))) 0L else 1L
        inputs <- c(args[1:3], start)
        stopifnot(same(do.call(h, inputs), do.call(reverse, inputs)),
                  stats(h)["runs"] == 2, stats(h)["distributed_reductions"] == 1)
    }

    # The last visited index can fall short of the upper bound.
    # Both a forwarded load and the counter remain observable.
    stepped_count <- function(a, x, d) {
        for (i in seq_along(a)) {
            s <- 0
            k <- 1L
            while (k <= nrow(x)) {
                v <- x[k, i]
                s <- s + v
                k <- k + d
            }
            a[i] <- s / 2 + k + v
        }
        list(a, i, k, v, s)
    }
    inputs <- list(numeric(37L), args[[2L]])
    h <- verify(stepped_count, c(inputs, 2L))
    for (d in c(3L, 5L, 8L)) {
        call <- c(inputs, d)
        stopifnot(same(do.call(h, call), do.call(stepped_count, call)))
    }
    stopifnot(stats(h)["runs"] == 4, stats(h)["distributed_reductions"] == 4)
    equality <- function(a, x, d, start, end) {
        for (i in seq_along(a)) {
            s <- 0
            k <- start
            while (k != end) {
                s <- s + x[k, i]
                k <- k + d
            }
            a[i] <- s / 2
        }
        list(a, i, k, s)
    }
    h <- verify(equality, c(inputs, -2L, 39L, 1L))
    call <- c(inputs, 3L, 1L, 40L)
    stopifnot(same(do.call(h, call), do.call(equality, call)),
              stats(h)["distributed_reductions"] == 2)

    # The outer counter arrives from R. Recheck its value on cache hits.
    # A changed start can keep the inner split without packing.
    # seq.int with a unit double step still binds integral indices.
    outer <- function(a, x, y, j) {
        while (j < ncol(a)) {
            j <- j + 1L
            for (i in seq.int(1L, nrow(a), by = 1)) {
                s <- 0
                for (k in seq.int(1L, ncol(x), by = 1)) s <- s + x[i, k] * y[k, j]
                a[i, j] <- s + a[i, j]
            }
        }
        list(a, i, j, k, s)
    }
    h <- verify(outer, c(args[1:3], 0L), packed = TRUE)
    for (start in c(1L, 0L)) {
        inputs <- c(args[1:3], start)
        before <- stats(h)
        stopifnot(same(do.call(h, inputs), do.call(outer, inputs)))
        delta <- stats(h) - before
        stopifnot(delta["runs"] == 1, delta["kernels"] == 0,
                  delta["distributed_reductions"] == 1L,
                  (delta["packed_panels"] > 0) == (paired && start == 0L))
    }
    shifted <- function(a, x) {
        for (j in seq_len(length(a) - 1L)) {
            s <- j + 0
            for (i in seq_len(nrow(x))) s <- s + x[i, j]
            a[j + 1L] <- s / 2
        }
        list(a, j, i, s)
    }
    verify(shifted, list(numeric(9L), matrix(1, 8L, 8L)))
    strided <- function(a, x, d) {
        for (j in seq.int(1L, length(a), by = d)) {
            s <- 0
            for (k in seq_len(nrow(x))) s <- s + x[k, j]
            a[j] <- s / 2
        }
        list(a, j, k, s)
    }
    values <- list(numeric(37L), args[[2L]])
    for (steps in list(c(2L, 1L, 5L), c(2, 3, 5))) {
        h <- verify(strided, c(values, steps[1L]))
        for (step in steps[-1L]) {
            inputs <- c(values, step)
            stopifnot(same(do.call(h, inputs), do.call(strided, inputs)))
        }
        stopifnot(stats(h)["kernels"] == 1, stats(h)["distributed_reductions"] == 3)
    }
    # Scaling the subscript gives whole addresses for fractional steps.
    # Only whole steps can select the distributed traversal.
    descending <- function(a, d) {
        for (i in seq(16L, 1L, by = -d)) {
            s <- 0
            for (k in 1:32) s <- s + k
            a[2 * i] <- s / 2
        }
        list(a, i, k, s)
    }
    a <- numeric(32L)
    h <- verify(descending, list(a, 2))
    for (d in c(0.5, 3, 1.5, 1)) {
        before <- stats(h)
        stopifnot(same(h(a, d), descending(a, d)))
        delta <- stats(h) - before
        stopifnot(delta["runs"] == 1, delta["kernels"] == 0,
                  delta["distributed_reductions"] == as.integer(d == trunc(d)))
    }

    # A logical matrix holds each reduction exactly once. A changed
    # physical pitch can make the consumer revisit earlier output cells.
    flat <- function(a, x, y, pitch) {
        for (j in seq_len(ncol(y)))
            for (i in seq_len(nrow(x))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k] * y[k, j]
                p <- (j - 1L) * pitch + i
                a[p] <- s / 2 + a[p]
            }
        list(a, i, j, k, s, p)
    }
    values <- list(as.vector(args[[1L]]), args[[2L]], args[[3L]])
    h <- verify(flat, c(values, 39L), packed = TRUE)
    overlap <- c(values, 38L)
    stopifnot(same(do.call(h, overlap), do.call(flat, overlap)),
              stats(h)["runs"] == 2, stats(h)["distributed_reductions"] == 2)

    # Either edge can be the lower bound on a cache hit.
    reversed_output <- function(a, x, start) {
        for (i in start:32L) {
            s <- 0
            for (k in seq_len(nrow(x))) s <- s + x[k, i]
            a[41L - i] <- s / 2
        }
        list(a, i, k, s)
    }
    inputs <- list(numeric(40L), square[[2L]])
    h <- verify(reversed_output, c(inputs, 1L))
    for (start in c(39L, 5L)) {
        before <- stats(h)
        call <- c(inputs, start)
        stopifnot(same(do.call(h, call), do.call(reversed_output, call)))
        delta <- stats(h) - before
        stopifnot(delta["runs"] == 1, delta["kernels"] == 0,
                  delta["distributed_reductions"] == 1,
                  delta["scratch_bytes"] == 8 * (abs(start - 32L) + 1))
    }

    aligned <- function(a, x) {
        for (j in 1:40) for (i in 1:40) {
            s <- 0
            for (k in 1:40) s <- s + x[i + 1L, k] * x[k, j + 2L]
            a[i + 1L, j + 2L] <- s / 2
        }
        list(a, i, j, k, s)
    }
    h <- verify(aligned, rep(square[1L], 2L), packed = TRUE)
    stopifnot(stats(h)["scratch_bytes"] == 0)

    # A direct store at a different offset can consume a private
    # packed product. The second layout needs one row of padding.
    for (source in list(FALSE, TRUE)) {
        translated <- eval(bquote(function(a, x) {
            for (j in seq_len(ncol(a))) for (i in 1:40) {
                s <- 0
                for (k in 1:40) s <- s + x[.(if (source) quote(i + 1L) else quote(i)), k] * x[k, j]
                a[.(if (source) quote(i) else quote(i + 1L)), j] <- s
            }
            list(a, i, j, k, s)
        }))
        a <- matrix(0, if (source) 40L else 41L, 40L)
        h <- verify(translated, list(a, square[[1L]]), packed = TRUE)
        stopifnot(stats(h)["scratch_bytes"] == 8 * 40 * (40 + source))
    }

    # Private coordinates start at one. R indices and the returned
    # counters keep their own origins, including a negative start.
    offset <- function(a, x, y) {
        for (j in 0:(ncol(y) - 1L))
            for (i in -2L:(nrow(x) - 3L)) {
                s <- 0
                for (k in 0:(ncol(x) - 1L))
                    s <- s + x[i + 3L, k + 1L] * y[k + 1L, j + 1L]
                a[j * nrow(x) + i + 3L] <- s / 2
            }
        list(a, i, j, k, s)
    }
    h <- verify(offset, values, packed = TRUE)
    stopifnot(stats(h)["scratch_bytes"] == length(values[[1L]]) * 8)
    # The two factors must agree on the offset of the reduction axis.
    misaligned <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in 1:(ncol(x) - 1L))
                    s <- s + x[i, k] * y[k + 1L, j]
                a[i, j] <- s
            }
        list(a, i, j, k, s)
    }
    verify(misaligned, args[1:3], split = FALSE)

    # A fixed edge can lie outside either end of the enclosing interval.
    # The logical layout must include it in both traversal directions.
    for (extent in list(quote(2:39), quote(39:2))) {
        for (triangle in list(quote(1:j), quote(j:40))) {
            shifted_triangle <- eval(bquote(function(a) {
                for (j in .(extent)) for (i in .(triangle)) {
                    s <- 0
                    for (k in 1:40) s <- s + k
                    a[(j - 1L) * 40L + i] <- s + 1
                }
                list(a, i, j, k, s)
            }))
            h <- verify(shifted_triangle, list(numeric(1600L)))
            stopifnot(stats(h)["scratch_bytes"] == 38 * 39 * 8)
        }
    }

    # The injective assignment reads its own initial value. A reset
    # before the seed is independent of that read.
    seeded <- function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                k <- 1L
                s <- a[i, j]
                while (k <= ncol(x)) {
                    s <- s + x[i, k] * y[k, j]
                    k <- k + 1L
                }
                a[i, j] <- s / 2
            }
        list(a, i, j, k, s)
    }
    verify(seeded, args[1:3], packed = TRUE)
    # Preserve private factor loads at the final reduction index.
    # With no terms, neither factor binding changes.
    factors <- function(a, x, y) {
        v <- -3
        w <- -5
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                k <- 1L
                while (k < ncol(x) + 1L) {
                    v <- x[i, k]
                    w <- y[k, j]
                    s <- s + v * w
                    k <- k + 1L
                }
                a[i, j] <- s / 2 + v - w
            }
        list(a, i, j, s, k, v, w)
    }
    h <- verify(factors, args[1:3], packed = TRUE)
    empty <- data(3L, 5L, 0L)[1:3]
    stopifnot(same(do.call(h, empty), do.call(factors, empty)),
              stats(h)["runs"] == 2, stats(h)["distributed_reductions"] == 1)

    # Separate rounding makes the product equal to 2^54. A fused
    # subtraction would instead reduce the iteration count to zero.
    rounded_count <- function(a, x, d) {
        v <- -3
        for (i in seq_along(a)) {
            s <- 0
            for (k in seq_len(((134217729 * 134217727 - 18014398509481984) + 1) * d)) {
                v <- x[i]
                s <- s + v
            }
            a[i] <- s + v
        }
        list(a, v, k)
    }
    rounded_origin <- function(a, x) {
        for (i in ((134217729 * 134217727 - 18014398509481984) + 1):32L) {
            s <- 0
            for (k in 1:40) s <- s + x[k, i]
            a[33L - i] <- s / 2
        }
        list(a, i, k, s)
    }
    a <- numeric(3L)
    x <- c(1, 2, 3)
    for (mode in c("ordered", "relaxed", "strict")) {
        options(accelerate.numeric.mode = mode)
        h <- verify(rounded_origin, list(numeric(32L), matrix(1, 40L, 32L)))
        stopifnot(stats(h)["scratch_bytes"] == 32 * 8)
        h <- verify(rounded_count, list(a, x, 4))
        for (d in c(0, 1, 4)) {
            before <- stats(h)
            stopifnot(same(h(a, x, d), rounded_count(a, x, d)))
            delta <- stats(h) - before
            stopifnot(delta["runs"] == 1, delta["kernels"] == 0,
                      delta["distributed_reductions"] == as.integer(d == 4))
        }
    }

    # A shifted index has the same packed layout as its inline form.
    # Its final binding retains the type chosen by R arithmetic.
    for (shift in list(1L, 1)) {
        shifted_index <- eval(bquote(function(a, x, y) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 0
                    for (k in 0:(ncol(x) - 1L)) {
                        p <- k + .(shift)
                        s <- s + x[i, p] * y[p, j]
                    }
                    a[i, j] <- s / 2
                }
            list(a, s, i, j, k, p)
        }))
        verify(shifted_index, args[1:3], packed = TRUE)
    }

    # The same private index feeds both a nested load and the result.
    indirect <- function(a, x, ix) {
        for (i in seq_along(a)) {
            s <- 0
            for (k in seq_along(ix)) {
                p <- ix[k]
                q <- ix[p]
                s <- s + x[q, i] - x[p, i]
            }
            a[i] <- s / 2 + p
        }
        list(a, i, k, p, q, s)
    }
    inputs <- list(numeric(37L), args[[2L]], c(39:2, 39L))
    h <- verify(indirect, inputs)
    inputs[[3L]][9L] <- NA_integer_
    stopifnot(same(do.call(h, inputs), do.call(indirect, inputs)),
              stats(h)["retries"] == 1)

    cross <- function(a, x) {
        for (i in seq_len(length(a) - 1L)) {
            s <- a[i]
            for (k in seq_len(ncol(x))) s <- s + x[i, k]
            a[i + 1L] <- s / 2
        }
        a
    }
    verify(cross, list(numeric(40), args[[2L]]), split = FALSE)
    shallow <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i, k]
                a[i, j] <- s + a[i, j]
            }
        a
    }
    verify(shallow, list(args[[1L]], args[[2L]][, 1:2]), split = FALSE)

    # Reuse the same kernel as the reduction grows from a single
    # term through a vector traversal to a complete matrix traversal.
    for (result in list(quote(s + j), quote(s + a[i, j]))) {
        depth <- eval(bquote(function(a, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    s <- 0
                    for (k in seq_len(nrow(x))) s <- s + x[k, i]
                    a[i, j] <- .(result)
                }
            list(a, i, j, k, s)
        }))
        a <- matrix(0, 100L, 5L)
        h <- verify(depth, list(a, matrix(1, 1L, 100L)), split = FALSE)
        for (n in c(8L, 40L)) {
            x <- matrix(sin(seq_len(n * 100L)), n)
            before <- stats(h)
            stopifnot(same(h(a, x), depth(a, x)))
            delta <- stats(h) - before
            bytes <- if (identical(result, quote(s + j))) 0 else if (n == 8L) 800 else 4000
            stopifnot(delta["kernels"] == 0, delta["runs"] == 1, delta["retries"] == 0,
                      delta["scratch_bytes"] == bytes, delta["distributed_reductions"] == 1)
        }
    }

    # Both branches replace the same cell. The seed and the loop
    # counter must survive a separate pass through the conditional.
    conditional <- function(a, x, y, n) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                k <- 1L
                while (k <= n) {
                    s <- s + x[i, k] * y[k, j]
                    k <- k + 1L
                }
                if (s > 0) a[i, j] <- s / 2 else a[i, j] <- 0
            }
        list(a, i, j, k, s)
    }
    h <- verify(conditional, c(args[1:3], 37L), packed = TRUE)
    stopifnot(stats(h)["scratch_bytes"] == 0)
    for (n in c(0L, -1L)) {
        empty <- c(args[1:3], n)
        before <- stats(h)
        stopifnot(same(do.call(h, empty), do.call(conditional, empty)))
        delta <- stats(h) - before
        stopifnot(delta["runs"] == 1, delta["retries"] == 0, delta["distributed_reductions"] == 0)
    }

    # A skipped enclosing branch must leave private storage unallocated.
    optional <- function(a, flag) {
        for (q in 1:1)
            if (flag) for (i in seq_along(a)) {
                s <- 0
                for (k in 1:8) s <- s + k
                a[i] <- s + a[i]
            }
        a
    }
    v <- numeric(10000L)
    h <- verify(optional, list(v, FALSE), split = FALSE)
    stopifnot(stats(h)["scratch_bytes"] == 0, identical(h(v, TRUE), v + 36),
              identical(h(v, FALSE), v), stats(h)["scratch_bytes"] == 8 * length(v),
              stats(h)["runs"] == 3, stats(h)["distributed_reductions"] == 1)

    # Logical and integer intermediates must keep their type, including
    # when the output is double. Test a strided reduction and vector result.
    columns <- function(a, x) {
        for (j in seq_along(a)) {
            s <- 0L
            for (i in seq.int(1L, nrow(x), by = 2L)) s <- s + x[i, j]
            a[j] <- a[j] - s / 3
        }
        list(a, s, i, j)
    }
    verify(columns, list(numeric(9L), matrix(seq_len(99L), 11L)))
    logicals <- function(a, x) {
        for (j in seq_along(a)) {
            s <- TRUE
            for (i in seq_len(nrow(x))) s <- s & x[i, j]
            a[j] <- !s
        }
        list(a, s)
    }
    verify(logicals, list(logical(9L), matrix(seq_len(99L) %% 7L > 0, 11L)))

    # A later iteration reads an earlier result. Splitting would change
    # the matrix used by the next dot product, even for disjoint stores.
    dependent <- function(a, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(a))) s <- s + a[i, k] * y[k, j]
                a[i, j] <- s / 64
            }
        a
    }
    verify(dependent, list(square[[1L]], square[[1L]]), split = FALSE)
    repeated <- function(a, x, index) {
        for (i in index) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i, k]
            a[i] <- a[i] + s
        }
        list(a, s, i, k)
    }
    verify(repeated, list(numeric(39), args[[2L]], c(2L, 1L, 2L)), split = FALSE)

    # Entry bounds cannot size a logical temporary after an outer write.
    changing <- function(a, n) {
        for (q in 1:2) {
            n <- n + 1L
            for (i in seq_len(n)) {
                s <- 0
                for (k in 1:8) s <- s + k
                p <- i
                a[p] <- s + a[p]
            }
        }
        list(a, n, i, s, p)
    }
    verify(changing, list(numeric(6), 4L), split = FALSE)

    shifted_limits <- function(a, n, depth) {
        for (j in seq_len(n - 1L)) {
            s <- 0
            for (k in seq_len(depth - 1L)) s <- s + k
            a[j] <- a[j] + s
        }
        a
    }
    v <- numeric(1000L)
    h <- verify(shifted_limits, list(v, 1001L, 1L), split = FALSE)
    stopifnot(stats(h)["scratch_bytes"] == 0, identical(h(v, 1001L, 9L), v + 36),
              stats(h)["distributed_reductions"] == 1, stats(h)["scratch_bytes"] == 8000,
              stats(h)["kernels"] == 1, stats(h)["retries"] == 0)

    # While limits can change sign across one distributed traversal.
    varying <- function(a, x) {
        for (j in seq_along(a)) {
            s <- 0
            k <- 1L
            while (k <= j - 2L) {
                s <- s + x[k]
                k <- k + 1L
            }
            a[j] <- s / 2 + k
        }
        list(a, s, k, j)
    }
    verify(varying, list(numeric(50L), rep(1, 50L)))
    # A bound can overflow before it is compared with the counter.
    # Compare both conditions in the current R locale.
    leading <- function(a, n) {
        for (i in seq_along(a)) {
            s <- 0
            k <- 0L
            while (k <= n[i] - 1L) {
                k <- k + 1L
                s <- s + k
            }
            a[i] <- s * 2
        }
        list(a, k)
    }
    trailing <- function(a, n) {
        for (i in seq_along(a)) {
            s <- 0
            k <- 1L
            while (k < n[i] + 1L) {
                s <- s + k
                k <- k + 1L
            }
            a[i] <- s * 2
        }
        list(a, k)
    }
    conditions <- function(fun, n) {
        force(n)
        a <- numeric(length(n))
        warnings <- character()
        result <- tryCatch(withCallingHandlers(fun(a, n), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        }), error = conditionMessage)
        list(warnings, result)
    }
    # Forwarded integer operations must still check each intermediate.
    checked <- function(a, n) {
        for (i in seq_along(a)) {
            s <- 0
            for (k in 1:8) {
                p <- k + n[i]
                s <- s + p
            }
            a[i] <- s / 2
        }
        list(a, p, s, k)
    }
    h <- verify(checked, list(numeric(2L), c(1L, 2L)))
    input <- c(1L, .Machine$integer.max - 7L)
    expected <- conditions(checked, input)
    stopifnot(length(expected[[1L]]) == 1L, identical(conditions(h, input), expected),
              stats(h)["retries"] == 1)

    for (fun in list(leading, trailing)) {
        h <- verify(fun, list(numeric(3L), c(4L, 0L, -3L)))
        bound <- if (identical(fun, leading)) -.Machine$integer.max else .Machine$integer.max
        input <- c(4L, bound)
        expected <- conditions(fun, input)
        stopifnot(length(expected[[1L]]) == 1L, is.character(expected[[2L]]),
                  identical(conditions(h, input), expected), stats(h)["retries"] == 1)
    }
    invariant <- function(a, n) {
        for (i in seq_along(a)) {
            s <- 0
            k <- 1L
            while (k <= n[1L]) {
                s <- s + k
                k <- k + 1L
            }
            a[i] <- s * 2
        }
        list(a, k)
    }
    verify(invariant, list(numeric(64), -1L))

    # A failed entry test must leave the default argument missing.
    untouched <- function(a, n, j = 1L) {
        while (j <= n[1L]) {
            s <- 0
            for (k in 1:8) s <- s + k
            a[j] <- s / 2
            j <- j + 1L
        }
        list(a, missing(j), j)
    }
    guarded <- function(a, n, j = 0L) {
        repeat {
            if (j >= n[1L]) break
            j <- j + 1L
            s <- 0
            for (k in 1:8) s <- s + k
            a[j] <- s / 2
        }
        list(a, missing(j), j)
    }
    for (fun in list(untouched, guarded)) {
        v <- numeric(10L)
        h <- verify(fun, list(v, 0L), split = FALSE)
        stopifnot(same(h(v, 10L), fun(v, 10L)), same(h(v, 0L), fun(v, 0L)),
                  stats(h)["runs"] == 3, stats(h)["distributed_reductions"] == 1)
    }
    # Two ordered rank-one terms share the same reduction axis.
    paired_terms <- function(result) eval(bquote(function(a, x, y) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) {
                    s <- s + x[i, k] * y[j, k]
                    s <- s + y[i, k] * x[j, k]
                }
                a[i, j] <- .(result)
            }
        list(a, s, i, j, k)
    }))
    inputs <- list(square[[1L]], square[[2L]], t(square[[3L]]))
    verify(paired_terms(quote(s / 2)), inputs, packed = TRUE)
    h <- verify(paired_terms(quote(s)), inputs, split = FALSE, packed = TRUE)
    stopifnot(stats(h)["scratch_bytes"] == 0)

    # Direct and indirect addresses cover the same inner domain.
    # A later assignment cannot change the source of an earlier index.
    for (store in list(quote(a[j] <- a[j] + s),
                       quote({ p <- j; a[p] <- a[p] + s; p <- q }),
                       quote({
                           if (j <= 25L) u <- j else u <- 51L - j
                           p <- u
                           a[p] <- a[p] + s
                       }))) {
        repeated_sweep <- eval(bquote(function(a, x) {
            for (q in 1:2)
                for (j in seq_along(a)) {
                    s <- 0
                    for (k in seq_len(nrow(x))) s <- s + x[k, j]
                    .(store)
                }
            list(a, s, k, j, q)
        }))
        h <- verify(repeated_sweep, list(numeric(50L), matrix(1, 256L, 50L)))
        stopifnot(stats(h)["scratch_bytes"] == 400)
    }

    # The index depends on the sweep, but both sweeps can still
    # address the same cells. A cache hit may fit only one sweep.
    alternating <- function(a, x) {
        for (q in 1:2)
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, j]
                if (q == 1L) p <- j else p <- 51L - j
                a[p] <- a[p] + s
            }
        list(a, s, k, j, q, p)
    }
    sparse_matrix <- function(a, x) {
        for (q in 1:2)
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, j]
                a[j, q] <- a[j, q] + s
            }
        list(a, s, k, j, q)
    }
    x <- matrix(sin(seq_len(256L * 50L)), 256L)
    check_layout <- function(f, inner, full) {
        h <- verify(f, list(inner, x))
        stopifnot(stats(h)["scratch_bytes"] == 400)
        for (a in list(full, inner)) {
            before <- stats(h)
            stopifnot(same(h(a, x), f(a, x)))
            delta <- stats(h) - before
            stopifnot(delta["runs"] == 1, delta["kernels"] == 0,
                      delta["distributed_reductions"] == 1,
                      delta["scratch_bytes"] == if (length(a) == 100L) 800 else 400)
        }
    }
    check_layout(alternating, numeric(50L), numeric(100L))
    check_layout(sparse_matrix, matrix(0, 50L, 1000L), matrix(0, 50L, 2L))

    # The standalone entry point publishes the same counters and scalar.
    standalone <- function(f, inputs, bytes) {
        probe <- function() NULL
        frame <- list2env(setNames(inputs, names(formals(f))))
        body(probe) <- accelerate:::prepare_loop(body(f)[[2L]], NULL, frame)
        eval(body(probe), envir = frame)
        st <- stats(probe)
        stopifnot(same(eval(body(f)[[3L]], frame), do.call(f, inputs)),
                  st["runs"] == 1, st["retries"] == 0, st["scratch_bytes"] == bytes,
                  st["distributed_reductions"] == as.integer(bytes > 0))
    }
    # A small product cannot repay compilation of an inner traversal.
    # A sparse slice can still use the inner vector on its own.
    standalone(product, data(5L, 5L, 5L), 0)
    standalone(product, args, 39 * 41 * 8)
    standalone(sparse_matrix, list(matrix(0, 50L, 1000L), x), 400)
})
