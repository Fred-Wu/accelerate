library(accelerate)

stopifnot(identical(getOption("accelerate.numeric.mode"), "relaxed"),
          identical(getOption("accelerate.threads"), 2L))

local({
    saved <- options(accelerate.threads = 1L)
    on.exit(options(saved))
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    close <- function(x, y) isTRUE(all.equal(x, y, tolerance = 1e-11))
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")

    # Changing an option must never reuse the wrong arithmetic mode.
    dot <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        s
    }
    g <- accelerate(dot)
    x <- c(1e16, 1, -1e16, 1, numeric(13L))
    y <- rep(1, length(x))
    # The default, explicit relaxed mode and a later reset share a kernel.
    default <- g(x, y)
    stopifnot(default == if (paired) 2 else 1)
    options(accelerate.numeric.mode = "strict")
    stopifnot(g(x, y) == 1)
    options(accelerate.numeric.mode = "relaxed")
    stopifnot(same(g(x, y), default), stats(g)["kernels"] == 2)
    # Reusing an exact loop index for a supplied flag leaves the preceding
    # independent reduction in the requested mode.
    separate <- accelerate(function(x, y, flags) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        out <- numeric(length(flags))
        for (i in seq_len(length(flags))) out[i] <- pnorm(1, lower.tail = flags[i])
        list(s, out)
    })
    flags <- c(TRUE, FALSE)
    stopifnot(same(separate(x, y, flags), list(default, pnorm(c(1, -1)))),
              stats(separate)["runs"] == 2)
    # Check result bindings on each invocation, including after restoring
    # the ordinary result constructor. Both modes stay native.
    local({
        result <- accelerate(function(x, y) {
            s <- 0
            for (i in seq_along(x)) s <- s + x[i] * y[i]
            list(s)
        })
        stopifnot(same(result(x, y), list(default)))
        list <- function(value) stats::pnorm(1, lower.tail = value - 1)
        stopifnot(same(result(x, y), pnorm(-1)))
        rm(list)
        stopifnot(same(result(x, y), list(default)), stats(result)["kernels"] == 2,
                  stats(result)["runs"] == 3, stats(result)["retries"] == 0)
    })
    promised <- accelerate(function(x, y, other) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        list(s, other)
    })
    stopifnot(same(promised(x, y, { 42 }), list(1, 42)),
              same(promised(x, y, 42), list(default, 42)),
              stats(promised)["runs"] == 2, stats(promised)["retries"] == 0)
    # R evaluates the range before assigning the new counter. The old
    # value can come from a reduction in a different kernel.
    bound <- accelerate(function(x) {
        i <- 0
        y <- 0
        for (j in seq_along(x)) i <- i + x[j]
        for (i in seq_len(i)) y <- pnorm(1, lower.tail = i - 1L)
        y
    })
    # A statement before the kernel can still observe its final stores.
    observed <- NULL
    deferred <- accelerate(function(x) {
        on.exit(observed <<- pnorm(1, lower.tail = s - 1))
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    seeded <- accelerate(function(x, init = {
        on.exit(observed <<- pnorm(1, lower.tail = s - 1))
        0
    }) {
        s <- init
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    stopifnot(same(bound(x), pnorm(-1)),
              accelerate:::loop_stats(bound)[[1L]]["runs"] == 1,
              deferred(x) == 1, same(observed, pnorm(-1)),
              stats(deferred)["runs"] == 1, stats(deferred)["retries"] == 0)
    observed <- NULL
    stopifnot(seeded(x) == 1, same(observed, pnorm(-1)),
              stats(seeded)["runs"] == 1, stats(seeded)["retries"] == 0)
    # Even a dimension query before a kernel can run an R method.
    length.observer <- function(x) {
        do.call(on.exit, list(quote(observed <<- pnorm(1, lower.tail = s - 1))),
                envir = parent.frame())
        2L
    }
    initialized <- accelerate(function(x, data) {
        n <- length(data)
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    data <- structure(1, class = "observer")
    observed <- NULL
    stopifnot(initialized(x, x) == default, initialized(x, data) == 1,
              same(observed, pnorm(-1)), initialized(x, x) == default,
              stats(initialized)["runs"] == 3, stats(initialized)["retries"] == 0)
    replaced <- accelerate(function(x, s) {
        n <- length(s)
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    observed <- NULL
    stopifnot(replaced(x, data) == 1, same(observed, pnorm(-1)),
              stats(replaced)["runs"] == 1, stats(replaced)["retries"] == 0)
    # A write may read the incoming slot first, or may never execute.
    incoming <- accelerate(function(x, y = s) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        for (j in seq_len(1L)) y <- pnorm(1, lower.tail = y - 1)
        y
    })
    skipped <- accelerate(function(x, y = s) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        for (j in seq_len(0L)) y <- 1
        for (k in seq_len(1L)) z <- pnorm(1, lower.tail = y - 1)
        z
    })
    for (fun in list(incoming, skipped)) {
        stopifnot(same(fun(x), pnorm(-1)))
        producer <- accelerate:::loop_stats(fun)[[1L]]
        stopifnot(producer["runs"] == 1, producer["retries"] == 0)
    }
    cell <- function(x, j, n) {
        for (i in seq_len(n)) x[j] <- x[j] + x[i]
        x
    }
    accumulate <- accelerate(cell)
    cells <- c(x, 0)
    actual <- accumulate(cells, 18L, 17L)
    stopifnot(actual[18L] == if (paired) 2 else 1,
              same(accumulate(cells, 2L, 17L), cell(cells, 2L, 17L)),
              stats(accumulate)["runs"] == 2, stats(accumulate)["retries"] == 0)
    signed_sum <- accelerate(function(x, s) {
        for (i in seq_along(x)) s <- s + x[i]
        s
    })
    for (n in c(1L, 2L, 9L, 17L)) {
        zeros <- rep(-0, n)
        stopifnot(same(signed_sum(zeros, -0), -0), same(signed_sum(zeros, 0), 0))
    }
    stopifnot(stats(signed_sum)["runs"] == 8, stats(signed_sum)["retries"] == 0)
    options(accelerate.numeric.mode = "ordered")
    stopifnot(g(x, y) == 1)
    f <- accelerate(function(x, y, z) z - x * y)
    a <- rep(1 + 2^-27, 17L)
    b <- rep(1 - 2^-27, 17L)
    value <- f(a, b, 1)
    stopifnot(all(value == 2^-54) || all(value == 0))
    if (R.version$arch %in% c("aarch64", "arm64")) stopifnot(all(value == 2^-54))
    # FMA applies consistently across the packed prefix and scalar tail,
    # but cannot cross an assignment that saves a rounded product.
    ordered <- accelerate(function(x, y) {
        s <- -1
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        s
    })
    square <- accelerate(function(x, z) {
        s <- -z
        for (i in seq_along(x)) s <- s + x[i]^2
        s
    })
    recurrence <- accelerate(function(x, y, z) {
        s <- z
        for (i in seq_along(x)) s <- s * x[i] + y[i]
        s
    })
    cumulative <- accelerate(function(x, y, z) {
        for (i in 2L:length(x)) x[i] <- x[i - 1L] + y[i] * z
        x
    })
    rounded <- a[1L]^2
    seed <- b[1L]
    for (n in 2:9) {
        left <- c(numeric(n - 1L), a[1L])
        right <- c(numeric(n - 1L), b[1L])
        factors <- c(rep(1, n - 1L), a[1L])
        offsets <- c(numeric(n - 1L), -1)
        prefix <- c(-1, numeric(n))
        terms <- c(0, left)
        stopifnot(ordered(left, right) == -value[1L], square(left, rounded) == 0,
                  recurrence(factors, offsets, seed) == -value[1L],
                  cumulative(prefix, terms, seed)[n + 1L] == -value[1L])
    }
    for (fun in list(ordered, square, recurrence, cumulative))
        stopifnot(all(vapply(accelerate:::loop_stats(fun), function(s)
            s["runs"] == 8 && s["retries"] == 0, logical(1L))))
    saved_product <- accelerate(function(x, y) {
        p <- x * y
        p - p
    })
    saved_loop <- accelerate(function(x, y) {
        for (i in seq_along(x)) {
            p <- x[i] * y[i]
            x[i] <- p - p
        }
        x
    })
    for (mode in c("ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        stopifnot(all(saved_product(a, b) == 0), all(saved_loop(a, b) == 0))
    }
    options(accelerate.numeric.mode = "strict")
    stopifnot(g(x, y) == 1, all(f(a, b, 1) == 0),
              stats(g)["kernels"] == 3, stats(g)["retries"] == 0)

    options(accelerate.numeric.mode = NULL)
    stopifnot(same(g(x, y), default), same(f(a, b, 1), value),
              stats(g)["kernels"] == 3, stats(g)["retries"] == 0)
    options(accelerate.numeric.mode = "strict")

    # Dividing work at a non-cycle boundary must preserve recycling, full
    # dimensions, the final odd element and the same cached kernel.
    m <- matrix(sin(seq_len(2097153L)), 3L)
    map <- function(x, y) (x + y) * nrow(x) / length(x)
    h <- accelerate(map)
    v <- c(-1, 0, 1)
    stopifnot(same(h(m, v), map(m, v)), stats(h)["workers"] == 0)
    options(accelerate.threads = 2L)
    stopifnot(same(h(m, v), map(m, v)), stats(h)["kernels"] == 1)
    map_workers <- stats(h)["workers"] > 0
    imap <- accelerate(function(x, y) x + y)
    integers <- rep(1:3, 349527L)
    integers[900001L] <- NA_integer_
    stopifnot(same(imap(integers, 1L), integers + 1L))
    integers[900001L] <- 2L
    stopifnot(same(imap(integers, 1L), integers + 1L),
              stats(imap)["runs"] >= 1)
    # Chunks with an invalid value must leave the original argument intact.
    z <- m
    z[1700001L] <- NA_real_
    stopifnot(same(h(z, v), map(z, v)), same(h(m, v), map(m, v)))

    # The final iteration publishes both written bindings and the index.
    # A shifted read from the output remains ordered across the split.
    indexed <- function(x, y) {
        for (i in seq_along(x)) {
            y[i] <- x[i] * y[i] + 1
            x[i] <- y[i] * 2
        }
        list(x, y, i)
    }
    z <- as.numeric(m)
    h <- accelerate(indexed)
    for (n in c(1048578L, 1048579L, 13L)) {
        a <- z[seq_len(n)]
        b <- a * a
        result <- a * b + 1
        stopifnot(same(h(a, b), list(2 * result, result, n)))
    }
    stopifnot(stats(h)["runs"] == 3, stats(h)["retries"] == 0,
              stats(h)["kernels"] == 1)
    # Check the worker choice relative to the count loop, also on hosts
    # where available parallelism caps the option at a single thread.
    parallel <- stats(h)["workers"] > 0
    if (paired) stopifnot(parallel == map_workers)
    span <- function(x, start, end) {
        for (i in start:end) x[i] <- x[i] + i
        list(x, i)
    }
    step <- function(x, start, end, by) {
        for (i in seq.int(start, end, by = by)) x[i] <- x[i] + i
        list(x, i)
    }
    continuous <- function(x) {
        for (i in seq.int(1L, length(x))) x[i] <- x[i] + i
        list(x, i)
    }
    n <- length(z)
    expected <- function(i, last) {
        result <- z
        result[i] <- result[i] + i
        list(result, last)
    }
    span <- accelerate(span)
    step <- accelerate(step)
    continuous <- accelerate(continuous)
    stopifnot(same(span(z, n, 2L), expected(2L:n, 2L)),
              same(span(z, 2L, n), expected(2L:n, n)),
              same(step(z, n, 1L, -2L), expected(seq.int(1L, n, 2L), 1L)),
              same(step(z, 1L, n, 2L), expected(seq.int(1L, n, 2L), n)),
              same(continuous(z), expected(seq_len(n), n)))
    for (fun in list(span, step, continuous))
        stopifnot((stats(fun)["workers"] > 0) == parallel,
                  stats(fun)["runs"] > 0, stats(fun)["retries"] == 0)
    column <- accelerate(function(x) {
        for (i in seq_len(nrow(x))) x[i, 1L] <- x[i, 1L] + i
        x
    })
    row <- accelerate(function(x) {
        for (j in seq_len(ncol(x))) x[1L, j] <- x[1L, j] + j
        x
    })
    tall <- matrix(z, ncol = 1L)
    wide <- matrix(z, nrow = 1L)
    stopifnot(same(column(tall), tall + seq_len(n)),
              same(row(wide), wide + seq_len(n)),
              (stats(column)["workers"] > 0) == parallel,
              (stats(row)["workers"] > 0) == parallel)
    shift <- accelerate(function(x) {
        for (i in 2L:length(x)) x[i] <- x[i - 1L] + 1
        x
    })
    input <- numeric(length(z))
    stopifnot(same(shift(input), as.numeric(seq_along(z)) - 1), stats(shift)["runs"] == 1,
              stats(shift)["workers"] == 0)

    # Padded, transposed and offset rectangular products, including partial
    # tiles and a short pass batch. The parent R variables remain visible.
    update <- function(a, x, y, start, last) {
        for (k in start:last)
            for (j in 2L:ncol(a))
                for (i in 3L:nrow(a)) a[i, j] <- a[i, j] - x[k, i] * y[j, k]
        list(a, i, j, k)
    }
    a <- matrix(sin(seq_len(257L * 131L)), 257L)
    x <- matrix(cos(seq_len(53L * 259L)), 53L)
    y <- matrix(sin(seq_len(133L * 55L)), 133L)
    h <- accelerate(update)
    ref <- update(a, x, y, 3L, 47L)
    for (threads in c(1L, 2L)) {
        options(accelerate.threads = threads)
        stopifnot(same(h(a, x, y, 3L, 47L), ref),
                  same(h(a, x, y, 3L, 5L), update(a, x, y, 3L, 5L)))
    }
    stopifnot((stats(h)["packed_panels"] > 0) == paired, stats(h)["retries"] == 0)
    bad <- x
    bad[46L, 256L] <- NA_real_
    before <- stats(h)
    stopifnot(same(h(a, bad, y, 3L, 47L), update(a, bad, y, 3L, 47L)),
              stats(h)["packed_panels"] == before["packed_panels"],
              same(h(a, x, y, 3L, 47L), ref))
    options(accelerate.numeric.mode = "relaxed")
    stopifnot(close(h(a, x, y, 3L, 47L), ref))
    options(accelerate.numeric.mode = "strict")

    # Empty, mixed and dense pivot columns, including skipped signed zeros
    # and missing coefficients that the R loop never consumes.
    lower <- function(a, b, n) {
        i <- 0L
        for (j in seq_len(ncol(b)))
            for (k in seq_len(n - 1L)) {
                u <- b[k, j]
                if (u != 0)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[i, k] * u
            }
        list(b, i, j, k, u)
    }
    upper <- function(a, b, n) {
        for (k in n:2L)
            for (j in seq_len(ncol(b)))
                for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] + a[k, i] * b[k, j]
        list(b, i, j, k)
    }
    for (f in list(lower, upper)) {
        n <- if (identical(f, lower)) 201L else 327L
        a <- matrix(sin(seq_len(n * n)) / n, n)
        cols <- if (identical(f, lower)) 785L else 105L
        b <- matrix(cos(seq_len(n * cols)), n)
        b[, seq(1L, cols, by = 5L)] <- -0
        b[1:51, 2L] <- 0
        h <- accelerate(f)
        ref <- f(a, b, n)
        packed <- paired && (identical(f, upper) || parallel)
        stopifnot(same(h(a, b, n), ref), stats(h)["retries"] == 0,
                  (stats(h)["packed_panels"] > 0) == packed)
        if (identical(f, lower)) {
            b[] <- -0
            b[n, ] <- NA_real_
            stopifnot(same(h(matrix(0, 1L), b, n), f(matrix(0, 1L), b, n)))
            a[, 1L] <- NA_real_
            b[2L, ] <- 1
            b[n, ] <- 0
            stopifnot(same(h(a, b, n), f(a, b, n)), stats(h)["retries"] == 0)
        }
    }

    # Columns share the diagonal band. Each odd row uses its own
    # normalised pivot, and the final column publishes the saved value.
    backward <- function(a, b) {
        n <- nrow(a)
        for (j in seq_len(ncol(b)))
            for (k in n:1L) {
                u <- b[k, j] / a[k, k]
                b[k, j] <- u
                if (k > 1L)
                    for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
            }
        list(b, i, j, k, u)
    }
    solve_upper <- accelerate(backward)
    n <- 337L
    a <- diag(n) + matrix(sin(seq_len(n * n)) / n, n)
    b <- matrix(cos(seq_len(n * 69L)), n)
    for (cols in c(68L, 69L, 3L)) {
        rhs <- b[, seq_len(cols)]
        ref <- backward(a, rhs)
        stopifnot(same(solve_upper(a, rhs), ref))
    }
    stopifnot((stats(solve_upper)["packed_panels"] > 1) == paired,
              stats(solve_upper)["retries"] == 0)
    # Enough work to use a worker even with the smallest pivot block.
    wide <- b[, rep_len(seq_len(ncol(b)), 413L)]
    before <- stats(solve_upper)
    answer <- solve_upper(a, wide)
    delta <- stats(solve_upper) - before
    stopifnot(close(answer[[1L]], backsolve(a, wide)),
              delta["workers"] == as.integer(paired && parallel),
              delta["retries"] == 0)

    # Start at an offset and cross a column batch. The last few columns
    # still have to publish the same loop counters as the first group.
    scaled <- function(x, b, w) {
        n <- nrow(b)
        for (k in seq_len(16L))
            for (j in 4L:ncol(b)) {
                b[k, j] <- w[k] * b[k, j]
                for (i in (k + 1L):n)
                    b[i, j] <- b[i, j] + x[k, i] * b[k, j]
            }
        list(b, i, j, k)
    }
    scaled_fast <- accelerate(scaled)
    x <- matrix(sin(seq_len(16L * 173L)) / 173, 16L)
    rhs <- matrix(cos(seq_len(173L * 1046L)), 173L)
    w <- cos(seq_len(16L))
    ref <- scaled(x, rhs, w)
    pairs <- sum((nrow(rhs) - seq_len(16L)) %/% 2L) * (ncol(rhs) - 3L)
    for (threads in c(1L, 2L)) {
        options(accelerate.threads = threads)
        before <- stats(scaled_fast)
        stopifnot(same(scaled_fast(x, rhs, w), ref))
        delta <- stats(scaled_fast) - before
        stopifnot((delta["packed_panels"] > 0) == paired, delta["retries"] == 0,
                  !paired || delta["simd_elements"] == 2 * pairs,
                  (delta["workers"] > 0) == (paired && parallel && threads == 2L))
    }
    # Failure inside the first worker's pivot group rolls back the entire
    # update, including other columns that may already have completed.
    bad <- rhs
    bad[2L, 5L] <- NA_real_
    original <- bad[, ]
    before <- stats(scaled_fast)
    stopifnot(same(scaled_fast(x, bad, w), scaled(x, original, w)), same(bad, original))
    delta <- stats(scaled_fast) - before
    stopifnot(delta["retries"] == 1, delta["packed_panels"] == 0,
              delta["workers"] == 0, same(scaled_fast(x, rhs, w), ref),
              stats(scaled_fast)["kernels"] == before["kernels"])

    # A skipped strip must preserve signed zeros, the last saved pivot
    # and the counter of the last row update that actually ran.
    sparse_upper <- function(a, b) {
        i <- 0L
        for (j in seq_len(ncol(b)))
            for (k in nrow(b):2L) {
                u <- b[k, j]
                if (u != 0)
                    for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
            }
        list(b, i, j, k, u)
    }
    sparse <- accelerate(sparse_upper)
    b[] <- -0
    b[n, 2L] <- 1
    b[19L, 43L] <- 2
    stopifnot(same(sparse(a, b), sparse_upper(a, b)), stats(sparse)["retries"] == 0)
    # Zero strips still need their pivot stores when normalisation changes
    # the sign of zero. An empty input column cannot be skipped here.
    normalize <- function(a, b) {
        for (k in nrow(b):2L)
            for (j in seq_len(ncol(b))) {
                b[k, j] <- b[k, j] / a[k, k]
                if (b[k, j] != 0)
                    for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * b[k, j]
            }
        b
    }
    diag(a) <- -1
    norm <- accelerate(normalize)
    stopifnot(same(norm(a, b), normalize(a, b)), stats(norm)["retries"] == 0)

    # The pivot and its diagonal can share one matrix with the output.
    # Recheck disjointness when a cached call moves into those columns.
    shared <- function(a, x, left, last) {
        for (j in left:last)
            for (k in nrow(a):1L) {
                u <- a[k, j] / a[k, k]
                a[k, j] <- u
                if (k > 1L)
                    for (i in seq_len(k - 1L)) a[i, j] <- a[i, j] - x[i, k] * u
            }
        list(a, i, j, k, u)
    }
    g <- accelerate(shared)
    n <- 97L
    a <- matrix(cos(seq_len(n * (n + 259L))) / n, n)
    diag(a) <- 2
    x <- matrix(sin(seq_len(n * n)) / n, n)
    last <- ncol(a)
    for (left in c(n + 1L, n, n + 1L)) {
        before <- stats(g)["packed_panels"]
        stopifnot(same(g(a, x, left, last), shared(a, x, left, last)),
                  (stats(g)["packed_panels"] > before) == (paired && left > n))
    }
    stopifnot(stats(g)["runs"] == 3, stats(g)["retries"] == 0)

    # Short panels can finish in the diagonal band, including an odd row.
    # The last pivot has no update and no matching coefficient column.
    short <- function(x, b) {
        n <- nrow(b)
        for (k in seq_len(n))
            for (j in seq_len(ncol(b))) {
                u <- b[k, j]
                if (k < n)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - x[i, k] * u
            }
        list(b, i, j, k, u)
    }
    by_column <- function(x, b) {
        n <- nrow(b)
        for (j in seq_len(ncol(b)))
            for (k in seq_len(n)) {
                u <- b[k, j]
                if (k < n)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - x[i, k] * u
            }
        list(b, i, j, k, u)
    }
    for (f in list(short, by_column)) {
        g <- accelerate(f)
        for (size in c(8L, 17L, 32L, 33L, 64L, 65L)) {
            for (cols in c(13L, 19L)) {
                rhs <- a[seq_len(size), seq_len(cols)]
                for (width in c(size, size - 1L)) {
                    coeff <- x[seq_len(size), seq_len(width)]
                    before <- stats(g)
                    stopifnot(same(g(coeff, rhs), f(coeff, rhs)),
                              (stats(g)["packed_panels"] > before["packed_panels"]) ==
                                  (paired && cols == 19L))
                }
            }
        }
        stopifnot(stats(g)["runs"] == 24, stats(g)["retries"] == 0,
                  (stats(g)["simd_elements"] > 0) == paired)
    }

    # A scalar saved between terms, a shared vector and an odd column tail.
    options(accelerate.numeric.mode = "relaxed")
    sums <- function(a, x) {
        y <- numeric(ncol(a))
        for (j in seq_len(ncol(a))) {
            s <- 0.125
            for (i in seq_len(nrow(a))) s <- s + a[i, j] * x[i]
            y[j] <- s
        }
        list(y, s, i, j)
    }
    project <- function(a, x, first) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in first:nrow(a)) s <- s + a[i, j] * x[i]
            for (r in first:nrow(a)) a[r, j] <- a[r, j] - x[r] * s
        }
        list(a, s, i, j, r)
    }
    u <- accelerate(sums)
    v <- accelerate(project)
    for (n in c(64L, 65L, 257L)) {
        x <- cos(seq_len(n)) / sqrt(n)
        a <- matrix(sin(seq_len(n * 13L)), n)
        stopifnot(close(u(a, x), sums(a, x)), close(v(a, x, 2L), project(a, x, 2L)))
    }
    stopifnot(stats(v)["retries"] == 0, stats(u)["retries"] == 0)
    count <- function(x, i) {
        s <- 1
        while (i > 0L) {
            t <- x[i] * x[i]
            s <- s + t
            i <- i - 1L
        }
        list(s, i, t)
    }
    g <- accelerate(count)
    stopifnot(close(g(x, n), count(x, n)), stats(g)["runs"] == 1)
    scan <- function(x) {
        y <- numeric(length(x))
        s <- 0
        for (i in seq_along(x)) {
            s <- s + x[i]
            y[i] <- s
        }
        y
    }
    x <- c(1e16, 1, -1e16, 1, numeric(31L))
    stopifnot(same(accelerate(scan)(x), scan(x)))

    # (2^27 + 1)^2 rounds to 2^54 + 2^28 before subtraction in R.
    # Fusing the subtraction leaves 1 instead of 0 and makes the bound
    # appear to live outside the region that the loop overwrites.
    group <- function(out, x, a, b) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(out[1 + 4 * (a * a - b)])) s <- s + x[i, j]
            out[j] <- s * 2
        }
        list(out, s, i, j)
    }
    tile <- function(out, x, a, b) {
        for (j in seq_len(4L))
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(out[1L, 1 + 4 * (a * a - b)])) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
        list(out, s, i, j, k)
    }
    extra <- function(out, x, a, b) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(out[1L, 5 + (a * a - b)])) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(4L)) t <- t + x[r, j]
            out[j, 5L] <- t
        }
        list(out, s, t, i, j, k, r)
    }
    panel <- function(out, x, a, b) {
        for (j in seq_len(4L))
            for (i in seq_len(out[1L, 1 + 4 * (a * a - b)])) out[i, j] <- out[i, j] + x[i]
        list(out, i, j)
    }

    check_bound <- function(f, out, x, counter = NULL) {
        for (mode in c("strict", "ordered", "relaxed")) {
            options(accelerate.numeric.mode = mode)
            g <- accelerate(f)
            for (overlap in c(FALSE, TRUE, FALSE)) {
                a <- if (overlap) 2^27 + 1 else 1
                b <- if (overlap) 2^54 + 2^28 else 0
                expected <- f(out, x, a, b)
                before <- stats(g)
                stopifnot(same(g(out, x, a, b), expected))
                delta <- stats(g) - before
                stopifnot(delta["runs"] == 1, delta["retries"] == 0)
                if (!is.null(counter))
                    stopifnot(delta[counter] == as.integer(paired && !overlap))
            }
            stopifnot(stats(g)["kernels"] == 1)
        }
    }
    check_bound(group, c(1, 0, 0, 0, 2), matrix(1, 2L, 4L))
    check_bound(tile, matrix(1, 4L, 5L), matrix(2, 4L, 4L), "reduction_tiles")
    check_bound(extra, matrix(2, 4L, 6L), matrix(1, 4L, 4L), "reduction_tiles")
    check_bound(panel, matrix(3, 8L, 5L), rep(1, 8L), "update_panels")

    # Fusing u * u - z changes the lower triangle's last row from 16 to 17
    # and the upper triangle's first row from 1 to 2.
    triangle <- function(b, a, u, z, divisor) {
        for (k in seq_len((16L + (u * u - z)) / divisor))
            for (j in seq_len(ncol(b)))
                for (i in (k + 1L):(16L + (u * u - z)))
                    b[i, j] <- b[i, j] + a[i, k] * b[k, j]
        list(b, i, j, k)
    }
    reverse_triangle <- function(b, a, u, z, divisor) {
        for (j in seq_len(ncol(b)))
            for (k in 16L:(17L - 16L / divisor))
                for (i in seq.int(1L + (u * u - z), k - 1L))
                    b[i, j] <- b[i, j] + a[i, k] * b[k, j]
        list(b, i, j, k)
    }
    u <- 2^27 + 1
    z <- u * u
    b <- matrix(1, 17L, 16L)
    a <- matrix(1, 17L, 16L)
    for (f in list(triangle, reverse_triangle)) {
        g <- accelerate(f)
        for (mode in c("strict", "ordered", "relaxed")) {
            options(accelerate.numeric.mode = mode)
            # Cross the eight-pivot threshold in both directions on one kernel.
            for (divisor in c(4L, 2L, 4L)) {
                expected <- f(b, a, u, z, divisor)
                before <- stats(g)
                stopifnot(same(g(b, a, u, z, divisor), expected))
                delta <- stats(g) - before
                stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                          (delta["packed_panels"] > 0) == (paired && divisor == 2L))
            }
        }
    }
})
