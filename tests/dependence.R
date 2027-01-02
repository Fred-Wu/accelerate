library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    paired <- function(n) if (packed) n - n %% 2L else 0L
    counts <- function(g) accelerate:::loop_stats(g)[[1L]]
    verify <- function(f) {
        g <- accelerate(f)
        runs <- elements <- 0
        function(n, ...) {
            args <- list(...)
            expected <- do.call(f, args)
            actual <- do.call(g, args)
            runs <<- runs + 1
            elements <<- elements + paired(n)
            s <- counts(g)
            stopifnot(identical(actual, expected, num.eq = FALSE, single.NA = FALSE),
                      s["runs"] == runs, s["retries"] == 0, s["simd_elements"] == elements)
            invisible(s)
        }
    }

    # Reads of two different cells can share one R binding. Stores to the
    # same cell forward their values to later expressions in source order.
    neighbours <- verify(function(x, y) {
        for (i in 2L:(length(x) - 1L)) {
            y[i] <- x[i + 1L] - x[i - 1L]
            z <- y[i] / 3
            y[i] <- y[i] + z^2
        }
        list(y, i, z)
    })
    for (n in c(1:17, 129L, 262145L)) {
        x <- seq_len(n + 2L) / 7
        neighbours(n, x, x)
    }

    # The same cached kernel handles both directions. An earlier load may
    # overlap a later store. A store feeding the next lane must serialize.
    shifted <- verify(function(x, a, b, lag) {
        for (i in a:b) x[i] <- x[i + lag] + x[i]
        list(x, i)
    })
    x <- seq_len(40L) / 7
    for (lag in -3:3) {
        shifted(if (lag == -1L) 0L else 32L, x, 4L, 35L, lag)
        shifted(if (lag == 1L) 0L else 31L, x, 35L, 5L, lag)
    }

    # Multiple writes and possible aliasing after a store. Distances of
    # two iterations are safe because each pair commits before the next.
    stores <- verify(function(x, d) {
        for (i in 5L:34L) {
            x[i] <- x[i] * 3
            x[i + d] <- x[i] + 1
        }
        x
    })
    for (d in -3:3) stores(if (d == 1L) 0L else 30L, x, d)
    forward <- verify(function(x, y, d) {
        for (i in 5L:34L) {
            x[i] <- x[i] * 2
            y[i] <- x[i + d]
        }
        list(x, y)
    })
    for (d in -2:2) forward(if (d == -1L) 0L else 30L, x, x, d)

    # Compare the compiler's distance test with an explicit enumeration
    # of every two-lane group. Include crossing, reversed and fixed reads.
    affine <- verify(function(x, a, u, b, v, n) {
        for (i in seq_len(n)) x[a + u * i] <- x[b + v * i] + 0.5
        list(x, i)
    })
    for (n in c(6L, 7L)) for (u in -2:2) for (v in -2:2) for (d in -4:4) {
        k <- seq.int(1L, n - 1L, by = 2L)
        hazard <- u == 0L || any(u * k == d + v * (k + 1L))
        affine(if (hazard) 0L else n, x, 20L, u, 20L + d, v, n)
    }

    # Flatten all layouts relative to the same buffer, including a row
    # traversal, a diagonal, and aliasing between vector and matrix syntax.
    a <- matrix(seq_len(81L) / 5, 9L)
    rows <- verify(function(a, r, c) {
        for (j in ncol(a):1L) a[r, j] <- a[c, j] - a[j, j]
        list(a, j)
    })
    rows(9L, a, 3L, 3L)
    rows(9L, a, 5L, 4L)
    columns <- verify(function(a, k) {
        for (j in 2L:ncol(a))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j - 1L] + a[i, k]
        list(a, i, j)
    })
    columns(64L, a, 1L)
    columns(64L, a, 7L)
    mixed <- verify(function(a, k) {
        for (i in 2L:nrow(a)) a[i, k] <- a[i - 1L] + a[1L, 2L]
        a
    })
    mixed(0L, a, 1L)
    mixed(8L, a, 3L)

    # A store through one subscript can feed a later load through a
    # different one, including one lane at an intersection.
    crossing <- verify(function(a, y, k) {
        for (i in nrow(a):1L) {
            a[i, k] <- a[i, k] * 2
            y[i] <- a[i] + a[k, i]
        }
        list(a, y)
    })
    for (n in 4:9) for (k in seq_len(n)) {
        m <- a[seq_len(n), seq_len(n)]
        s <- crossing(n, m, numeric(n), k)
        stopifnot(s["kernels"] == 1)
    }

    # An outer selector and an invariant element can be shared by all
    # inner iterations. Mix a contiguous output with a strided input.
    selected <- verify(function(a, index, y) {
        for (j in seq_along(index))
            for (i in nrow(a):1L)
                y[i, j] <- a[i, index[j]] + a[j, i] - a[1L, j]
        list(y, i, j)
    })
    selected(24L, a, c(1L, 5L, 2L), a)
    selected(24L, a, c(9, 3, 4), a)
    broadcast <- verify(function(x, k) {
        for (i in 1L:20L) x[i] <- x[k] + x[i]
        x
    })
    broadcast(0L, x, 3L)
    broadcast(20L, x, 4L)
    broadcast(20L, x, 30L)

    # A computed invariant row bound allows the four-column reduction.
    # A bound derived from the active column still changes every time.
    grouped <- verify(function(a, limit) {
        out <- numeric(ncol(a))
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(limit[1L] - 1L)) s <- s + a[i, j]
            out[j] <- s
        }
        list(out, s, i, j)
    })
    grouped(72L, a[, 1:8], 10L)
    triangle <- verify(function(a) {
        out <- numeric(ncol(a))
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(1L + j)) s <- s + a[i, j]
            out[j] <- s
        }
        list(out, s, i, j)
    })
    triangle(40L, a[, 1:8])

    # A fixed row count permits panels. If the first column updates the
    # count, subsequent columns must read it again before their row loops.
    panels <- verify(function(a, x, limit) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(limit[1L] - 1L)) a[i, j] <- a[i, j] + x[i]
        list(a, i, j)
    })
    s <- panels(72L, a, a[, 1L], 10L)
    stopifnot(s["update_panels"] == if (packed) 3L else 0L)
    changing_rows <- verify(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(a[1L, 1L])) a[i, j] <- a[i, j] + x[i]
        list(a, i, j)
    })
    s <- changing_rows(8L, matrix(2, 4L, 4L), rep(1, 4L))
    stopifnot(s["update_panels"] == 0)

    # Vary both tile bounds on one kernel. The fifth dot product in
    # each column of the second call leaves one scalar row.
    dots <- verify(function(a, limit) {
        out <- matrix(0, ncol(a), ncol(a))
        for (j in seq_len(ncol(a))) {
            for (k in seq_len(limit[2L] - 1L)) {
                s <- 0
                for (i in seq_len(limit[1L])) s <- s + a[i, k] * a[i, j]
                out[k, j] <- s
            }
        }
        list(out, s, i, j, k)
    })
    s <- dots(9L * 8L * 9L, a, c(9L, 9L))
    stopifnot(s["reduction_tiles"] == if (packed) 4L else 0L)
    s <- dots(9L * (4L * 7L + 6L), a, c(7L, 6L))
    stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) 6L else 0L)

    # Select a column from an untouched row of the same matrix.
    by_column <- verify(function(a, k) {
        for (i in seq_len(nrow(a))) a[i, 2L] <- a[i, a[1L, k]] + 1
        a
    })
    for (k in c(1L, 2L, 1L)) by_column(if (k == 2L) 0L else 8L, matrix(1, 8L, 2L), k)

    # When the selector belongs to the destination, check the whole write
    # region, including the unpaired tail, on every cached invocation.
    selected_offset <- verify(function(x, at) {
        for (i in 1L:12L) x[i + x[at]] <- x[i + x[at]] + 1
        x
    })
    for (at in c(1L, 3L, 15L)) {
        s <- selected_offset(if (at == 3L) 0L else 12L, rep(1, 16L), at)
        stopifnot(s["kernels"] == 1)
    }
    writable_limit <- verify(function(x, at) {
        i <- 1L
        while (i <= x[at]) {
            x[i + 1L] <- x[i + 1L] + 1
            i <- i + 1L
        }
        list(x, i)
    })
    for (at in c(1L, 3L, 16L))
        writable_limit(if (at == 3L) 0L else 12L, rep(12, 16L), at)
    panel_limit <- verify(function(a, at, x) {
        for (j in seq_len(4L))
            for (i in seq_len(a[at])) a[i, j] <- a[i, j] + x[i]
        list(a, i, j)
    })
    s <- panel_limit(32L, matrix(8, 8L, 5L), 33L, rep(1, 8L))
    stopifnot(s["update_panels"] == as.integer(packed))
    s <- panel_limit(14L, matrix(3, 8L, 5L), 1L, rep(1, 8L))
    stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    # The pivot row can lie beyond the rectangle and change the count
    # before its first use. Other cells in the same column remain stable.
    pivot <- verify(function(a, x, k, at) {
        for (j in seq_len(4L)) {
            u <- a[k, j]
            a[k, j] <- u * 2
            for (i in seq_len(a[at])) a[i, j] <- a[i, j] + x[i] * u
        }
        list(a, u, i, j)
    })
    s <- pivot(8L, matrix(2, 8L, 5L), rep(1, 8L), 7L, 8L)
    stopifnot(s["update_panels"] == as.integer(packed))
    pivot(16L, matrix(2, 8L, 5L), rep(1, 8L), 7L, 7L)
    s <- pivot(8L, matrix(1.5, 8L, 5L), rep(1, 8L), 7L, 7L)
    stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    group_limit <- verify(function(a, out, at) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(out[at])) s <- s + a[i, j]
            out[j] <- s
        }
        list(out, s, i, j)
    })
    group_limit(12L, matrix(2, 8L, 4L), rep(3, 5L), 5L)
    group_limit(20L, matrix(2, 8L, 4L), rep(3, 5L), 1L)
    tile_limit <- verify(function(a, out, col) {
        for (j in seq_len(4L))
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(out[1L, col])) s <- s + a[i, k] * a[i, j]
                out[k, j] <- s
            }
        list(out, i, j, k, s)
    })
    for (col in c(5L, 1L)) {
        s <- tile_limit(48L - if (col == 1L) 4L else 0L, matrix(1, 8L, 4L),
                        matrix(3, 4L, 5L), col)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    # Only the fifth column receives the additional reduction. A count
    # stored there changes after the first group of four dot products.
    extra_column <- verify(function(a, out, col) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(out[1L, col])) s <- s + a[i, k] * a[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(4L)) t <- t + a[r, j]
            out[j, 5L] <- t
        }
        list(out, s, t, i, j, k, r)
    })
    for (col in c(6L, 5L)) {
        s <- extra_column(if (col == 6L) 48L else 72L, matrix(1, 4L, 4L),
                          matrix(2, 4L, 6L), col)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    # Non-unit induction, bounds that are skipped and final counter types.
    skipped <- verify(function(x) {
        for (i in seq.int(1L, length(x), by = 2L)) x[i] <- x[i] * 2
        x
    })
    skipped(5L, as.double(1:9))
    stepped <- verify(function(x, a, b, by) {
        for (i in seq.int(a, b, by = by)) x[i] <- x[i - 2L] + 1
        list(x, i)
    })
    stepped(0L, x, 3L, 40L, 2L)
    stepped(18L, x, 39L, 4L, -2L)
    stepped(12L, x, 3, 38, 3)
    stepped(13L, x, 40, 3, -3)
    fractional <- verify(function(x) {
        for (i in seq(0.5, 5, by = 0.5)) x[2 * i] <- x[2 * i] / 3
        list(x, i)
    })
    fractional(0L, x)

    # The same kernel can pair whole factors and check the actual scalar
    # indices for fractional factors. Every visited counter here is even.
    scaled <- verify(function(x, scale) {
        y <- numeric(length(x))
        for (i in seq.int(2L, length(x), by = 2L)) y[i * scale] <- x[i]
        y
    })
    for (scale in rep(c(1, 0.5), 33L)) {
        s <- scaled(if (scale == 1) 20L else 0L, x, scale)
        stopifnot(s["kernels"] == 1)
    }

    # A fixed element can also supply the factor in a counted loop.
    scaled_rows <- verify(function(a, factors) {
        i <- 8L
        while (i > 0L) {
            a[i * factors[1L], 2L] <- a[i, 1L]
            i <- i - 2L
        }
        list(a, i)
    })
    scaled_rows(0L, a, c(0.5, 1))
    scaled_rows(4L, a, c(1, 1))

    # A double intermediate may exceed the proof's integer range even
    # though the final subscript is exact.
    translated <- verify(function(x, offset) {
        for (i in seq_along(x)) x[(i + offset) - offset] <- x[i] + 1
        x
    })
    translated(40L, x, 0)
    translated(0L, x, 2^31 - 1)

    decreasing <- verify(function(x) {
        i <- length(x)
        while (i > 2L) {
            x[i] <- x[i - 2L] + 1
            i <- i - 2L
        }
        list(x, i)
    })
    decreasing(19L, x)
    increasing <- verify(function(x) {
        i <- 0
        repeat {
            i <- i + 3
            x[i] <- x[i - 2] * 2
            if (i >= 36) break
        }
        list(x, i)
    })
    increasing(12L, x)

    # Local selectors retain their numeric type after whole pairs, an
    # odd tail, and an invocation taking the checked path.
    local_index <- verify(function(x, start, end, by, scale) {
        for (i in seq.int(start, end, by = by)) {
            j <- i * scale
            at <- j + 1L
            x[j] <- x[at] + x[j]
        }
        list(x, i, j, at)
    })
    local_index(18L, x, 2L, 36L, 2L, 1L)
    local_index(17L, x, 2, 34, 2, 1L)
    local_index(0L, x, 2L, 36L, 2L, 0.5)
    local_index(18L, x, 2L, 36L, 2L, 1)
    local_index(0L, x, 36L, 2L, -2L, 0.5)

    # Use the current definition for each subscript.
    replaced <- verify(function(x, lag) {
        for (i in 4L:35L) {
            j <- i
            source <- j + lag
            j <- 0L + i
            x[j] <- x[source] + x[i]
            j <- j + 1L
        }
        list(x, i, source, j)
    })
    for (lag in -2:2) replaced(if (lag == -1L) 0L else 32L, x, lag)

    # A double local can supply both data and an index. Subsequent
    # assignments must neither change an earlier access nor be lost.
    shared_local <- verify(function(x, y, d) {
        for (i in seq_along(y)) {
            j <- d
            y[i] <- x[i + j] + j
            j <- x[i] * 2
        }
        list(y, i, j)
    })
    for (d in c(1, 2, 0)) shared_local(8L, x, numeric(8L), d)
    reuse <- verify(function(x, y) {
        for (i in seq_along(y)) {
            j <- i * 2
            y[i] <- x[j]
            j <- x[i] * 2
        }
        list(y, i, j)
    })
    for (n in 8:9) reuse(n, x, numeric(n))

    # The same binding can hold an integer index and then double data.
    retyped <- function(x, y, scale) {
        for (i in seq_along(y)) {
            j <- i * scale
            y[i] <- x[j]
            j <- x[i] * 2
        }
        list(y, i, j)
    }
    g <- accelerate(retyped)
    for (scale in list(2L, 2, 2L)) {
        y <- numeric(8L)
        stopifnot(identical(g(x, y, scale), retyped(x, y, scale)))
    }
    stopifnot(counts(g)["runs"] == 3, counts(g)["retries"] == 0,
              counts(g)["simd_elements"] == paired(8L))

    # A computed limit and the pre-tested form of repeat.
    limit <- verify(function(x, omit) {
        i <- length(x)
        repeat {
            if (i <= length(x) - omit[1L]) break
            j <- i - 1L
            x[j] <- x[j] + x[i]
            i <- i - 2L
        }
        list(x, i, j)
    })
    for (n in c(20, 20.5, 22)) limit(if (n == 20.5) 0L else n / 2L, x, c(n, 1))
    changing_bound <- verify(function(x) {
        i <- 1L
        while (i <= x[1L] + 1L) {
            x[i] <- x[i] + 1
            i <- i + 1L
        }
        list(x, i)
    })
    changing_bound(0L, rep(4, 10L))

    # A speculative step or exit test must not force a skipped argument.
    # Only a promise forced in the loop retains the original TRUE value.
    for (f in list(
        function(x, flag, replacement) {
            i <- 1L
            while (i <= 4L) {
                x[i] <- replacement
                i <- i + (1L + (x[1L] > 0 && flag))
            }
            function() flag
        },
        function(x, flag, replacement) {
            i <- 1L
            repeat {
                x[i] <- replacement
                i <- i + 1L
                if (i > 4L + (x[1L] == 0 || flag)) break
            }
            function() flag
        }
    )) {
        g <- accelerate(f)
        input <- rep(1, 5L)
        for (replacement in c(0, 1, 0)) {
            value <- TRUE
            expected <- f(input, value, replacement)
            actual <- g(input, value, replacement)
            value <- FALSE
            stopifnot(identical(expected(), replacement == 1), identical(actual(), expected()))
        }
        s <- counts(g)
        stopifnot(s["kernels"] == 1, s["runs"] == 3, s["retries"] == 0)
    }

    direct <- verify(function(x) {
        s <- 0
        for (k in 1L:2L) {
            x[k] <- x[k] * 2
            for (v in x) s <- s + v
        }
        list(x, v, s)
    })
    direct(2L * paired(length(x)), x)
    snapshot <- function(x) {
        s <- 0
        for (v in x) {
            s <- s + v
            x[2L] <- v * 2
        }
        list(x, v, s)
    }
    g <- accelerate(snapshot)
    stopifnot(identical(g(x), snapshot(x)), counts(g)["runs"] == 0)

    # A matrix row beyond the dimension can still map into the flat
    # buffer. R must report the dimension error before any result escapes.
    invalid <- function(a, off) {
        for (i in seq_len(nrow(a))) a[i + off, 1L] <- a[i, 2L] * 2
        a
    }
    g <- accelerate(invalid)
    stopifnot(identical(g(a, 0L), invalid(a, 0L)))
    failure <- function(f) tryCatch(f(a, 1L), error = conditionMessage)
    stopifnot(is.character(failure(invalid)), identical(failure(g), failure(invalid)),
              identical(g(a, 0L), invalid(a, 0L)), counts(g)["retries"] == 1,
              counts(g)["kernels"] == 1)


    # Recheck the step and the dependence distance on each call.
    variable_step <- verify(function(x, by) {
        i <- 3L
        while (i <= length(x)) {
            x[i] <- x[i - 2L] + 1
            i <- i + by
        }
        list(x, i)
    })
    for (by in c(1L, 2L, 3L, 1L)) {
        s <- variable_step(if (by == 2L) 0L else length(seq.int(3L, length(x), by)), x, by)
        stopifnot(s["kernels"] == 1)
    }
    backwards <- verify(function(x, by) {
        i <- length(x)
        repeat {
            x[i] <- x[i] * 2
            i <- i - by
            if (i <= 0L) break
        }
        list(x, i)
    })
    for (by in 1:4) backwards(length(seq.int(length(x), 1L, -by)), x, by)
    computed_step <- verify(function(x, z) {
        i <- 1L
        while (i <= length(x)) {
            x[i] <- x[i] * 2
            i <- i + (length(z) - 1L)
        }
        list(x, i)
    })
    for (n in 2:5) computed_step(length(seq.int(1L, length(x), n - 1L)), x, seq_len(n))
    varying <- verify(function(x, by) {
        i <- 1L
        while (i <= length(x)) {
            x[i] <- x[i] + 2
            by <- by + 1L
            i <- i + by
        }
        list(x, i, by)
    })
    varying(0L, x, 1L)

    # A changing selector, an indirect store and a scalar recurrence need
    # source order. Bounds are recomputed for each iteration of the nest.
    changing <- verify(function(x, k) {
        for (i in 1L:8L) {
            x[i] <- x[i + k] + 1
            k <- k + 1L
        }
        x
    })
    changing(0L, x, 1L)
    indirect <- verify(function(x, index) {
        for (i in seq_along(index)) x[index[i]] <- x[i] + 1
        x
    })
    indirect(0L, x, c(2L, 3L, 3L, 1L))
    running <- verify(function(x) {
        s <- 0
        for (i in seq_along(x)) {
            s <- s + x[i]
            x[i] <- s
        }
        x
    })
    running(length(x), x)

    # A late guard failure must restore both buffers. Confirm the path
    # with a clean run at each distance before introducing a missing value.
    ratio <- function(x, y, lag) {
        for (i in 3L:length(x)) {
            y[i] <- y[i] + 1
            x[i] <- x[i] / y[i - lag]
        }
        list(x, y, i)
    }
    g <- accelerate(ratio)
    bad <- x
    bad[30L] <- NA_real_
    for (lag in 1:2) {
        stopifnot(identical(g(x, x, lag), ratio(x, x, lag)))
        before <- counts(g)
        stopifnot(before["runs"] == lag, before["retries"] == lag - 1L,
                  before["simd_elements"] == if (lag == 2L) paired(38L) else 0L)
        expected <- ratio(bad, bad, lag)
        stopifnot(identical(g(bad, bad, lag), expected))
        after <- counts(g)
        stopifnot(after["runs"] == before["runs"], after["retries"] == lag,
                  after["simd_elements"] == before["simd_elements"])
    }
    y <- seq_len(12L) / 3
    extend <- function(y, k) {
        for (i in 1L:10L) y[i + k] <- y[i] + 1
        y
    }
    g <- accelerate(extend)
    for (k in c(3, 0.5, 1, 0)) stopifnot(identical(g(y, k), extend(y, k)))
    stopifnot(counts(g)["retries"] == 2, counts(g)["runs"] == 2)

    expected <- y
    for (i in 2L:11L) expected[i] <- expected[i + 1L] + expected[i]
    accelerate(for (i in 2L:11L) y[i] <- y[i + 1L] + y[i])
    stopifnot(identical(y, expected), identical(i, 11L))
})

options(old_mode)
