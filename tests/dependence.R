library(accelerate)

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

    # A direct loop consumes consecutive elements. Their values can be
    # data, but cannot serve as a proved progression of addresses.
    each <- verify(function(x) {
        y <- numeric(2)
        for (v in x) {
            y[1L] <- v * 2
            y[2L] <- y[1L] + v
        }
        list(y, v)
    })
    last <- verify(function(x) {
        for (v in x) {
            a <- v
            b <- v + v
            s <- a * 2 + b
        }
        list(v, a, b, s)
    })
    for (input in list(seq_len(8L) / 7, 1:8, matrix(1:9, 3L),
                       c(1, 2, 3, -0), rep(c(TRUE, FALSE), 5L))) {
        each(length(input), input)
        last(length(input), input)
    }
    scalar <- verify(function(x) {
        for (i in seq_along(x)) {
            v <- 2 * x[i]
            s <- v + 1
        }
        list(s, i, v)
    })
    scalar(8L, seq_len(8L) / 7)
    scalar(9L, seq_len(9L) / 7)
    direct_index <- verify(function(x, idx) {
        for (v in idx) x[v] <- x[v] + 1
        list(x, v)
    })
    direct_index(0L, numeric(8L), c(1L, 1L, 5L, 6L))
    direct_sum <- verify(function(x) {
        s <- 0
        for (v in x) s <- s + v
        list(v, s)
    })
    direct_sum(0L, seq_len(8L) / 7)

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

    # Logical values in arithmetic contribute zero or one. A bare logical
    # selector instead selects a subset, and a missing offset stays missing.
    logical_offset <- verify(function(x, off) {
        for (i in 1L:8L) x[i] <- x[i + off] * 2
        x
    })
    logical_element <- verify(function(x, off) {
        for (i in 1L:8L) x[i] <- x[i + off[1L]] * 2
        x
    })
    logical_copy <- verify(function(x, off) {
        for (i in 1L:8L) {
            a <- off[1L]
            j <- !a
            x[i] <- x[i + j] + a
        }
        list(x, a, j)
    })
    for (flag in c(TRUE, FALSE, TRUE)) {
        for (check in list(logical_offset, logical_element, logical_copy))
            stopifnot(check(8L, x, flag)["kernels"] == 1)
    }
    missing_offset <- function(x, off) {
        for (i in 1L:8L) x[i] <- x[i + off[1L]] * 2
        x
    }
    missing <- accelerate(missing_offset)
    for (flag in c(TRUE, NA, FALSE))
        stopifnot(identical(missing(x, flag), missing_offset(x, flag)))
    stopifnot(counts(missing)["runs"] == 2, counts(missing)["retries"] == 1,
              counts(missing)["simd_elements"] == paired(16L))
    selection <- function(x, flag) {
        for (i in 1L:8L) x[flag] <- i * 2
        x
    }
    selected <- accelerate(selection)
    for (flag in c(TRUE, FALSE))
        stopifnot(identical(selected(x, flag), selection(x, flag)))

    # At even positions the second lane reads its own previous store.
    # At odd positions it requires the first lane's result instead.
    covered <- verify(function(x, y, pos) {
        for (i in 1L:8L) {
            x[i + 1L] <- 2 * i
            x[i] <- 100 + i
            y[i] <- x[pos]
        }
        list(x, y, i)
    })
    for (pos in 1L:10L)
        covered(if (pos <= 8L && pos %% 2L) 0L else 8L, numeric(10), numeric(8), pos)
    # A later second-lane assignment can also supersede a conflicting
    # first-lane write, even when its stream intersects only once.
    final_store <- verify(function(x, pos) {
        for (i in 1L:8L) {
            x[pos] <- i * 2
            x[i + 1L] <- i * 3
            x[i] <- i * 4
        }
        list(x, i)
    })
    for (pos in 1L:10L)
        final_store(if (pos <= 8L && pos %% 2L) 0L else 8L, numeric(10), pos)

    # Selector lifetimes end at the last use in source order. A later
    # statement, a trailing step or an exit test can extend that lifetime.
    last_index <- verify(function(x, at) {
        for (i in 1L:4L) x[i + x[at]] <- x[i + x[at]] + 1
        list(i, x)
    })
    last_copy <- verify(function(x, at) {
        for (i in 1L:4L) {
            j <- abs(x[at])
            x[i + j] <- x[i + j] + 1
        }
        list(i, x, j)
    })
    observed <- verify(function(x, y, at) {
        for (i in 1L:4L) {
            x[i] <- x[i] + 1
            y[i] <- x[i + x[at]]
        }
        list(i, x, y)
    })
    for (at in 3L:5L) {
        for (check in list(last_index, last_copy))
            check(if (at == 3L) 0L else 4L, numeric(6), at)
        observed(if (at == 5L) 4L else 0L, numeric(6), numeric(4), at)
    }
    exit_value <- verify(function(x, at) {
        i <- 1L
        while (i <= x[at]) {
            x[i] <- x[i] + 1
            i <- i + 1L
        }
        list(i, x)
    })
    exit_value(0L, rep(4, 6L), 4L)
    exit_value(4L, rep(4, 6L), 5L)
    first_step <- verify(function(x, at) {
        i <- 0
        while (i < 4L) {
            i <- i + x[at]
            x[i] <- x[i] + 1L
        }
        list(i, x)
    })
    first_step(4L, rep(1, 6L), 4L)
    last_step <- verify(function(x, at) {
        i <- 1
        while (i <= 4) {
            x[i] <- x[i] + 1
            i <- i + x[at]
        }
        list(i, x)
    })
    last_step(0L, rep(1, 6L), 4L)
    last_step(4L, rep(1, 6L), 5L)

    # A final scalar iteration reads a fresh selector after all pairs.
    odd_selector <- verify(function(x, n) {
        for (i in seq_len(n)) x[i + x[4L]] <- x[i + x[4L]] + 1
        list(x, i)
    })
    odd_counted <- verify(function(x, n) {
        i <- 1
        while (i <= n) {
            x[i + x[4L]] <- x[i + x[4L]] + 1
            i <- i + 1
        }
        list(x, i)
    })
    for (n in 4L:6L) for (check in list(odd_selector, odd_counted))
        check(if (n <= 5L) 4L else 0L, numeric(7L), n)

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

    # Commit order matters when both lanes write the same cell. An input
    # consumed before the second lane's store always needs the prior value.
    blind <- verify(function(x, lag) {
        for (i in 2L:11L) {
            x[i] <- i
            x[i + lag] <- i + 100
        }
        x
    })
    for (lag in -1:2) blind(if (lag == 1L) 0L else 10L, x, lag)
    # The two streams cross in just one lane. A final write through the
    # earlier expression must also win at the point of intersection.
    crossing <- verify(function(x, y, start, stop, at) {
        for (i in start:stop) {
            x[2L * i] <- x[2L * i] + 1
            y[i] <- x[i + at]
            x[i + at] <- y[i] * 2
            x[2L * i] <- x[2L * i] + i
        }
        list(x, y)
    })
    for (at in 1L:10L) for (start in c(1L, 10L)) {
        stop <- 11L - start
        k <- seq.int(start, stop, by = if (start == 1L) 2L else -2L)
        j <- k + if (start == 1L) 1L else -1L
        hazard <- any(2L * k == j + at | k + at == 2L * j)
        crossing(if (hazard) 0L else 10L, x, x, start, stop, at)
    }

    # Fixed writes keep the last logical value, even when the two physical
    # lanes run in reverse order. Reading the old value creates a recurrence.
    fixed_cell <- verify(function(x, y, start, stop, pos, stride) {
        for (i in start:stop) {
            y[i] <- x[i] * 2
            y[16L] <- x[i]
            y[pos + stride * i] <- y[16L] + i
        }
        list(y, i)
    })
    for (n in c(7L, 8L)) for (start in c(1L, n)) {
        fixed_cell(n, x, x, start, n + 1L - start, 20L, 0L)
        fixed_cell(n, x, x, start, n + 1L - start, 20L, 1L)
    }
    carried_cell <- verify(function(x, y) {
        for (i in seq_along(x)) y[1L] <- y[1L] + x[i]
        y
    })
    carried_cell(0L, x, x)

    # The same scalar evaluator handles invariant calls in a limit,
    # a computed offset and an assignment used for both addressing and data.
    fixed_expr <- verify(function(x, p) {
        i <- 1L
        while (i <= p^2) {
            j <- i + abs(p)
            x[i] <- x[j] + x[i + min(p, 8L)] + x[i + p^2 / 2]
            i <- i + 1L
        }
        list(x, i, j)
    })
    fixed_expr(16L, x, 4L)
    fixed_expr(16L, x, 4)
    local_square <- verify(function(x, p) {
        for (i in 1L:8L) {
            k <- p + 1L
            j <- i + k^2
            x[j] <- x[j] + 1
        }
        list(x, i, j, k)
    })
    local_square(8L, x, 2L)
    # A random call cannot be evaluated once for the whole loop.
    draws <- function(x) {
        for (i in 1L:8L) x[i] <- x[i + floor(runif(1) * 2)]
        list(x, i)
    }
    g <- accelerate(draws)
    set.seed(104)
    expected <- draws(x)
    seed <- .Random.seed
    set.seed(104)
    stopifnot(identical(g(x), expected), identical(.Random.seed, seed),
              counts(g)["simd_elements"] == 0)

    stable_call <- verify(function(x, at) {
        for (i in 1L:8L) {
            k <- at
            p <- x[k]
            j <- i + abs(p)
            k <- 2L
            x[j] <- x[i + min(x[at], 2)] * k
        }
        list(x, i, j, k, p)
    })
    for (at in c(1L, 3L, 1L)) {
        s <- stable_call(if (at == 3L) 0L else 8L, rep(1, 21L), at)
        stopifnot(s["kernels"] == 1)
    }
    stable_local <- verify(function(x, p) {
        for (i in 1L:8L) {
            j <- p
            x[i + abs(j)] <- x[i + abs(j)] * 2
            j <- j + 1L
            x[i + abs(j) + 10L] <- x[i + abs(j) + 10L] * 3
        }
        list(x, i, j)
    })
    stable_local(8L, x, 1L)
    fixed_alias <- verify(function(a, y, pos, first, last) {
        for (i in first:last) {
            a[1L, 1L] <- y[i]
            y[i] <- a[pos] * 2
        }
        list(a, y, i)
    })
    for (pos in 1L:2L) for (start in c(1L, 8L))
        fixed_alias(8L, matrix(x, 8L), x, pos, start, 9L - start)
    fixed_update <- verify(function(a, y, pos) {
        for (i in 1L:8L) {
            a[1L, 1L] <- y[i]
            a[pos] <- a[pos] * 2
        }
        list(a, y, i)
    })
    for (pos in 1L:2L) fixed_update(if (pos == 1L) 8L else 0L, matrix(x, 8L), x, pos)
    prior_alias <- verify(function(a, y, pos) {
        for (i in 1L:8L) {
            y[i] <- a[pos] * 2
            a[1L, 1L] <- y[i]
        }
        list(a, y, i)
    })
    for (pos in 1L:2L) prior_alias(if (pos == 1L) 0L else 8L, matrix(x, 8L), x, pos)
    divisor <- verify(function(x, d) {
        for (i in 1L:8L) x[i / d] <- x[i / d] * 2
        list(x, i)
    })
    for (d in c(1, 0.5, 0.1, 0.25, 0.5)) {
        s <- divisor(if (d == 0.1) 0L else 8L, rep(x, 2L), d)
        stopifnot(s["kernels"] == 1)
    }

    # Compare the compiler's distance test with an explicit enumeration
    # of every two-lane group. Include crossing, reversed and fixed reads.
    affine <- verify(function(x, a, u, b, v, n) {
        for (i in seq_len(n)) x[a + u * i] <- x[b + v * i] + 0.5
        list(x, i)
    })
    for (n in c(6L, 7L)) for (u in -2:2) for (v in -2:2) for (d in -4:4) {
        k <- seq.int(1L, n - 1L, by = 2L)
        hazard <- any(u * k == d + v * (k + 1L))
        affine(if (hazard) 0L else n, x, 20L, u, 20L + d, v, n)
    }

    # Flatten all layouts relative to the same buffer, including a row
    # traversal, a diagonal, and aliasing between vector and matrix syntax.
    a <- matrix(seq_len(81L) / 5, 9L)
    same_cell <- verify(function(a, col) {
        for (i in seq_len(nrow(a))) {
            a[i, col] <- a[i] + 1
            a[i, 2L] <- a[i] * 2
        }
        a
    })
    for (col in 1L:3L) same_cell(9L, a, col)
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

    # One binding supplies two layouts in a sweep and in repeated
    # matrix updates. The first shape also uses the fixed register path.
    shared_panel <- verify(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] + x[j]
        list(a, i, j)
    })
    s <- shared_panel(72L, a, x)
    stopifnot(s["update_panels"] == if (packed) 3L else 0L)
    outer_product <- verify(function(a, x) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * x[j, k]
        list(a, i, j, k)
    })
    for (n in c(4L, 9L, 2L)) {
        m <- a[seq_len(n), seq_len(n)]
        s <- outer_product(paired(n) * n * n, m, m)
        stopifnot(s["kernels"] == 1, s["fixed_updates"] == as.integer(packed))
    }

    # A group loads all four columns before committing any sum. A
    # destination in a later input column needs the ordinary column loop.
    shared_group <- verify(function(a, col) {
        for (j in col:col)
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + a[i, k]
                a[k, j] <- s
            }
        list(a, i, j, k, s)
    })
    for (col in c(5L, 2L, 1L, 4L, 5L)) {
        s <- shared_group(if (col %in% 2L:4L) 8L else 12L, a, col)
        stopifnot(s["kernels"] == 1)
    }

    fixed_group <- verify(function(a, col) {
        for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, k]
            a[k, col] <- s
        }
        list(a, i, k, s)
    })
    for (col in c(5L, 2L, 1L, 4L, 5L))
        fixed_group(if (col %in% 2L:4L) 8L else 12L, a, col)
    selected_group <- verify(function(a, col) {
        for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, k] * a[i, col + 1L]
            a[k, 5L] <- s
        }
        list(a, i, k, s)
    })
    selected_group(12L, a, 1L)
    selected_group(8L, a, 4L)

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

    final_group <- verify(function(x, y, at) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(y[at])) s <- s + x[i, j]
            y[j] <- s
        }
        list(s, i, j, y)
    })
    final_group(12L, matrix(2, 8L, 4L), rep(3, 5L), 4L)
    final_panel <- verify(function(x, y, col) {
        for (j in seq_len(4L))
            for (i in seq_len(y[1L, col])) y[i, j] <- y[i, j] + x[i]
        list(i, j, y)
    })
    s <- final_panel(8L, rep(1, 4L), matrix(3, 4L, 5L), 4L)
    stopifnot(s["update_panels"] == as.integer(packed))
    final_tile <- verify(function(x, y, col) {
        for (j in seq_len(4L))
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(y[4L, col])) s <- s + x[i, k] * x[i, j]
                y[k, j] <- s
            }
        list(s, i, j, k, y)
    })
    s <- final_tile(48L, matrix(1, 8L, 4L), matrix(3, 4L, 5L), 4L)
    stopifnot(s["reduction_tiles"] == as.integer(packed))

    # The same column-major coordinate can be spelled as a linear
    # subscript on either side of an update and across reductions.
    cell_read <- verify(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a)))
                a[i, j] <- a[(j - 1L) * nrow(a) + i] + x[i]
        list(a, i, j)
    })
    cell_write <- verify(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a)))
                a[i + nrow(a) * (j - 1L)] <- a[i, j + 0L] + x[i]
        list(a, i, j)
    })
    for (check in list(cell_read, cell_write)) {
        s <- check(32L, matrix(seq_len(32L) / 7, 8L), rep(1, 8L))
        stopifnot(s["update_panels"] == as.integer(packed))
        s <- check(16L, matrix(seq_len(20L) / 7, 5L), rep(1, 5L))
        stopifnot(s["update_panels"] == 2L * as.integer(packed))
    }
    flat_group <- verify(function(a, y) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(nrow(a))) s <- s + a[(j - 1L) * nrow(a) + i]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    flat_group(20L, matrix(seq_len(20L) / 7, 5L), numeric(4L))

    distributed_group <- verify(function(a, y) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(nrow(a))) s <- s + a[j * nrow(a) - nrow(a) + i]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    distributed_group(20L, matrix(seq_len(20L) / 7, 5L), numeric(4L))

    # A column-local lookup through a second matrix can still depend on
    # the destination. A second row block must not repeat that lookup.
    nested_setup <- verify(function(a, x, b) {
        for (j in seq_len(4L)) {
            v <- x[a[1L, 4L], j]
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[i] + v
        }
        list(a, v, i, j)
    })
    s <- nested_setup(131080L, matrix(1, 32770L, 4L),
                      matrix(rep(c(1, 2), 4L), 2L), numeric(32770L))
    stopifnot(s["update_panels"] == as.integer(packed))

    # A column base can be the pitch alone, a multiple of the pitch or
    # the product of the pitch with a computed zero-based column.
    fixed_columns <- verify(function(a, y, col) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L))
                s <- s + a[i, j] * a[i + (col - 1L) * nrow(a)]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    pitch_column <- verify(function(a, y) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, j] * a[i + nrow(a)]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    literal_column <- verify(function(a, y) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, j] * a[(3L - 1L) * nrow(a) + i]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    pitch_column(12L, a, numeric(4L))
    literal_column(12L, a, numeric(4L))
    for (col in 1L:4L) fixed_columns(12L, a, numeric(4L), col)
    literal_setup <- verify(function(x, out) {
        for (j in seq_len(4L)) {
            v <- out[6L, j]
            out[6L, j] <- v + 1
            for (i in seq_len(out[6L, 6L])) out[i, j] <- out[i, j] + x[i] + v
        }
        list(out, v, i, j)
    })
    s <- literal_setup(16L, rep(1, 6L), matrix(4, 6L, 6L))
    stopifnot(s["update_panels"] == as.integer(packed))
    flat_setup <- verify(function(x, out, row) {
        for (j in seq_len(4L)) {
            v <- out[row + (j - 1L) * nrow(out)]
            out[row + (j - 1L) * nrow(out)] <- v + 1
            for (i in seq_len(out[6L, 6L])) out[i, j] <- out[i, j] + x[i] + v
        }
        list(out, v, i, j)
    })
    for (row in c(6L, 7L)) {
        s <- flat_setup(16L, rep(1, 6L), matrix(4, 6L, 6L), row)
        stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    }

    # A flattened slice may reach beyond the first physical column.
    flat_slice <- verify(function(a, b, y) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L))
                s <- s + a[i, j] * b[i + nrow(b)]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    flat_slice(20L, a, matrix(seq_len(12L) / 5, 3L), numeric(4L))
    # Preserve arithmetic promotion and check the displacement in
    # elements, including starts in the middle of a physical column.
    offset <- verify(function(a, factor) {
        s <- 0
        for (i in seq_len(4L)) s <- s + a[i + nrow(a) * factor]
        s
    })
    for (factor in c(0.5, 1, 1.5)) offset(4L, matrix(seq_len(16L) / 7, 4L), factor)
    rounded_offset <- verify(function(x, shift) {
        s <- 0
        for (i in seq_len(8L)) s <- s + x[i + shift]
        s
    })
    for (shift in c(1, 1e-20, -1e-20, 1 - 2^-53, 1 + 2^-52, 0)) {
        s <- rounded_offset(8L, seq_len(16L) / 13, shift)
        stopifnot(s["kernels"] == 1)
    }
    # The minimum address, in either direction, has the tightest
    # rounding interval. Test both signs and a decreasing expression.
    shifted_read <- verify(function(x, shift) {
        y <- numeric(8L)
        for (i in seq_len(8L)) y[i] <- x[i + shift]
        y
    })
    shifted_count <- verify(function(x, shift) {
        y <- numeric(8L)
        i <- 8L
        while (i >= 1L) {
            y[i] <- x[i - shift]
            i <- i - 1L
        }
        list(y, i)
    })
    shifted_matrix <- verify(function(x, shift) {
        for (i in seq_len(8L)) x[shift - (i - 9L), 2L] <- x[i, 1L] + 1
        x
    })
    for (shift in c(0, 1e-20, -1e-20)) {
        data <- seq_len(16L) / 13
        shifted_read(8L, data, shift)
        shifted_count(8L, data, shift)
        shifted_matrix(8L, matrix(data, 8L), shift)
    }
    for (check in list(verify(function(a, flag) {
        s <- 0
        for (i in seq_len(4L)) s <- s + a[i + nrow(a) * (flag - 1L)]
        s
    }), verify(function(a, flag) {
        s <- 0
        for (i in seq_len(4L)) s <- s + a[i, flag + 0L]
        s
    }))) check(4L, matrix(seq_len(16L) / 7, 4L), TRUE)

    # A linear input can span columns. Overlapping writes must still
    # run in column order, with independent pairs inside each column.
    spill_tile <- verify(function(a, out) {
        for (j in seq_len(4L)) for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(4L))
                s <- s + a[i + nrow(a) * (j - 1L)] * a[i + nrow(a) * (k - 1L)]
            out[k, j] <- s
        }
        list(out, s, i, j, k)
    })
    spill_panel <- verify(function(a, x) {
        for (j in seq_len(4L)) for (i in seq_len(4L))
            a[i + nrow(a) * (j - 1L)] <- a[i + nrow(a) * (j - 1L)] + x[i]
        list(a, i, j)
    })
    for (pitch in c(3L, 4L)) {
        data <- matrix(seq_len(24L) / 8, pitch)
        s <- spill_tile(64L, data, matrix(0, 4L, 4L))
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == (pitch - 2L) * as.integer(packed))
        s <- spill_panel(16L, data, c(1, 2, 3, 4))
        stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed && pitch == 4L))
    }
    mutable_setup <- verify(function(out, x, col) {
        for (j in seq_len(4L)) {
            v <- out[out[6L, col], j]
            out[out[6L, col], j] <- v + 1
            for (i in seq_len(4L)) out[i, j] <- out[i, j] + x[i] + v
        }
        list(out, v, i, j)
    })
    s <- mutable_setup(16L, matrix(4, 6L, 6L), rep(1, 4L), 6L)
    stopifnot(s["update_panels"] == as.integer(packed))
    changing <- matrix(4, 7L, 6L)
    changing[6L, 1L] <- 6
    s <- mutable_setup(16L, changing, rep(1, 4L), 1L)
    stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    # A setup read precedes the store to the same row. A row count
    # evaluated after that store must still see the new value.
    setup_before <- verify(function(y, x, b, at) {
        for (j in seq_len(4L)) {
            v <- x[y[6L, at], j]
            y[6L, j] <- v + 1
            for (i in seq_len(4L)) y[i, j] <- y[i, j] + b[i] + v
        }
        list(y, v, i, j)
    })
    for (at in c(4L, 1L)) {
        s <- setup_before(16L, matrix(1, 6L, 5L), matrix(rep(c(1, 2, 3), 4L), 3L),
                          rep(1, 4L), at)
        stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    }
    setup_after <- verify(function(y, x, b) {
        for (j in seq_len(4L)) {
            v <- x[j]
            y[6L, j] <- v + 1
            for (i in seq_len(y[6L, 4L])) y[i, j] <- y[i, j] + b[i] + v
        }
        list(y, v, i, j)
    })
    s <- setup_after(14L, matrix(4, 6L, 5L), rep(1, 4L), rep(1, 4L))
    stopifnot(s["update_panels"] == 0)
    repaired_rows <- verify(function(y, x, b) {
        for (j in seq_len(4L)) {
            v <- x[j]
            y[6L, j] <- v + 1
            for (i in seq_len(y[6L, 1L])) y[i, j] <- y[i, j] + b[i] + v
        }
        list(y, v, i, j)
    })
    repaired_column <- verify(function(y, x) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + x[i, k] * x[i, j]
                y[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + y[r, y[1L, 1L]]
            y[j, 5L] <- t
        }
        list(y, s, t, i, j, k, r)
    })
    for (initial in c(NA_real_, 0, 3)) {
        data <- matrix(4, 6L, 5L)
        data[6L, 1L] <- initial
        repaired_rows(8L, data, rep(1, 4L), rep(1, 4L))
        data[1L, 1L] <- initial
        repaired_column(56L, data, matrix(1, 3L, 4L))
    }

    # Both the input and the output address are evaluated before
    # the following reduction commits its last result.
    final_input <- verify(function(y, x, at) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + x[i, k] * x[i, j]
                y[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + y[r, y[at, 5L]]
            y[j, 5L] <- t
        }
        list(y, s, t, i, j, k, r)
    })
    final_output <- verify(function(y, x, at) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + x[i, k] * x[i, j]
                y[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + x[r, j]
            y[j, y[at, 5L]] <- t
        }
        list(y, s, t, i, j, k, r)
    })
    for (check in list(final_input, final_output)) for (at in c(4L, 1L)) {
        y <- matrix(5, 5L, 5L)
        y[1L:2L, 5L] <- c(1, -2)
        y[at, 5L] <- 5
        s <- check(56L, y, matrix(1, 3L, 4L), at)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }
    flat_result <- verify(function(x, out, col) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + x[r, j]
            out[j + nrow(out) * (col - 1L)] <- t
        }
        list(out, i, j, k, r, s, t)
    })
    for (col in c(5L, 4L)) {
        s <- flat_result(40L, matrix(2, 2L, 4L), matrix(1, 4L, 5L), col)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    # Only the upper triangle is written. The same location through a
    # linear index has exactly the same overlap with the triangular set.
    triangle_limit <- verify(function(x, out, row) {
        for (j in seq_len(ncol(x)))
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(out[row, 1L])) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
        list(out, i, j, k, s)
    })
    triangle_linear <- verify(function(x, out, at) {
        for (j in seq_len(ncol(x)))
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(out[at])) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
        list(out, i, j, k, s)
    })
    for (check in list(triangle_limit, triangle_linear)) {
        tiles <- 0L
        for (row in c(9L, 1L, 2L, 10L)) {
            s <- check(180L, matrix(1, 9L, 9L), matrix(4, 10L, 9L), row)
            tiles <- tiles + as.integer(row > 1L)
            stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) tiles else 0L)
        }
    }

    # The setup store can touch a row beyond the main update rectangle.
    setup <- verify(function(x, out, col, row) {
        for (j in seq_len(4L)) {
            t <- out[row, j]
            out[row, j] <- t + 1
            for (i in seq_len(out[6L, col])) out[i, j] <- out[i, j] + x[i] + t
        }
        list(out, t, i, j)
    })
    s <- setup(16L, rep(1, 6L), matrix(4, 6L, 6L), 6L, 6L)
    stopifnot(s["update_panels"] == as.integer(packed))
    s <- setup(16L, rep(1, 6L), matrix(4, 6L, 6L), 1L, 6L)
    stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
    s <- setup(16L, rep(1, 6L), matrix(4, 6L, 6L), 1L, 5L)
    stopifnot(s["update_panels"] == 2L * as.integer(packed))

    # A second result column is a separate part of the write set.
    secondary <- verify(function(x, out, col, extra) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(out[1L, col])) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            v <- 0
            for (r in seq_len(4L)) v <- v + x[r, j]
            out[j, extra] <- v
        }
        list(out, v, s, i, j, k, r)
    })
    for (col in c(6L, 5L, 1L)) {
        s <- secondary(80L, matrix(1, 4L, 4L), matrix(4, 4L, 6L), col, 5L)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    following <- verify(function(x, out, result, col) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            v <- 0
            for (r in seq_len(out[1L, col])) v <- v + out[r, col]
            result[j] <- v
        }
        list(out, result, i, j, k, r, s, v)
    })
    for (col in c(5L, 4L)) {
        s <- following(if (col == 5L) 48L else 46L, matrix(1, 2L, 4L),
                       matrix(4, 4L, 5L), numeric(4L), col)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    # A following reduction can observe only the stores moved ahead of
    # it. The first column, residual columns and residual rows are safe.
    residual <- verify(function(x, out, v, col) {
        for (j in seq_len(ncol(x))) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + out[r, col]
            v[j] <- t
        }
        list(out, v, s, t, i, j, k, r)
    })
    triangular_read <- verify(function(x, out, v, col) {
        for (j in seq_len(ncol(x))) {
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(2L)) t <- t + out[r, col]
            v[j] <- t
        }
        list(out, v, s, t, i, j, k, r)
    })
    tiles <- 0L
    for (col in 1:6) {
        s <- residual(50L, matrix(seq_len(10L) / 7, 2L), matrix(1, 5L, 6L), numeric(5L), col)
        tiles <- tiles + as.integer(col == 1L || col >= 5L)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) tiles else 0L)
    }
    tiles <- 0L
    for (col in 1:8) {
        s <- triangular_read(88L, matrix(seq_len(16L) / 7, 2L), matrix(1, 8L, 8L), numeric(8L), col)
        tiles <- tiles + as.integer(col < 4L || col > 7L)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) tiles else 0L)
    }
    residual_row <- verify(function(x, out, v, row) {
        for (j in seq_len(4L)) {
            for (k in seq_len(5L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(out[row, 4L])) t <- t + x[r, j]
            v[j] <- t
        }
        list(out, v, s, t, i, j, k, r)
    })
    for (row in c(5L, 4L)) {
        s <- residual_row(54L, matrix(1, 4L, 5L), matrix(4, 5L, 4L), numeric(4L), row)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }
    linear_read <- verify(function(x, out, n) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(n)) t <- t + out[r]
            out[j] <- t
        }
        list(out, s, t, i, j, k, r)
    })
    for (n in c(4L, 5L)) {
        s <- linear_read(48L, matrix(1, 2L, 4L), matrix(1, 4L, 4L), n)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
    }

    # The number of dots is read once before a column. Its first
    # store may change that count only in the last column. A residual
    # row still belongs to the sequence captured at column entry.
    dot_count <- verify(function(x, out, col) {
        for (j in seq_len(4L)) for (k in seq_len(out[1L, col])) {
            s <- 0
            for (i in seq_len(3L)) s <- s + x[i, j] * x[i, k]
            out[k, j] <- s
        }
        list(out, i, j, k, s)
    })
    tiles <- 0L
    for (n in c(4L, 5L)) for (col in c(4L, 2L)) {
        elements <- if (col == 4L) 48L + 8L * (n - 4L) else 96L + 4L * (n - 4L)
        s <- dot_count(elements, matrix(2, 3L, 12L), matrix(as.double(n), 12L, 4L), col)
        tiles <- tiles + as.integer(col == 4L)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) tiles else 0L)
    }

    # Only the first four rows are written early. An offset can put a
    # following slice below those rows or across the next column boundary.
    read_slice <- verify(function(x, y, v, off) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + x[i, j] * x[i, k]
                y[k, j] <- s
            }
            z <- 0
            for (r in seq_len(2L)) z <- z + y[r + nrow(y) * off]
            v[j] <- z
        }
        list(y, v, i, j, k, r, s, z)
    })
    write_slice <- verify(function(x, y, v, off) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(3L)) s <- s + x[i, j] * x[i, k]
                y[k, j] <- s
            }
            z <- 0
            for (r in seq_len(2L)) z <- z + x[r, j]
            y[j + nrow(y) * off] <- z
        }
        list(y, v, i, j, k, r, s, z)
    })
    for (check in list(read_slice, write_slice)) {
        tiles <- 0L
        for (off in c(1.5, 1, 1.875, 4, 0.625)) {
            s <- check(56L, matrix(2, 3L, 4L), matrix(4, 8L, 5L), numeric(4L), off)
            tiles <- tiles + as.integer(off %in% c(1.5, 4, 0.625))
            stopifnot(s["kernels"] == 1, s["reduction_tiles"] == if (packed) tiles else 0L)
        }
    }

    # A write to either result can redirect a later lookup from an
    # untouched row to a column the tile would publish too early.
    nested_result <- verify(function(x, out, result, at) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(out[result[at], 4L])) t <- t + x[r, j]
            result[j] <- t
        }
        list(result, out, t, s, i, j, k, r)
    })
    nested_output <- verify(function(x, out, result, at) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- 0
            for (r in seq_len(out[out[1L, at], 4L])) t <- t + x[r, j]
            result[j] <- t
        }
        list(result, out, t, s, i, j, k, r)
    })
    for (check in list(nested_result, nested_output)) {
        out <- matrix(1, 5L, 5L)
        out[1L, c(1L, 5L)] <- 5
        for (at in c(1L, 5L, 1L)) {
            s <- check(if (at == 1L) 34L else 32L, matrix(1, 2L, 4L),
                       out, c(5, 0, 0, 0, 5), at)
            stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed && s["runs"] >= 2))
        }
    }

    # A following reduction can read a future tile through either
    # column selector. Tiling would otherwise publish its stores too soon.
    after_tiles <- function(x, out, z, result, col) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            v <- 0
            for (r in seq_len(2L)) v <- v + z[r, out[1L, col]]
            result[j] <- v
        }
        list(result, out, s, v, i, j, k, r)
    }
    after_product <- function(x, out, z, result, col) {
        for (j in seq_len(4L)) {
            for (k in seq_len(4L)) {
                s <- 0
                for (i in seq_len(2L)) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            v <- 0
            for (r in seq_len(2L)) v <- v + x[r, j] * z[r, out[1L, col]]
            result[j] <- v
        }
        list(result, out, s, v, i, j, k, r)
    }
    for (f in list(after_tiles, after_product)) {
        check <- verify(f)
        for (col in c(4L, 5L, 4L)) {
            s <- check(40L, matrix(1, 2L, 4L), matrix(1, 4L, 5L),
                       matrix(c(1, 1, 2, 2), 2L), numeric(4L), col)
            stopifnot(s["kernels"] == 1,
                      s["reduction_tiles"] == as.integer(packed && s["runs"] >= 2))
        }
    }
    input_selector <- verify(function(a, out, at) {
        for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, k] * a[i, out[at]]
            out[k] <- s
        }
        list(out, i, k, s)
    })
    output_selector <- verify(function(a, out, at) {
        for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + a[i, k]
            out[k, out[at]] <- s
        }
        list(out, i, k, s)
    })
    for (check in list(input_selector, output_selector))
        for (at in c(5L, 1L, 6L)) {
            s <- check(if (at == 1L) 8L else 12L, matrix(1, 3L, 4L), matrix(1, 4L, 3L), at)
            stopifnot(s["kernels"] == 1)
        }

    # A fixed selector assigned before use can take its value from
    # the reaching store, including through another layout.
    assigned_read <- verify(function(x, y, k) {
        for (i in 1L:8L) {
            x[1L] <- k
            y[i] <- x[i + x[1L]]
        }
        list(x, y, i)
    })
    assigned_write <- verify(function(x, y, k) {
        for (i in 1L:8L) {
            x[1L] <- k
            y[i + x[1L]] <- x[i]
        }
        list(x, y, i)
    })
    assigned_alias <- verify(function(x, y, k) {
        for (i in 1L:8L) {
            x[1L, 1L] <- k
            x[2L, 1L] <- 3
            y[i + (x[1L] + 1)] <- x[i]
        }
        list(x, y, i)
    })
    for (check in list(assigned_read, assigned_write, assigned_alias)) {
        for (k in c(1, 2, 0)) check(8L, matrix(seq_len(12L) / 7, 4L), numeric(12L), k)
    }
    varying_store <- verify(function(x, y) {
        for (i in 1L:8L) {
            x[1L] <- 2
            x[1L] <- y[i]
            y[8L + i] <- x[i + x[1L]]
        }
        list(x, y, i)
    })
    varying_store(0L, seq_len(12L) / 7, rep(c(1, 2), 8L))

    # Each statement sees the current version of the induction variable.
    # An odd tail must execute the step at the same point as in R.
    middle_while <- verify(function(x, y) {
        i <- 1L
        while (i < length(x)) {
            a <- x[i]
            i <- i + 1L
            y[i] <- x[i] + a
        }
        list(y, i, a)
    })
    middle_after <- verify(function(x, y) {
        i <- 1L
        repeat {
            a <- x[i]
            i <- i + 1L
            y[i] <- x[i] + a
            if (i >= length(x)) break
        }
        list(y, i, a)
    })
    middle_before <- verify(function(x, y) {
        i <- 1
        repeat {
            if (i >= length(x)) break
            a <- x[i]
            i <- i + 1
            y[i] <- x[i] + a
        }
        list(y, i, a)
    })
    middle_down <- verify(function(x, y) {
        i <- length(x)
        while (i > 1L) {
            a <- x[i] + i
            i <- i - 1L
            y[i] <- x[i] + a + i
        }
        list(y, i, a)
    })
    middle_hazard <- verify(function(x, y) {
        i <- 1L
        while (i < length(x)) {
            a <- x[i]
            i <- i + 1L
            x[i] <- y[i] + a
        }
        list(x, i, a)
    })
    for (n in 8L:10L) {
        for (check in list(middle_while, middle_after, middle_before, middle_down))
            check(n - 1L, seq_len(n) / 3, numeric(n))
        middle_hazard(0L, seq_len(n) / 3, seq_len(n) / 7)
    }
    middle_fraction <- verify(function(x, step) {
        i <- 0.5
        while (i < 5) {
            a <- x[2 * i] + i
            i <- i + step
            x[2 * i - 1] <- a + i
        }
        list(x, i, a)
    })
    middle_fraction(8L, seq_len(12L) / 3, 0.5)

    # An invariant pitch must match this invocation's physical layout.
    pitched_update <- verify(function(a, x, pitch) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a)))
            a[i, j] <- a[(j - 1L) * pitch + i] + x[i]
        list(a, i, j)
    })
    pitched_group <- verify(function(a, x, pitch) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (i in seq_len(nrow(a))) s <- s + a[(j - 1L) * pitch + i]
            x[j] <- s
        }
        list(x, i, j, s)
    })
    pitched_tile <- verify(function(a, x, pitch) {
        for (j in seq_len(4L)) for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L))
                s <- s + a[(j - 1L) * pitch + i] * a[i + pitch * (k - 1L)]
            x[k, j] <- s
        }
        list(x, i, j, k, s)
    })
    used <- 0L
    for (pitch in c(5L, 4L, 5L)) {
        pitched_data <- matrix(seq_len(20L) / 7, 5L)
        matches <- pitch == 5L
        used <- used + as.integer(packed && matches)
        s <- pitched_update(if (matches) 16L else 12L, pitched_data, rep(1, 5L), pitch)
        stopifnot(s["kernels"] == 1, s["update_panels"] == used)
        s <- pitched_group(if (matches) 20L else 16L, pitched_data, numeric(4L), pitch)
        stopifnot(s["kernels"] == 1)
        s <- pitched_tile(if (matches) 80L else 64L, pitched_data, matrix(1, 5L, 4L), pitch)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == used)
    }

    # In j*p - q, both p and q have to equal the runtime row count.
    distributed_panel <- verify(function(a, x, p, q) {
        for (j in seq_len(4L)) for (i in seq_len(5L))
            a[i, j] <- a[j * p - q + i] + x[i]
        list(a, i, j)
    })
    dynamic_group <- verify(function(a, x, p, q) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L)) s <- s + a[p * j - q + i]
            x[j] <- s
        }
        list(x, i, j, s)
    })
    reordered_group <- verify(function(a, x, p, q) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L)) s <- s + a[i - q + p * j]
            x[j] <- s
        }
        list(x, i, j, s)
    })
    distributed_tile <- verify(function(a, x, p, q) {
        for (j in seq_len(4L)) for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L))
                s <- s + a[j * p - q + i] * a[k * p - q + i]
            x[k, j] <- s
        }
        list(x, i, j, k, s)
    })
    used <- 0L
    for (p in 5L:6L) for (q in c(5L, 4L, 5L)) {
        data <- matrix(seq_len(30L) / 7, 5L)
        matches <- p == 5L && q == 5L
        used <- used + as.integer(packed && matches)
        s <- distributed_panel(16L, data, rep(1, 5L), p, q)
        stopifnot(s["kernels"] == 1, s["update_panels"] == used)
        s <- dynamic_group(if (matches) 20L else 16L, data, numeric(4L), p, q)
        stopifnot(s["kernels"] == 1)
        # The reordered expression only becomes a contiguous column
        # after both runtime assumptions have been proved.
        reordered_group(if (matches) 20L else 0L, data, numeric(4L), p, q)
        s <- distributed_tile(if (matches) 80L else 64L, data, matrix(0, 4L, 4L), p, q)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == used)
    }

    # Every intermediate must fit on this shape. Grouped columns and
    # the ordered reduction over residual columns share the same proof.
    early_sum <- verify(function(x, y, p, n) {
        for (j in seq_len(n)) {
            s <- 0
            for (i in seq_len(6L)) s <- s + x[i + j * p - p]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    early_difference <- verify(function(x, y, p, n) {
        for (j in seq_len(n)) {
            s <- 0
            for (i in seq_len(6L)) s <- s + x[i - p + j * p]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    shifted_axes <- verify(function(x, y, n) {
        for (j in seq_len(n)) {
            s <- 0
            for (i in seq_len(5L)) s <- s + x[(i + 1L) - 1L, j + 1L - 1L]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    early_panel <- verify(function(x, y, p) {
        for (j in seq_len(4L)) for (i in seq_len(5L))
            x[i, j] <- x[i + j * p - p] + y[i]
        list(x, i, j)
    })
    early_tile <- verify(function(x, y, p) {
        for (j in seq_len(4L)) for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(5L)) s <- s + x[i + k * p - p] * x[i, j]
            y[k, j] <- s
        }
        list(y, i, j, k, s)
    })
    for (n in c(5L, 3L, 8L)) {
        data <- matrix(seq_len(48L) / 7, 6L)
        for (check in list(early_sum, early_difference)) for (p in c(6, 5, 6)) {
            s <- check(if (p == 6) 6L * n else 0L, data, numeric(8L), p, n)
            stopifnot(s["kernels"] == 1)
        }
        shifted_axes(4L * n + 4L * (n %/% 4L), data, numeric(8L), n)
    }
    used <- 0L
    for (p in c(6L, 5L, 6L)) {
        used <- used + as.integer(packed && p == 6L)
        s <- early_panel(if (p == 6L) 16L else 12L, data, rep(1, 6L), p)
        stopifnot(s["update_panels"] == used)
        s <- early_tile(if (p == 6L) 80L else 0L, data, matrix(0, 4L, 4L), p)
        stopifnot(s["reduction_tiles"] == used)
    }

    intervening <- verify(function(x, y, offset) {
        for (i in seq_len(8L)) {
            x[1L] <- 1
            x[i + offset] <- i + 3
            y[i] <- x[i + x[1L]]
        }
        list(x, y, i)
    })
    for (offset in c(16L, 0L, 16L))
        intervening(if (offset == 0L) 0L else 8L, seq_len(32L) / 7, numeric(8L), offset)
    chained_store <- verify(function(x, y) {
        for (i in seq_len(8L)) {
            x[1L] <- 1
            x[2L] <- x[1L]
            y[i] <- x[i + x[2L]]
        }
        list(x, y)
    })
    chained_store(8L, seq_len(32L) / 3, numeric(8L))

    # A counted step or post-test may use a stable value assigned
    # within the loop. A pre-test must still see the incoming binding.
    copied_step <- verify(function(x, step) {
        i <- 1L
        while (i <= 8L) {
            a <- step
            x[i] <- x[i] + 3
            i <- i + a
        }
        list(x, i, a)
    })
    copied_limit <- verify(function(x, n) {
        i <- 1L
        repeat {
            m <- n
            x[i] <- x[i] + 3
            i <- i + 1L
            if (i > m + 1L) break
        }
        list(x, i, m)
    })
    assigned_step <- verify(function(x, step, at) {
        i <- 1
        while (i <= 8) {
            x[at] <- step
            x[i] <- x[i] + 3
            i <- i + x[at]
        }
        list(x, i)
    })
    for (step in 1L:2L) {
        copied_step(8L / step, seq_len(16L) / 3, step)
        assigned_step(8L / step, seq_len(16L) / 3, as.double(step), 12L)
        assigned_step(0L, seq_len(16L) / 3, as.double(step), 1L)
    }
    copied_limit(8L, seq_len(16L) / 3, 7L)
    # Use the last store to this physical cell, including inside an
    # arithmetic expression. Recheck the layout and selector on reuse.
    aliased_step <- verify(function(x, y, k, at) {
        i <- 1
        while (i <= 8) {
            x[1L, 2L] <- k
            y[i] <- i
            i <- i + 2 * x[at + 0L]
        }
        list(x, y, i)
    })
    aliased_limit <- verify(function(x, y, k) {
        i <- 1
        repeat {
            x[1L] <- k
            y[i] <- i
            i <- i + 1
            if (i > 8 * x[1L, 1L]) break
        }
        list(x, y, i)
    })
    assigned_offset <- verify(function(x, y, k) {
        for (i in seq_len(8L)) {
            x[1L, 1L] <- k
            y[i] <- x[i + abs(x[1L])]
        }
        list(x, y, i)
    })
    for (rows in c(4L, 2L, 4L)) {
        data <- matrix(1, rows, 8L)
        for (at in c(3L, 5L)) {
            s <- aliased_step(if (at == rows + 1L) 2L else 4L, data, numeric(8L), 2, at)
            stopifnot(s["kernels"] == 1)
        }
        data[1L] <- NA_real_
        aliased_limit(rows * 2L, data, numeric(8L), rows / 4)
        assigned_offset(8L, data, numeric(8L), -as.double(rows))
    }
    # A varying store can repair an unusable incoming selector. Failed
    # speculation must leave the first iteration to checked native code.
    repaired_index <- verify(function(x, y) {
        for (i in seq_len(8L)) {
            x[i] <- 1
            y[i] <- x[i + x[x[1L]]]
        }
        list(x, y, i)
    })
    repaired_step <- verify(function(x, y) {
        i <- 1
        while (i <= 8) {
            x[i] <- 1
            y[i] <- i
            i <- i + x[1L]
        }
        list(x, y, i)
    })
    repaired_limit <- verify(function(x, y) {
        i <- 1
        repeat {
            x[i] <- 1
            y[i] <- i
            i <- i + 1
            if (i > 8 * x[1L]) break
        }
        list(x, y, i)
    })
    for (check in list(repaired_index, repaired_step, repaired_limit))
        for (initial in c(NA_real_, 0.5, 1, 0))
            check(0L, c(initial, rep(1, 15L)), numeric(8L))

    # A selector dependency survives several scalar definitions. It can
    # change after the last read, including in the final iteration.
    captured_step <- verify(function(x, at) {
        i <- 1
        y <- numeric(8L)
        while (i <= 8) {
            t <- x[at]
            h <- t + 0
            x[i] <- 2
            y[i] <- i
            i <- i + h
        }
        list(i, y, x, h, t)
    })
    captured_test <- verify(function(x, at) {
        i <- 1
        y <- numeric(8L)
        repeat {
            t <- x[at]
            h <- t + 0
            x[i] <- 2
            y[i] <- i
            i <- i + 1
            if (i > h) break
        }
        list(i, y, x, h, t)
    })
    for (at in c(2L, 9L, 8L, 2L)) {
        elements <- if (at == 2L) 0L else 8L
        s <- captured_step(elements, rep(1, 9L), at)
        stopifnot(s["kernels"] == 1)
        s <- captured_test(elements, rep(8, 9L), at)
        stopifnot(s["kernels"] == 1)
    }
    incoming_limit <- verify(function(x, m) {
        i <- 1L
        while (i <= m) {
            m <- 8L
            x[i] <- x[i] + 3
            i <- i + 1L
        }
        list(x, i, m)
    })
    incoming_limit(0L, seq_len(16L) / 3, 0L)

    # A stride held in the destination must survive until its last use.
    # A conflicting write changes the next column's actual displacement.
    writable_group <- verify(function(x, y, at) {
        for (j in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L)) s <- s + x[(j - 1L) * y[at] + i]
            y[j] <- s
        }
        list(y, i, j, s)
    })
    writable_tile <- verify(function(x, y, col) {
        for (j in seq_len(4L)) for (k in seq_len(4L)) {
            s <- 0
            for (i in seq_len(3L))
                s <- s + x[(j - 1L) * y[1L, col] + i] * x[i, k]
            y[k, j] <- s
        }
        list(y, i, j, k, s)
    })
    writable_panel <- verify(function(x, y, col) {
        for (j in seq_len(4L)) for (i in seq_len(nrow(y) - 1L))
            y[(j - 1L) * y[1L, col] + i] <- y[i, j] + x[i]
        list(y, i, j)
    })
    for (at in c(5L, 1L)) {
        writable_group(if (at == 5L) 12L else 8L, matrix(2, 3L, 14L), rep(3, 5L), at)
        s <- writable_tile(if (at == 5L) 48L else 44L, matrix(2, 3L, 14L),
                           matrix(3, 4L, 5L), at)
        stopifnot(s["kernels"] == 1, s["reduction_tiles"] == as.integer(packed))
        # Changing the stride in column one also creates a distance-one
        # dependence in column two. The last two columns still pair.
        s <- writable_panel(if (at == 5L) 8L else 4L, rep(1, 3L), matrix(3, 3L, 5L), at)
        stopifnot(s["kernels"] == 1, s["update_panels"] == as.integer(packed))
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
    fractional(10L, x)

    # Fractional counters can have an exact integral address progression.
    # Verify signed steps, computed limits, odd tails and data uses.
    dyadic <- verify(function(x, from, to, by) {
        for (i in seq.int(from, to, by = by)) {
            j <- 4 * i
            x[j] <- x[j] + i
        }
        list(x, i, j)
    })
    dyadic(19L, x, 0.25, 4.75, 0.25)
    dyadic(18L, x, 4.75, 0.5, -0.25)
    dyadic(10L, x, 5, 0.25, -0.5)
    precise_repeat <- verify(function(x, step) {
        i <- 5
        repeat {
            x[4 * i] <- x[4 * i] + i
            i <- i - step
            if (i <= 0) break
        }
        list(x, i)
    })
    precise_repeat(20L, x, 0.25)
    precise_repeat(10L, x, 0.5)
    precise_while <- verify(function(x, step) {
        i <- 0
        while (i < 5) {
            i <- i + step
            j <- 4 * i
            x[j] <- i
        }
        list(x, i, j)
    })
    precise_while(20L, x, 0.25)
    precise_while(10L, x, 0.5)
    # An inexact decimal counter must keep R's repeated additions.
    rounded <- verify(function(x, step) {
        i <- 0
        while (i < 1) {
            x[1L] <- i
            i <- i + step
        }
        list(x, i)
    })
    for (step in c(0.25, 0.1, 0.125)) {
        s <- rounded(if (step == 0.1) 0L else 1 / step, x, step)
        stopifnot(s["kernels"] == 1)
    }

    # Fractional intermediates are valid when the final address is integral.
    divided <- verify(function(x, d) {
        for (i in seq.int(2L, 20L, by = 2L)) {
            j <- i / d + length(x) / 2
            x[j] <- x[i] + i
        }
        list(x, i, j)
    })
    for (d in c(2, 1)) divided(10L, x, d)
    fractional_term <- verify(function(x, d) {
        for (i in seq.int(2L, 20L, by = 2L)) {
            j <- (i / d) * d
            x[j] <- x[i] + i
        }
        list(x, i, j)
    })
    fractional_term(10L, x, 2)
    fractional_term(10L, x, 4)

    # A fixed remainder makes both floor division and modulo affine.
    # A divisor that introduces a wrap must retain scalar evaluation.
    quotient <- verify(function(x, y, d) {
        for (i in seq.int(2L, 20L, by = 2L)) {
            j <- i %/% d + 1L
            r <- (i - 1L) %% d
            y[j] <- x[i] + r
        }
        list(y, i, j, r)
    })
    for (d in c(2L, 3L, 1L, 2L)) {
        s <- quotient(if (d == 3L) 0L else 10L, x, x, d)
        stopifnot(s["kernels"] == 1)
    }
    quotient(10L, x, x, 2)
    signed_division <- verify(function(x, d) {
        for (i in 10L:1L) {
            k <- -4L * i + 1L
            j <- k %/% d
            x[21L + j] <- x[21L + k %/% d] + k %% d
        }
        list(x, i, j)
    })
    for (d in c(-2L, 2L, -4L, 4L)) signed_division(10L, x, d)
    direct_division <- verify(function(x, d) {
        for (i in seq.int(19L, 1L, by = -2L))
            x[1L + i %/% d] <- x[1L + i %/% d] + i
        x
    })
    direct_division(10L, x, 2L)
    direct_division(0L, x, 3L)

    fraction_division <- verify(function(x, d) {
        for (i in seq(0.25, 5, by = 0.5)) {
            j <- i %/% d + 1L
            r <- i %% d
            x[j] <- x[j] + r
        }
        list(x, i, j, r)
    })
    fraction_division(10L, x, 0.5)
    fraction_division(0L, x, 1)

    # On a finite range the remainder can vary linearly. The same
    # cached kernel must detect a wrap even at the final position.
    wrapped <- verify(function(x, d) {
        for (i in seq_along(x)) {
            q <- (i - 1L) %/% d
            r <- (i - 1L) %% d
            x[1L + r] <- 3 * i + q
        }
        list(x, i, q, r)
    })
    for (d in c(8L, 7L, 4L, 9L)) {
        s <- wrapped(if (d >= 8L) 8L else 0L, x[1:8], d)
        stopifnot(s["kernels"] == 1)
    }
    remainder <- verify(function(x) {
        for (i in seq_along(x)) x[1L + (i - 1L) %% length(x)] <- 3 * i
        x
    })
    remainder(8L, x[1:8])
    slope <- verify(function(x, d) {
        for (i in 8L:1L) {
            a <- (d + 1L) * (i - 1L)
            j <- a %/% d
            k <- a %% d
            x[1L + j] <- x[1L + k] * 2
        }
        list(x, i, j, k)
    })
    slope(8L, x, 8L)
    slope(0L, x, 7L)

    increments <- verify(function(x, by) {
        i <- 1L
        while (i <= length(x) - 2L) {
            x[i] <- x[i + 2L] + 1
            i <- i + by
        }
        list(x, i)
    })
    for (by in 1L:4L) increments(1L + 11L %/% by, x[1L:14L], by)
    decreasing_step <- verify(function(x, by) {
        i <- length(x)
        repeat {
            i <- i - by[1L]
            x[i] <- x[i] * 2
            if (i == 2L) break
        }
        list(x, i)
    })
    decreasing_step(6L, x[1L:14L], c(2L, 3L))
    decreasing_step(4L, x[1L:14L], c(3L, 2L))
    variable_step <- verify(function(x, delta) {
        i <- 1
        while (i <= 10) {
            x[2 * i] <- x[2 * i] + 1
            i <- delta + i
        }
        list(x, i)
    })
    for (delta in c(1, 0.5, 2)) {
        s <- variable_step(if (delta == 0.5) 19L else 10L / delta, x, delta)
        stopifnot(s["kernels"] == 1)
    }

    # Every counter is even, so 0.5 is exact across the entire sequence.
    scaled <- verify(function(x, scale) {
        y <- numeric(length(x))
        for (i in seq.int(2L, length(x), by = 2L)) y[i * scale] <- x[i]
        y
    })
    for (scale in c(1, 0.5, 1, 0.5, 1)) {
        s <- scaled(20L, x, scale)
        stopifnot(s["kernels"] == 1)
    }

    # The rounded products of 0.1 happen to be integral for these
    # counters. Without an exact proof, check each index natively.
    tenths <- verify(function(x, scale) {
        y <- numeric(length(x))
        for (i in seq.int(10L, length(x), by = 10L)) y[i * scale] <- x[i]
        y
    })
    for (scale in c(1, 0.1, 0.5, 0.1, 1)) {
        s <- tenths(if (scale == 0.1) 0L else 4L, x, scale)
        stopifnot(s["kernels"] == 1)
    }

    signed_scale <- verify(function(x, scale) {
        for (i in seq.int(2L, 20L, by = 2L)) {
            j <- -scale
            x[11L + j * i] <- i
            x[21L + (-0.5) * i] <- x[11L + (-scale) * i]
        }
        list(x, i, j)
    })
    signed_scale(10L, x, 0.5)

    # A fixed element can also supply the factor in a counted loop.
    scaled_rows <- verify(function(a, factors) {
        i <- 8L
        while (i > 0L) {
            a[i * factors[1L], 2L] <- a[i, 1L]
            i <- i - 2L
        }
        list(a, i)
    })
    scaled_rows(4L, a, c(0.5, 1))
    scaled_rows(4L, a, c(1, 1))

    # A double intermediate may exceed the R integer range and still
    # be exact. Losing an odd increment at 2^53 requires scalar order.
    translated <- verify(function(x, offset) {
        for (i in seq_along(x)) x[(i + offset) - offset] <- x[i] + 1
        x
    })
    for (offset in c(0, 2^31 - 1, -2^40, 2^53 - 40, 0)) {
        s <- translated(40L, x, offset)
        stopifnot(s["kernels"] == 1)
    }
    rounded_translation <- verify(function(x, offset) {
        for (i in seq_len(16L)) x[(i + offset) - offset + 1] <- i
        list(x, i)
    })
    for (offset in c(2^48, 2^53, 2^48))
        rounded_translation(if (offset == 2^53) 0L else 16L, x, offset)
    scaled_translation <- verify(function(x, scale) {
        for (i in seq_len(16L)) {
            a <- i * scale
            x[a / scale] <- a
        }
        list(x, i, a)
    })
    for (scale in c(2^100, 2^-100, -2^60, 0.5))
        scaled_translation(16L, x, scale)

    large_sequence <- verify(function(x, shift) {
        for (i in seq(shift + 1, shift + 16, by = 1))
            x[i - shift] <- x[i - shift] + 1
        list(x, i)
    })
    large_counter <- verify(function(x, i, shift) {
        while (i <= shift + 16) {
            x[i - shift] <- x[i - shift] + 1
            i <- i + 1
        }
        list(x, i)
    })
    large_reverse <- verify(function(x, i, shift) {
        repeat {
            x[i - shift] <- i
            i <- i - 1
            if (i <= shift) break
        }
        list(x, i)
    })
    for (shift in c(1, 2^31, -2^40, 2^41 + 0.5, 1)) {
        large_sequence(16L, x, shift)
        large_counter(16L, x, shift + 1, shift)
        large_reverse(16L, x, shift + 16, shift)
    }
    small_counter <- verify(function(x, i, step) {
        while (i <= 16 * step) {
            x[i / step] <- i
            i <- i + step
        }
        list(x, i)
    })
    for (step in c(2^-100, 2^100, 0.25, 2^-1074)) {
        if (step > 0) small_counter(16L, x, step, step)
    }

    # A skipped optional access in an outer loop leaves independent
    # inner bounds and dependences to their own proofs.
    checked_inner <- verify(function(x, y, first) {
        for (j in first:(first + 3L)) {
            if (j > 0L) y[j] <- 0
            for (i in seq_len(length(x) - 1L)) x[i] <- x[i + 1L] * 0.5
        }
        list(x, y, i, j)
    })
    checked_panel <- verify(function(a, x, y, first) {
        for (k in first:(first + 3L)) {
            if (k > 0L) y[k] <- 0
            for (j in seq_len(4L)) for (i in seq_len(6L))
                a[i, j] <- a[i, j] + x[i]
        }
        list(a, y, i, j, k)
    })
    for (call in seq_len(3L)) {
        first <- call %% 2L
        s <- checked_inner(64L, seq_len(17L) / 3, numeric(4L), first)
        stopifnot(s["kernels"] == 1)
        s <- checked_panel(96L, matrix(1, 6L, 4L), rep(1, 6L), numeric(4L), first)
        stopifnot(s["kernels"] == 1, s["update_panels"] == 4L * call * as.integer(packed))
    }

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

    # The last definition before each access determines its address. Check
    # the type and value of every local after complete pairs and odd tails.
    temporary <- verify(function(x, scale, start, stop) {
        for (i in start:stop) {
            j <- scale * i
            x[j] <- x[j] * 2
        }
        list(x, i, j)
    })
    for (scale in list(2L, 2)) {
        temporary(20L, x, scale, 1L, 20L)
        temporary(19L, x, scale, 19L, 1L)
    }
    reassigned <- verify(function(x, lag) {
        for (i in 4L:35L) {
            j <- i
            source <- j + lag
            j <- 0L + i
            x[j] <- x[source] + j
            x[i] <- x[i] * 2
            j <- j + 1L
        }
        list(x, i, source, j)
    })
    for (lag in -2:2) reassigned(if (lag == -1L) 0L else 32L, x, lag)
    alias <- verify(function(x) {
        for (i in seq_along(x)) {
            x[i] <- x[i] + 1
            x[i + 0L] <- x[i + 0L] * 2
        }
        x
    })
    alias(40L, x)
    layout <- verify(function(a, cols) {
        for (k in seq_along(cols))
            for (i in nrow(a):1L) {
                j <- cols[k]
                row <- nrow(a) + 1L - i
                at <- (j - 1L) * nrow(a) + row
                a[row, j] <- a[at] * 2 + k
            }
        list(a, k, i, row, j, at)
    })
    layout(24L, a, c(3L, 1L, 3L))
    layout(24L, a, c(7, 4, 1))
    stepped_local <- verify(function(x, scale) {
        for (i in seq.int(2L, length(x), by = 2L)) {
            j <- i * scale
            x[j] <- x[j] + i
        }
        list(x, i, j)
    })
    for (scale in c(1, 0.5, 1)) stepped_local(20L, x, scale)
    # Redefining a previously affine local with a varying selector must
    # prevent reuse of the original position.
    overwritten <- verify(function(x, idx) {
        for (i in seq_along(idx)) {
            j <- i
            x[j] <- x[j] + 1
            j <- idx[i]
            x[j] <- x[j] * 2
        }
        list(x, j)
    })
    overwritten(0L, x, c(2L, 2L, 1L, 3L))

    # Invariant bounds include dimension arithmetic and fixed selectors.
    # A fractional comparison still defines an exact set of counter values.
    computed <- verify(function(x) {
        i <- 1L
        while (i <= length(x) - 1L) {
            x[i] <- x[i] + x[i + 1L]
            i <- i + 1L
        }
        list(x, i)
    })
    for (n in c(2L, 12L, 13L)) computed(n - 1L, x[seq_len(n)])
    bound <- verify(function(a, limit) {
        i <- 0L
        while (nrow(a) - limit[1L] > i) {
            i <- 1L + i
            j <- 2L * i - 1L
            a[i, 1L] <- a[j, 2L] + i
        }
        list(a, i, j)
    })
    for (skip in c(5, 5.5, 4)) {
        s <- bound(ceiling(nrow(a) - skip), a, c(skip, 1))
        stopifnot(s["kernels"] == 1)
    }
    endpoint <- verify(function(x, to, step) {
        for (i in seq(1, to, by = step)) x[i] <- i
        list(x, i)
    })
    for (to in c(10, 10.5, 10.1)) {
        endpoint(10L, x, to, 1)
        endpoint(5L, x, to, 2)
    }
    # R clips an overshoot within the sequence length tolerance.
    clipped <- verify(function(x, to, step) {
        for (i in seq(1, to, by = step)) x[1L] <- i
        list(x, i)
    })
    clipped(0L, x, 10 - 1e-11, 1)
    clipped(0L, x, -8 + 1e-11, -1)
    clipped(10L, x, -8.1, -1)
    decimal_limit <- verify(function(x, to) {
        i <- 0
        while (i < to) {
            x[4 * i + 1] <- i
            i <- i + 0.25
        }
        list(x, i)
    })
    for (to in c(2.1, 2.5, 2.6, 3)) decimal_limit(ceiling(4 * to), x, to)
    prior <- verify(function(x) {
        i <- length(x)
        repeat {
            if (i <= length(x) / 2) break
            j <- i - 1L
            x[j] <- x[j] + i
            i <- i - 2L
        }
        list(x, i, j)
    })
    prior(10L, x)
    post <- verify(function(x) {
        i <- 0L
        repeat {
            i <- i + 2L
            j <- i - 1L
            x[j] <- x[i] * 2
            if (length(x) - 2L == i) break
        }
        list(x, i, j)
    })
    post(19L, x)
    changing_bound <- verify(function(x) {
        i <- 1L
        while (i <= x[1L] + 1L) {
            x[i] <- x[i] + 1
            i <- i + 1L
        }
        list(x, i)
    })
    changing_bound(0L, rep(4, 10L))
    # An equality target between two steps is unreachable. A body exit
    # still terminates the ordinary native loop.
    missed <- verify(function(x, n) {
        i <- 1L
        while (i != n + 1L) {
            if (i >= 10L) break
            x[i] <- x[i] + 1
            i <- i + 2L
        }
        list(x, i)
    })
    missed(0L, x, 7L)
    # The sign of a zero counter is observable when it supplies data.
    zero <- verify(function(x, from) {
        for (i in seq(from, -6, by = -2)) {
            j <- 1 - i
            x[j] <- i
        }
        list(x, j, i)
    })
    zero(4L, x, -0)
    zero(4L, x, 0)
    down <- verify(function(x, i) {
        while (i >= 1 - 8) {
            j <- 1 - i
            x[j] <- i
            i <- i - 1
        }
        list(x, i, j)
    })
    down(8L, x, -0)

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
    running(0L, x)

    # Integer temporaries must detect overflow before a subsequent
    # subtraction cancels it. Only the failed call should warn and retry.
    offset <- function(x, by) {
        for (i in seq_along(x)) {
            j <- i + by
            x[i] <- x[i] + (j - by)
        }
        list(x, i, j)
    }
    observe <- function(f, by) {
        force(by)
        warnings <- character()
        value <- withCallingHandlers(f(x, by), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, warnings)
    }
    g <- accelerate(offset)
    for (by in c(2L, .Machine$integer.max - 39L, 3L))
        stopifnot(identical(observe(g, by), observe(offset, by)))
    s <- counts(g)
    stopifnot(s["kernels"] == 1, s["runs"] == 2, s["retries"] == 1,
              s["simd_elements"] == 2 * paired(40L))

    # A legal linear position can have i > nrow(b). An intermediate
    # overflow in that row still produces R's warnings and missing values.
    spill_overflow <- function(a, b, v) {
        for (j in seq_len(4L)) for (i in seq_len(4L))
            a[i, j] <- a[i, j] + v[i] +
                b[(i - nrow(b) + 2147483647L) - 2147483647L + nrow(b) * j]
        a
    }
    g <- accelerate(spill_overflow)
    observe_spill <- function(f, pitch) {
        args <- list(matrix(0, 4L, 4L), matrix(seq_len(24L) / 5, pitch), rep(1, 4L))
        warnings <- character()
        value <- withCallingHandlers(do.call(f, args), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, warnings)
    }
    for (pitch in c(4L, 3L, 4L))
        stopifnot(identical(observe_spill(g, pitch), observe_spill(spill_overflow, pitch)))
    s <- counts(g)
    stopifnot(s["kernels"] == 1, s["runs"] == 2, s["retries"] == 1,
              s["update_panels"] == 2L * as.integer(packed))

    # A row copied through a local must fit the current row count, even
    # when the flattened address would fit inside the next column.
    rows <- function(a) {
        for (i in 1L:8L) {
            j <- i
            a[j, 1L] <- i + 1
        }
        list(a, i, j)
    }
    g <- accelerate(rows)
    for (n in c(8L, 6L, 12L)) {
        m <- matrix(seq_len(24L) / 7, n)
        expected <- tryCatch(rows(m), error = conditionMessage)
        stopifnot(identical(tryCatch(g(m), error = conditionMessage), expected),
                  identical(m, matrix(seq_len(24L) / 7, n)))
    }
    s <- counts(g)
    stopifnot(s["kernels"] == 1, s["runs"] == 2, s["retries"] == 1,
              s["simd_elements"] == 2 * paired(8L))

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
    for (i in 1L:6L) expected[2L * i] <- expected[2L * i] + i
    accelerate(for (i in 1L:6L) {
        index <- 2L * i
        y[index] <- y[index] + i
    })
    stopifnot(identical(y, expected), identical(i, 6L), identical(index, 12L))
})
