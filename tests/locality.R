library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    paired <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    blocks <- attr(stats(accelerate(function(x) x + 1)), "block_rows")
    strips <- function(n, minimum = 2L) {
        if (n < minimum * blocks$transpose) 0 else ceiling(n / blocks$transpose)
    }
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    # Keep the same compiled kernel as the bounds and the profitable order change.
    check <- function(f) {
        g <- accelerate(f)
        function(panels, ...) {
            args <- list(...)
            before <- stats(g)
            stopifnot(same(do.call(g, args), do.call(f, args)))
            delta <- stats(g) - before
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      delta["update_panels"] == panels)
            invisible(delta)
        }
    }
    values <- function(n, p) matrix((seq_len(n * p) %% 19L - 8) / 3, n)
    rows <- check(function(a, x) {
        for (i in seq_len(nrow(a))) {
            for (j in seq_len(ncol(a))) {
                tmp <- a[i, j] - x[i] * 0.25
                a[i, j] <- tmp
            }
        }
        list(a, i, j, tmp)
    })
    for (n in c(1L, 15L, 16L, 32767L, 32768L, 32769L, 31L)) {
        x <- seq_len(n) / 7
        rows(if (n < 16L) 0 else ceiling(n / blocks$stream), values(n, 3L), x)
        rows(0, values(n, 1L), x)
    }
    transpose <- check(function(a, b) {
        for (j in ncol(a):1L)
            for (i in nrow(a):1L) a[i, j] <- a[i, j] - b[j, i]
        list(a, i, j)
    })
    for (n in c(31L, 32L, 33L, 63L, 64L, 65L, 1L)) {
        a <- values(n, 9L)
        transpose(strips(n), a, values(256L, n))
        transpose(0, a, values(257L, n))
    }
    # The physical pitch depends on the storage type. Competing inputs
    # retain strips even when neither pitch is aligned.
    transpose(strips(65L), values(65L, 9L), values(64L, 65L))
    transpose(0, values(65L, 9L), matrix(seq_len(64L * 65L), 64L))
    transpose(strips(65L), values(65L, 9L), matrix(seq_len(128L * 65L), 128L))
    product <- check(function(a, b, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i] * x[j, i]
        a
    })
    for (n in c(63L, 64L, 768L))
        product(strips(n), values(n, 9L), values(129L, n), values(131L, n))
    # Distinguish shifted reads from reuse of the very same cell.
    for (other in list(quote(b[j, i]), quote(b[j + 1L, i]), quote(b[j, i + 1L]),
                       quote(b[j + offset, i]), quote(b[j, i + offset]))) {
        f <- function(a, b, offset) NULL
        body(f) <- substitute({
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- b[j, i] * Y
            a
        }, list(Y = other))
        check(f)(if (identical(other, quote(b[j, i]))) 0 else strips(65L), values(65L, 9L), values(129L, 66L), 1L)
    }
    # Unsplit columns can share x[i]. Switch between grouping and tiling
    # on the same kernel, including an odd final column and row.
    for (f in list(
        function(a, b, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- x[i] + b[j, i]
            list(a, i, j)
        },
        function(a, b, x) {
            j <- 1L
            while (j <= ncol(a)) {
                for (i in seq_len(nrow(a))) a[i, j] <- x[i] + b[j, i]
                j <- j + 1L
            }
            list(a, i, j)
        },
        function(a, b, x) {
            j <- 1L
            repeat {
                for (i in seq_len(nrow(a))) a[i, j] <- x[i] + b[j, i]
                j <- j + 1L
                if (j > ncol(a)) break
            }
            list(a, i, j)
        }
    )) {
        shared <- check(f)
        for (n in c(2L, 65L, 3L, 1025L, 1L)) {
            panels <- strips(n)
            s <- shared(panels, values(n, 9L), values(256L, n), seq_len(n) / 7)
            stopifnot((sum(s[c("jammed_by_2", "jammed_by_4")]) > 0) == (panels == 0))
        }
    }
    # Change both the shape and the physical stride on one kernel.
    # Unsplit columns keep the ordinary loop and count no panels.
    f <- function(a, b) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i]
        list(a, i, j)
    }
    g <- accelerate(f)
    for (shape in list(c(2L, 257L, 0L), c(257L, 4097L, 0L), c(256L, 256L, strips(256L)),
                       c(1024L, 17L, 0L), c(1025L, 17L, strips(1025L)),
                       c(2047L, 1025L, strips(2047L)), c(65L, 65L, 0L))) {
        a <- values(shape[1L], shape[2L])
        b <- t(a)
        before <- stats(g)
        stopifnot(same(g(a, b), f(a, b)))
        delta <- stats(g) - before
        stopifnot(delta["update_panels"] == shape[3L], delta["runs"] == 1,
                  delta["retries"] == 0, stats(g)["kernels"] == 1)
    }
    # Repeated writes reuse a strip of the same output across input columns.
    accumulate <- check(function(a, b) {
        for (j in seq_len(nrow(b)))
            for (i in seq_along(a)) a[i] <- a[i] + b[j, i]
        list(a, i, j)
    })
    for (n in c(63L, 64L, 257L, 2047L))
        accumulate(strips(n), numeric(n), values(257L, n))
    # The original native test handles exits that cannot be precomputed.
    counted_columns <- check(function(a, b, limit) {
        j <- 1
        while (j <= limit) {
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + b[j, i]
            j <- j + 1
        }
        list(a, i, j)
    })
    for (limit in c(3, 3.5, 3))
        counted_columns(if (limit == 3) strips(65L) else 0, values(65L, 3L), values(256L, 65L), limit)
    counted_columns(0, values(2L, 9L), values(9L, 2L), 9)
    across <- check(function(a, b) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + b[j, i]
        a
    })
    for (n in c(16L, 31L, 32L, 33L))
        across(strips(n, 1L), values(n, 65L), values(65L, n))
    # Each row sees all the original passes in order, including cancellation.
    passes <- check(function(a, x) {
        for (k in seq_along(x))
            for (i in seq_along(a)) a[i] <- a[i] + x[k]
        list(a, i, k)
    })
    for (n in 511:513)
        passes(if (n > blocks$panel) ceiling(n / blocks$panel) else 0, seq_len(n) / 7, c(1e20, -1e20, 1, -0.0))

    # Preserve per-row dependences, private cell variables and storage types.
    check(function(a, x) {
        for (i in seq.int(1L, nrow(a), by = 2L))
            for (j in 2L:ncol(a)) a[i, j] <- a[i, j - 1L] + x[i]
        list(a, i, j)
    })(1, matrix(0L, 41L, 9L), seq_len(41L))
    check(function(a) {
        for (i in seq(1, nrow(a), by = 2))
            for (j in seq_len(ncol(a)))
                if (a[i, j] > 0) a[i, j] <- sqrt(a[i, j])
        list(a, i, j)
    })(1, values(49L, 8L))
    check(function(a, b) {
        for (i in 1L:nrow(a))
            for (j in 1L:ncol(a)) {
                a[i, j] <- a[i, j] + b[i, j]
                b[i, j] <- a[i, j] * 0.5
            }
        list(a, b, i, j)
    })(1, values(37L, 8L), values(37L, 8L))

    # Counted loops can have a leading step or a post-test. Both counters
    # must finish at the R exit value, including a final partial tile.
    check(function(a, x) {
        i <- 0L
        while (i < nrow(a)) {
            i <- i + 1L
            j <- ncol(a)
            repeat {
                a[i, j] <- a[i, j] - x[j]
                j <- j - 1L
                if (j < 1L) break
            }
        }
        list(a, i, j)
    })(1, values(39L, 7L), seq_len(7L) / 5)
    check(function(a) {
        i <- nrow(a)
        repeat {
            j <- 1L
            while (j <= ncol(a)) {
                a[i, j] <- a[i, j] + 1
                j <- j + 1L
            }
            i <- i - 1L
            if (i < 1L) break
        }
        list(a, i, j)
    })(1, values(33L, 3L))

    numeric_counters <- function(a, x, one, by) {
        i <- one
        while (i <= nrow(a)) {
            j <- by
            while (j <= ncol(a)) {
                tmp <- a[i, j] - x[i]
                a[i, j] <- tmp
                j <- j + by
            }
            i <- i + one
        }
        list(a, i, j, tmp)
    }
    for (one in list(1, 1L)) for (by in list(1, 1L))
        check(numeric_counters)(1, values(41L, 7L), seq_len(41L) / 3, one, by)

    check(function(a) {
        for (i in seq(2, nrow(a), by = 1))
            for (j in seq(2, ncol(a), by = 1)) {
                tmp <- a[i - 1, j - 1] + 0.75
                a[i, j] <- tmp
            }
        list(a, i, j, tmp)
    })(1, values(65L, 33L))

    # Increasing and decreasing triangles, clipped at each tile boundary.
    check(function(a, b) {
        for (i in nrow(a):1L)
            for (j in seq_len(i)) a[i, j] <- a[i, j] - b[j, i]
        list(a, i, j)
    })(strips(65L), values(65L, 65L), values(65L, 65L))
    check(function(a) {
        for (i in 2L:(nrow(a) - 1L))
            for (j in (i + 1L):(i - 1L)) a[i, j] <- a[i, j] + i - j
        list(a, i, j)
    })(1, values(39L, 39L))
    triangular <- check(function(a, last) {
        for (i in 1L:nrow(a))
            for (j in i:last) a[i, j] <- a[i, j] * 0.25
        list(a, i, j)
    })
    for (last in c(41L, 12L, 1L)) triangular(as.integer(last != 12L), values(41L, 41L), last)

    # Equivalent unit-step triangles preserve the last temporary and
    # both integer and double counters, including the counted exit.
    check(function(a) {
        for (i in seq(1, nrow(a), by = 1))
            for (j in seq_len(i)) {
                tmp <- a[i, j] - 0.25
                a[i, j] <- tmp
            }
        list(a, i, j, tmp)
    })(1, values(33L, 33L))
    check(function(a) {
        for (i in seq_len(nrow(a)))
            for (j in seq.int(1L, i, by = 1L)) a[i, j] <- a[i, j] * 2
        list(a, i, j)
    })(1, values(33L, 33L))
    check(function(a) {
        for (i in seq_len(nrow(a))) {
            j <- 1L
            while (j <= i) {
                a[i, j] <- a[i, j] * 2
                j <- j + 1L
            }
        }
        list(a, i, j)
    })(1, values(33L, 33L))
    check(function(a) {
        for (i in nrow(a):1L) {
            j <- i
            repeat {
                a[i, j] <- a[i, j] * 2
                j <- j - 1L
                if (j < 1L) break
            }
        }
        list(a, i, j)
    })(1, values(33L, 33L))

    check(function(a, x) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a) - i + 1L)) a[i, j] <- a[i, j] + x[i]
        list(a, i, j)
    })(1, values(65L, 65L), seq_len(65L) / 7)
    check(function(a) {
        for (i in nrow(a):1L)
            for (j in (ncol(a) - i + 1L):1L) a[i, j] <- a[i, j] + 1
        list(a, i, j)
    })(1, values(65L, 65L))

    # Moving the integer offset across subtraction keeps the same slope.
    for (limit in list(quote(nrow(a) + 1L - i), quote(nrow(a) - (i - 1L)))) {
        f <- function(a) NULL
        body(f) <- substitute({
            for (i in seq_len(nrow(a)))
                for (j in seq_len(n)) a[i, j] <- a[i, j] + 1
            list(a, i, j)
        }, list(n = limit))
        check(f)(1, values(33L, 33L))
    }

    # When both bounds move together, every column can have an empty
    # intersection even though the strip itself spans many columns.
    rising <- check(function(a, offset) {
        for (i in seq_len(nrow(a))) {
            j <- i
            while (j < i + offset) {
                a[i, j] <- i
                j <- j + 1L
            }
        }
        list(a, i, j)
    })
    falling <- check(function(a, offset) {
        for (i in nrow(a):2L) {
            j <- i
            while (j >= i + offset) {
                j <- j - 1L
                a[i, j] <- i
            }
        }
        list(a, i, j)
    })
    for (offset in c(0L, 1L, 0L)) {
        rising(1, values(64L, 64L), offset)
        falling(1, values(65L, 64L), 1L - offset)
    }

    # Both endpoints move, including a partial strip at the centre.
    band <- check(function(a, x) {
        for (i in seq_len(nrow(a)))
            for (j in i:(ncol(a) - i + 1L)) a[i, j] <- a[i, j] + x[j, i]
        list(a, i, j)
    })
    for (p in c(129L, 130L, 91L))
        band(if (p < 129L) 0 else strips(65L), values(65L, p), values(p, 65L))

    # A row setup stays outside the column loop, once per original row.
    s <- check(function(a, x) {
        for (i in seq_len(nrow(a))) {
            v <- x[i]
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + v
        }
        list(a, i, j, v)
    })(0, values(65L, 33L), seq_len(65L) / 7)
    stopifnot(sum(s[c("jammed_by_2", "jammed_by_4")]) > 0)

    s <- check(function(a, x) {
        for (i in seq_len(nrow(a))) {
            v <- sqrt(x[i])
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + v
        }
        list(a, i, j, v)
    })(0, values(65L, 33L), seq_len(65L) / 7)
    stopifnot(sum(s[c("jammed_by_2", "jammed_by_4")]) > 0)

    # Aligned predecessors stay earlier in both orders. A diagonal
    # that points the other way is safe only with reversed columns.
    check(function(a) {
        for (i in 2L:nrow(a))
            for (j in 2L:ncol(a)) a[i, j] <- a[i - 1L, j - 1L] + 1
        a
    })(1, values(65L, 9L))
    diagonal <- check(function(a, first, last) {
        for (i in 2L:nrow(a))
            for (j in first:last) a[i, j] <- a[i - 1L, j + 1L] + 1
        a
    })
    diagonal(0, values(65L, 9L), 1L, 8L)
    diagonal(1, values(65L, 9L), 8L, 1L)
    # Mixed rank, carried scalar state and control transfers retain source order.
    check(function(a) {
        for (i in 1L:nrow(a))
            for (j in 1L:ncol(a)) a[i, j] <- a[j] + 1
        a
    })(0, values(65L, 9L))
    check(function(a) {
        s <- 0
        for (i in 1L:nrow(a))
            for (j in 1L:ncol(a)) {
                s <- s + a[i, j]
                a[i, j] <- s
            }
        list(a, s)
    })(0, values(65L, 9L))
    check(function(a) {
        for (i in 1L:nrow(a))
            for (j in 1L:ncol(a)) {
                if (a[i, j] < 0) break
                a[i, j] <- 0
            }
        list(a, i, j)
    })(0, values(65L, 9L))

    # Both memory layouts use the existing pass panels after interchange.
    for (layout in c("jk", "kj")) {
        f <- if (layout == "jk") function(a, x, y) {
            for (k in seq_len(ncol(x)))
                for (i in seq_len(nrow(a)))
                    for (j in seq_len(ncol(a)))
                        a[i, j] <- a[i, j] + x[i, k] * y[j, k]
            list(a, i, j, k)
        } else function(a, x, y) {
            for (k in seq_len(ncol(x)))
                for (i in seq_len(nrow(a)))
                    for (j in seq_len(ncol(a)))
                        a[i, j] <- a[i, j] + x[i, k] * y[k, j]
            list(a, i, j, k)
        }
        g <- accelerate(f)
        for (n in c(1L, 2L, 511L, 512L, 513L, 3L)) for (p in c(1L, 4L, 5L, 17L)) {
            a <- values(n, p)
            x <- values(n, 7L)
            y <- values(p, 7L)
            if (layout == "kj") y <- t(y)
            before <- stats(g)
            stopifnot(same(g(a, x, y), f(a, x, y)))
            delta <- stats(g) - before
            short <- p > 16L && layout == "jk" && n <= 3L
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      (delta["update_panels"] > 0) == (if (paired) !short else n >= 16L && p > 1L))
        }
        stopifnot(stats(g)["kernels"] == 1)
    }

    # A single row can stream short passes. Longer column inputs
    # reuse the existing register traversal even beyond 16 columns.
    short_pass <- check(function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a)))
                for (j in seq_len(ncol(a)))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    })
    for (m in c(4L, 5L, 511L, 1L)) {
        columns <- if (paired && m > 4L) 17 else 0
        s <- short_pass(columns, values(1L, 17L), values(1L, m), values(m, 17L))
        stopifnot(s["register_columns"] == columns)
    }

    # All permutations share the same pass order per result. A pass
    # already innermost can keep a short, wide result in registers.
    orders <- c("ijk", "ikj", "jik", "jki", "kij", "kji")
    for (order in orders) for (transposed in c(FALSE, TRUE)) {
        passes <- if (transposed) quote(for (k in seq_len(nrow(x))) NULL) else
            quote(for (k in seq_len(ncol(x))) NULL)
        loops <- list(i = quote(for (i in seq_len(nrow(a))) NULL),
                      j = quote(for (j in seq_len(ncol(a))) NULL),
                      k = passes)
        expr <- if (transposed) quote(a[i, j] <- a[i, j] + x[k, i] * y[k, j]) else
            quote(a[i, j] <- a[i, j] + x[i, k] * y[k, j])
        for (axis in rev(strsplit(order, "")[[1L]])) {
            loops[[axis]][[4L]] <- expr
            expr <- loops[[axis]]
        }
        f <- function(a, x, y) NULL
        body(f) <- substitute({ loop; list(a, i, j, k) }, list(loop = expr))
        g <- accelerate(f)
        for (n in c(33L, 1L, 2L, 3L, 5L, 15L, 16L, 127:129)) {
            a <- values(n, 19L)
            x <- values(n, 13L)
            if (transposed) x <- t(x)
            y <- values(13L, 19L)
            before <- stats(g)
            stopifnot(same(g(a, x, y), f(a, x, y)))
            delta <- stats(g) - before
            keep <- (transposed || n < 16L) && endsWith(order, "k")
            # Without paired arithmetic the inner loops can interchange
            # i/j or tile repeated writes to one column across passes.
            tiled <- ((order %in% c("kij", "ikj") || (!transposed && endsWith(order, "k"))) &&
                       n >= 16L) ||
                      (order == "jki" && transposed && n >= 2L * blocks$transpose)
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      (delta["update_panels"] > 0) == (if (paired) !keep else tiled))
        }
    }

    if (paired) check(function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (k in seq_len(nrow(x)))
                for (j in seq_len(ncol(a)))
                    a[i, j] <- a[i, j] - x[k, i] * y[j, k]
        list(a, i, j, k)
    })(4, values(129L, 5L), values(11L, 129L), values(5L, 11L))

    # Repeated broadcasts share the panel even without a row input.
    broadcast <- check(function(a, y, z) {
        for (i in seq_len(nrow(a)))
            for (k in seq_len(nrow(y)))
                for (j in seq_len(ncol(a)))
                    a[i, j] <- a[i, j] + y[k, j] * z[k]
        list(a, i, j, k)
    })
    for (n in c(1L, 2L, 33L, 513L)) {
        panels <- if (n <= 2L) 5 else 2 * ceiling(n / blocks$panel)
        if (!paired) panels <- if (n < 16L) 0 else 3 * ceiling(n / blocks$panel)
        broadcast(panels, values(n, 5L), values(3L, 5L), c(1e16, -1e16, 1))
    }

    # Keep every visit to a cell in the original pass order.
    descending <- check(function(a, x, y, step) {
        for (i in seq_len(nrow(a)))
            for (k in seq.int(nrow(y), 1L, by = step))
                for (j in seq_len(ncol(a)))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    })
    for (step in c(-1L, -2L))
        descending(ceiling(9L / abs(step)), values(33L, 7L), values(33L, 9L), values(9L, 7L), step)

    check(function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a)))
                for (k in ncol(x):1L)
                    a[i, j] <- a[i, j] + x[i, k] * y[j, k]
        list(a, i, j, k)
    })(9, values(33L, 7L), values(33L, 9L), values(7L, 9L))

    # Moving k outside j would expose a partially updated predecessor
    # or change the pass order for a column visited more than once.
    check(function(a, x) {
        for (i in seq_len(nrow(a)))
            for (j in 2L:ncol(a))
                for (k in seq_len(ncol(x)))
                    a[i, j] <- a[i, j] + a[i, j - 1L] * x[i, k]
        list(a, i, j, k)
    })(0, matrix(1, 16L, 4L), matrix(1, 16L, 2L))
    check(function(a, x, cols) {
        for (i in seq_len(nrow(a)))
            for (j in cols)
                for (k in ncol(x):1L) a[i, j] <- a[i, j] * 2 + x[i, k]
        list(a, i, j, k)
    })(0, values(33L, 4L), values(33L, 3L), c(1L, 2L, 1L, 3L))

    # Numeric and counted rows reuse one strip per pass and preserve
    # the original storage type and the final counted exit.
    for (f in list(
        function(a, x, y) {
            for (i in seq(1, nrow(a), by = 1))
                for (k in seq_len(ncol(x)))
                    for (j in seq_len(ncol(a)))
                        a[i, j] <- a[i, j] + x[i, k] * y[k, j]
            list(a, i, j, k)
        },
        function(a, x, y) {
            i <- 1L
            while (i <= nrow(a)) {
                for (k in seq_len(ncol(x)))
                    for (j in seq_len(ncol(a)))
                        a[i, j] <- a[i, j] + x[i, k] * y[k, j]
                i <- i + 1L
            }
            list(a, i, j, k)
        },
        function(a, x, y) {
            i <- 1
            repeat {
                for (j in seq_len(ncol(a)))
                    for (k in seq_len(ncol(x)))
                        a[i, j] <- a[i, j] + x[i, k] * y[k, j]
                i <- i + 1
                if (i > nrow(a)) break
            }
            list(a, i, j, k)
        }
    )) check(f)(9 * ceiling(513 / blocks$panel), values(513L, 7L), values(513L, 9L), values(9L, 7L))

    # A row-first rectangle of seeded dot products can use the same
    # tiles as a column-first rectangle, including both leftover edges.
    dots <- check(function(a, x, y) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) {
                s <- 0
                for (k in seq_len(nrow(x))) s <- s + x[k, i] * y[k, j]
                a[i, j] <- s
            }
        list(a, i, j, k, s)
    })
    for (n in c(3L, 4L, 5L, 9L)) {
        s <- dots(0, values(n, n), values(17L, n), values(17L, n))
        stopifnot(s["reduction_tiles"] == (if (paired) (n %/% 4L)^2 else 0))
    }

    # Unit ranges select the same panels as one-based counts.
    if (paired) check(function(a, x, y) {
        for (i in 1L:nrow(a))
            for (j in seq.int(1L, ncol(a), by = 1L))
                for (k in seq(1L, ncol(x), by = 1L))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    })(2, values(61L, 5L), values(61L, 9L), values(9L, 5L))

    # A matrix stored in a flat vector needs a fresh pitch check on
    # every call. Overlapping intervals stay in source order.
    flat <- check(function(a, x, pitch) {
        for (i in seq_along(x))
            for (j in 1L:7L)
                a[(j - 1L) * pitch + i] <- a[(j - 1L) * pitch + i] * 0.5 + x[i]
        a
    })
    for (pitch in c(64L, 63L, 65L))
        flat(as.integer(pitch >= 64L), numeric(455L), seq_len(64L) / 7, pitch)

    # Grouped rows share one column-local maths call.
    s <- check(function(a, x) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + exp(x[j])
        list(a, i, j)
    })(0, values(65L, 8L), seq_len(8L) / 7)
    stopifnot(sum(s[c("jammed_by_2", "jammed_by_4")]) > 0)

    check(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[1L, i]
        a
    })(0, values(65L, 8L), values(4L, 65L))

    # Existing register sums avoid loading and storing a vector every pass.
    check(function(a, x) {
        for (i in seq_along(a))
            for (j in seq_along(x)) a[i] <- a[i] + x[j]
        list(a, i, j)
    })(0, numeric(16L), seq_len(257L) / 7)

    # A second sweep can revisit full tiles after an ordered dot product.
    project <- check(function(a, x) {
        for (j in seq_len(ncol(a))) {
            s <- 0
            for (t in seq_along(x)) s <- s + x[t] * a[t, j]
            for (i in seq_along(x)) a[i, j] <- a[i, j] - x[i] * s
        }
        list(a, i, j, t, s)
    })
    revisit <- Sys.info()[["sysname"]] == "Darwin" && R.version$arch %in% c("aarch64", "arm64")
    for (n in c(8191L, 8192L, 8193L, 24578L, 24579L)) {
        s <- project(if (revisit) ceiling((n - n %% 2L) / blocks$revisit) else 0,
                     values(n, 2L), seq_len(n) / n)
        if (paired) stopifnot(s["simd_elements"] == 4 * (n - n %% 2L))
    }

    # A late invalid result rolls back earlier tiles and keeps the cached kernel.
    f <- function(a) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] / 2
        a
    }
    g <- accelerate(f)
    a <- values(32769L, 2L)
    original <- a
    stopifnot(same(g(a), f(a)))
    before <- stats(g)
    a[32769L, 2L] <- NA_real_
    stopifnot(same(g(a), f(a)), same(a[1L, 1L], original[1L, 1L]),
              stats(g)["retries"] == 1, stats(g)["update_panels"] == before["update_panels"],
              same(g(original), f(original)), stats(g)["kernels"] == 1)

    probe <- function() NULL
    for (n in c(33L, 4096L, 4097L)) {
        a <- values(n, 2L)
        expected <- a + 1
        body(probe) <- accelerate:::prepare_loop(quote(for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] + 1), NULL, environment())
        eval(body(probe), envir = environment())
        stopifnot(same(a, expected), i == n, j == 2L, stats(probe)["runs"] == 1,
                  stats(probe)["update_panels"] == as.integer(n > 4096L))
    }
})

options(old_mode)
