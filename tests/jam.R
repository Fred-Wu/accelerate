library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    groups <- function(s) unname(s["jammed_by_2"] + s["jammed_by_4"] + s["jammed_by_8"])
    exact <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    check <- function(f, ..., grouped = TRUE) {
        args <- list(...)
        g <- accelerate(f)
        stopifnot(exact(do.call(g, args), do.call(f, args)))
        s <- stats(g)
        stopifnot(s["runs"] == 1, s["retries"] == 0, (groups(s) > 0) == grouped)
        s
    }
    a <- matrix(seq_len(99L) / 7, 11L)
    x <- seq_len(nrow(a)) / 11
    paired <- R.version$arch %in% c("x86_64", "aarch64", "arm64")

    # All outer remainders, paired and odd rows, including no full group.
    sweep <- function(a, x, n, p) {
        for (j in p:1L)
            for (i in n:1L) a[i, j] <- a[i, j] + x[i] * 0.5
        list(a, i, j)
    }
    g <- accelerate(sweep)
    for (p in 1:9) for (n in c(1L, 2L, 11L)) {
        before <- stats(g)
        stopifnot(exact(g(a, x, n, p), sweep(a, x, n, p)))
        delta <- stats(g) - before
        stopifnot(delta["jammed_by_4"] == p %/% 4L, delta["jammed_by_2"] == 0,
                  delta["simd_elements"] == if (paired) p * (n - n %% 2L) else 0)
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 27)

    # Recheck the span on each invocation. On x86-64, long contiguous
    # double sweeps retain the ordinary packed loop, including its odd tail.
    x86 <- R.version$arch == "x86_64"
    for (f in list(
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in 1L:nrow(a)) a[i, j] <- a[i, j] + x[i]
            a
        },
        function(a, x) {
            p <- ncol(a)
            a <- as.numeric(a)
            for (j in seq_len(p))
                for (i in seq_along(x))
                    a[(j - 1L) * length(x) + i] <- a[(j - 1L) * length(x) + i] + x[i]
            a
        },
        function(a, x) {
            for (j in 1L:ncol(a)) {
                i <- 1L
                while (i <= nrow(a)) {
                    a[i, j] <- a[i, j] - x[i] * 0.5
                    i <- i + 1L
                }
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in ncol(a):1L) {
                i <- nrow(a)
                repeat {
                    a[i, j] <- a[i, j] * x[i]
                    i <- i - 1L
                    if (i < 1L) break
                }
            }
            list(a, i, j)
        }
    )) {
        kernel <- accelerate(f)
        for (n in c(63L, 64L, 1025L, 11L)) {
            values <- seq_len(n) / n
            m <- matrix(1, n, 8L)
            before <- stats(kernel)
            stopifnot(exact(kernel(m, values), f(m, values)))
            delta <- stats(kernel) - before
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      (groups(delta) > 0) == (!x86 || n < 64L))
            if (paired) stopifnot(delta["simd_elements"] == 8 * (n - n %% 2L))
        }
        stopifnot(stats(kernel)["kernels"] == 1)
    }

    # Sharing a numerical call pays for a second, narrower body. Vary
    # the entire sweep and the remainder on the same cached kernel.
    math_sweep <- function(a, x, p) {
        for (j in 1L:p)
            for (i in seq_along(x)) a[i, j] <- a[i, j] + exp(x[i])
        list(a, i, j)
    }
    math_kernel <- accelerate(math_sweep)
    for (p in 1:9) {
        before <- stats(math_kernel)
        stopifnot(exact(math_kernel(a, x, p), math_sweep(a, x, p)))
        delta <- stats(math_kernel) - before
        stopifnot(delta["jammed_by_4"] == p %/% 4L,
                  delta["jammed_by_2"] == (p %% 4L) %/% 2L)
    }
    stopifnot(stats(math_kernel)["kernels"] == 1, stats(math_kernel)["runs"] == 9)

    # Compose registered calls within one row, including a saved input.
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                u <- sqrt(x[i])
                a[i, j] <- a[i, j] + exp(-u) + exp(sqrt(x[i]) + 1)
            }
        list(a, i, j, u)
    }, a, x)
    # Column-dependent library calls keep their scalar schedule. The
    # recognised square still has a packed multiplication path.
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- sqrt(x[i] + a[i, j])
        a
    }, a, x, grouped = FALSE)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- exp(x[i]) + sqrt(a[i, j])
        a
    }, a, x, grouped = FALSE)
    s <- check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- x[i] + a[i, j]^2
        a
    }, a, x)
    if (paired) stopifnot(s["simd_elements"] > 0)

    # A read-only matrix can still supply different cells to each column.
    # Also reject private calls when there is a genuinely shared input.
    b <- a
    b[b < 5] <- -100
    check(function(a, b) {
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a))
                if (b[i, j] > 0) a[i, j] <- sqrt(b[i, j] + a[i, j])
        a
    }, a, b, grouped = FALSE)
    check(function(a, b) {
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a))
                if (b[i, j] > 0) a[i, j] <- b[i, j] + a[i, j]
        a
    }, a, b, grouped = FALSE)
    check(function(a, b, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x))
                if (b[i, j] < 0) a[i, j] <- x[i] else a[i, j] <- sqrt(b[i, j] + x[i])
        a
    }, a, b, x, grouped = FALSE)
    check(function(a, b, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x))
                if (b[i, j] > 0 && sqrt(b[i, j]) > 1) a[i, j] <- x[i]
        a
    }, a, b, x, grouped = FALSE)

    # Keep a common local through a guard, including the fallthrough
    # after next. A write on either arm invalidates it at the join.
    for (f in list(
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq_along(x)) {
                    u <- x[i]
                    if (u > 0) a[i, j] <- exp(u)
                }
            list(a, i, j, u)
        },
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq_along(x)) {
                    u <- x[i]
                    if (u <= 0) next
                    a[i, j] <- exp(u)
                }
            list(a, i, j, u)
        }
    )) check(f, a, x - 0.5)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                u <- x[i]
                if (u > 0) u <- a[i, j]
                a[i, j] <- exp(u)
            }
        a
    }, a, x - 0.5, grouped = FALSE)

    # The post-test guarantees a first assignment unless a transfer
    # bypasses it. The final store reads each column's own last value.
    check(function(a, x) {
        for (j in seq_len(ncol(a))) {
            i <- 1L
            repeat {
                u <- exp(x[i]) + a[i, j]
                a[i, j] <- u
                i <- i + 1L
                if (i > length(x)) break
            }
            a[1L, j] <- u
        }
        list(a, i, j, u)
    }, a, x)
    check(function(a, x) {
        u <- 0
        for (j in seq_len(ncol(a))) {
            i <- 1L
            repeat {
                if (x[i] < 0) break
                u <- exp(x[i]) + a[i, j]
                i <- i + 1L
                if (i > length(x)) break
            }
            a[1L, j] <- u
        }
        list(a, i, j, u)
    }, a, x - 0.5, grouped = FALSE)

    # Translate all blocks by the same amount, before or after adding
    # the row. Differently shifted reads and writes can cross blocks.
    for (f in list(
        function(y, x) {
            for (j in 1L:8L)
                for (i in seq_along(x)) y[(j - 1L) * length(x) + i + 1L] <- exp(x[i])
            y
        },
        function(y, x) {
            for (j in 1L:8L) {
                base <- (j - 1L) * length(x) + 1L
                for (i in seq_along(x)) y[base + i] <- exp(x[i])
            }
            y
        },
        function(y, x) {
            for (j in 1L:8L)
                for (i in seq_along(x)) y[(i - 1L) * 8L + (j + 1L)] <- exp(x[i])
            y
        }
    )) check(f, numeric(89L), x)
    check(function(y, x) {
        for (j in 1L:8L)
            for (i in seq_along(x))
                y[(j - 1L) * length(x) + i + 1L] <- y[(j - 1L) * length(x) + i] + x[i]
        y
    }, numeric(89L), x, grouped = FALSE)

    # A failed store in a later group publishes neither data nor work counts.
    bad <- a
    bad[9L, 3L] <- NA_real_
    before <- stats(g)
    stopifnot(exact(g(bad, x, 11L, 9L), sweep(bad, x, 11L, 9L)),
              stats(g)["retries"] == 1, groups(stats(g)) == groups(before),
              exact(g(a, x, 11L, 9L), sweep(a, x, 11L, 9L)),
              stats(g)["kernels"] == 1, stats(g)["runs"] == 28)

    # Two independent results keep their own accumulators. A smaller
    # register budget selects a narrower group.
    s <- check(function(a, x) {
        left <- right <- numeric(ncol(a))
        for (j in seq_len(ncol(a))) {
            s <- 0
            t <- 0
            for (i in seq_along(x)) {
                s <- s + a[i, j] * x[i]
                t <- t + a[i, j] * (x[i] * x[i])
            }
            left[j] <- s
            right[j] <- t
        }
        list(left, right, i, j, s, t)
    }, a, x)
    arm <- R.version$arch %in% c("aarch64", "arm64")
    stopifnot(s["jammed_by_4"] == if (arm) 2 else 0, s["jammed_by_2"] == if (arm) 0 else 4)

    # Per-column setup, ordered recurrence, finalisation and another traversal.
    x[1:4] <- c(1e16, 1, -1e16, -0)
    check(function(a, x, k) {
        out <- numeric(ncol(a))
        for (j in k:ncol(a)) {
            dot <- 0
            for (t in k:nrow(a)) dot <- dot + x[t] * a[t, j]
            scale <- dot / 2
            out[j] <- dot
            for (r in k:nrow(a)) a[r, j] <- a[r, j] - scale * x[r]
        }
        list(a, out, j, t, r, dot, scale)
    }, a, x, 1L)
    check(function(a, x) {
        for (i in seq.int(1L, nrow(a), by = 2L))
            for (j in seq.int(ncol(a), 1L, by = -2L))
                a[i, j] <- a[i, j] + x[j]
        list(a, i, j)
    }, matrix(1L, 11L, 9L), 1:9)
    check(function(a, x) {
        for (j in seq.int(1, 9, by = 2))
            for (i in seq_along(x)) a[i, j] <- is.na(x[i]) | x[i] > 0
        list(a, i, j)
    }, matrix(FALSE, 11L, 9L), 1:11)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a)) a[i, j] <- sqrt(x[i]) + a[i, j]
        list(a, i, j)
    }, a, abs(x))

    # A shared row can seed a deeper traversal in either direction.
    for (f in list(
        function(a, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    k <- i
                    while (k <= nrow(a)) {
                        a[k, j] <- a[k, j] + exp(x[k])
                        k <- k + 1L
                    }
                }
            list(a, i, j, k)
        },
        function(a, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) {
                    k <- i
                    repeat {
                        a[k, j] <- a[k, j] + exp(x[k])
                        k <- k - 1L
                        if (k <= 0L) break
                    }
                }
            list(a, i, j, k)
        }
    )) check(f, a, seq_along(x) / 11)

    # Direct iteration can repeat a column. Stop grouping before the
    # conflicting group and resume the original native loop at that position.
    direct <- function(a, cols, values) {
        for (j in cols) {
            s <- 0
            for (v in values) s <- s + v * v
            a[1L, j] <- a[1L, j] + s
        }
        list(a, s, j, v)
    }
    g <- accelerate(direct)
    for (cols in list(1:8, c(1:4, 6L, 6L, 8L, 9L), rep(2L, 8L)))
        stopifnot(exact(g(a, cols, x), direct(a, cols, x)))
    stopifnot(stats(g)["runs"] == 3, 2 * stats(g)["jammed_by_4"] + stats(g)["jammed_by_2"] == 6, stats(g)["kernels"] == 1)

    # Counted loops have distinct final counter rules. Exercise both test
    # positions and a leading step, with integer and double counters.
    check(function(a, x) {
        j <- 0
        while (j < ncol(a)) {
            j <- j + 1
            i <- 1L
            repeat {
                a[i, j] <- x[i] + j
                i <- i + 1L
                if (i > nrow(a)) break
            }
        }
        list(a, i, j)
    }, a, x)
    check(function(a, x) {
        j <- ncol(a)
        repeat {
            if (j < 1L) break
            i <- 1L
            while (i <= nrow(a)) {
                a[i, j] <- a[i, j] - x[i]
                i <- i + 2L
            }
            j <- j - 1L
        }
        list(a, i, j)
    }, a, x)
    check(function(a, x) {
        for (j in ncol(a):1L) {
            s <- 0
            for (i in seq_len(j)) s <- s + x[i] * a[i, j]
            a[1L, j] <- s
        }
        list(a, i, j, s)
    }, a, x)

    # An initial -0 has a visible sign before a trailing step. A positive
    # zero can still use the combined schedule in the same cached kernel.
    nonzero <- seq_along(x)
    for (f in list(
        function(a, x, j) {
            while (j < ncol(a)) {
                for (i in seq_along(x)) a[i, j + 1] <- x[i] / j
                j <- j + 1
            }
            list(a, i, j)
        },
        function(a, x, j) {
            repeat {
                for (i in seq_along(x)) a[i, j + 1] <- x[i] / j
                j <- j + 1
                if (j >= ncol(a)) break
            }
            list(a, i, j)
        }
    )) {
        g <- accelerate(f)
        for (start in c(1, -1, 1) * 0) {
            before <- stats(g)
            stopifnot(exact(g(a, nonzero, start), f(a, nonzero, start)),
                      (groups(stats(g) - before) > 0) == (1 / start > 0))
        }
        stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)
    }

    # Cross-column input, loop-carried local and a divergent exit need the
    # original schedule. Independent work with no reuse keeps its SIMD loop.
    check(function(a, x) {
        for (j in 2L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- a[i, j - 1L] + x[i]
        a
    }, a, x, grouped = FALSE)
    check(function(a, x) {
        s <- 0
        for (j in seq_len(ncol(a))) {
            for (i in seq_along(x)) s <- s + a[i, j] * x[i]
            a[1L, j] <- s
        }
        list(a, s)
    }, a, x, grouped = FALSE)
    check(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                if (i == j) break
                a[i, j] <- x[i]
            }
        list(a, i, j)
    }, a, x, grouped = FALSE)
    check(function(a) {
        for (j in 1L:ncol(a))
            for (i in 1L:nrow(a)) a[i, j] <- a[i, j] * 2
        a
    }, a, grouped = FALSE)

    # A shared exit or skip must happen at exactly the same row in each copy.
    check(function(a, x, ok) {
        for (j in seq_len(ncol(a)))
            if (ok)
                for (i in seq_along(x)) {
                    if (x[i] < 0) next
                    if (x[i] == 0) break
                    a[i, j] <- sqrt(x[i])
                }
        list(a, i, j)
    }, a, x, TRUE)
    check(function(a, x, ok) {
        for (j in 1L:ncol(a)) if (ok) {
            i <- 0L
            repeat {
                i <- i + 1L
                if (x[i] < 0) break
                a[i, j] <- x[i]
                if (i == length(x)) break
            }
        }
        list(a, i, j)
    }, a, x, TRUE)
    # A transfer owned by the outer loop still applies to individual columns.
    # Breaking before the step or post-test leaves its promise unforced.
    for (f in list(
        function(a, x, ok, value) {
            j <- 1L
            while (j <= ncol(a)) {
                if (ok) for (i in seq_along(x)) a[i, j] <- x[i] else break
                j <- j + value
            }
            list(a, j, function() value)
        },
        function(a, x, ok, value) {
            j <- 1L
            repeat {
                if (ok) for (i in seq_along(x)) a[i, j] <- x[i] else break
                j <- j + 1L
                if (j > value) break
            }
            list(a, j, function() value)
        }
    )) {
        kernel <- accelerate(f)
        for (ok in c(FALSE, TRUE, FALSE)) {
            value <- 2L
            expected <- f(a, x, ok, value)
            actual <- kernel(a, x, ok, value)
            value <- 3L
            stopifnot(exact(actual[1:2], expected[1:2]), identical(actual[[3L]](), expected[[3L]]()))
        }
        stopifnot(stats(kernel)["runs"] == 3, stats(kernel)["kernels"] == 1,
                  stats(kernel)["retries"] == 0, groups(stats(kernel)) == 0)
    }

    check(function(a, x, stop) {
        for (j in 1L:ncol(a)) {
            if (j == stop) break
            for (i in seq_along(x)) a[i, j] <- x[i]
        }
        list(a, i, j)
    }, a, x, 3L, grouped = FALSE)
    check(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                if (a[i, j] > 5) u <- a[i, j] * 2 else u <- 0
                a[i, j] <- x[i] + u
            }
        list(a, i, j, u)
    }, a, x)
    check(function(a, x) {
        u <- 1
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                if (a[i, j] > 5) u <- a[i, j]
                a[i, j] <- x[i] + u
            }
        list(a, i, j, u)
    }, a, x, grouped = FALSE)

    # A skipped reset leaves the per-column start in force. An inner
    # transfer may bypass the reset in every iteration of the nested loop.
    for (f in list(
        function(a, x) {
            for (j in 1L:ncol(a)) {
                i <- j
                for (k in 1L:2L) {
                    if (x[k] > 0) break
                    i <- 1L
                }
                while (i <= nrow(a)) {
                    a[i, j] <- x[i]
                    i <- i + 1L
                }
            }
            list(a, i, j, k)
        },
        function(a, x) {
            for (j in 1L:ncol(a)) {
                i <- j
                for (k in 1L:2L)
                    for (r in 1L:2L) {
                        if (x[r] > 0) next
                        i <- 1L
                    }
                while (i <= nrow(a)) {
                    a[i, j] <- x[i]
                    i <- i + 1L
                }
            }
            list(a, i, j, k, r)
        }
    )) check(f, a, as.double(seq_along(x)), grouped = FALSE)
    # After a shared loop, a conditional overwrite in one group must
    # leave the other counters at this group's actual exit value.
    exit_value <- function(a, x, n) {
        for (j in 1L:ncol(a)) {
            i <- 1L
            while (i <= n) {
                a[i, j] <- x[i]
                i <- i + 1L
            }
            if (j <= 4L) i <- 2L
            a[1L, j] <- i
        }
        list(a, i, j)
    }
    g <- accelerate(exit_value)
    for (n in c(4L, 0L, 5L)) {
        before <- stats(g)
        stopifnot(exact(g(a, x, n), exit_value(a, x, n)), groups(stats(g) - before) > 0)
    }
    stopifnot(stats(g)["runs"] == 3, stats(g)["retries"] == 0, stats(g)["kernels"] == 1)

    # A skipped second traversal leaves each column's own counter intact.
    for (f in list(
        function(a, x, n) {
            for (j in seq_len(ncol(a))) {
                for (i in seq_len(j)) a[i, j] <- a[i, j] + x[i]
                if (n > 0L)
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[i]
                a[1L, j] <- i
            }
            list(a, i, j)
        },
        function(a, x, n) {
            for (j in seq_len(ncol(a))) {
                for (i in seq_len(j)) a[i, j] <- a[i, j] + x[i]
                for (h in seq_len(n))
                    for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - x[i]
                a[1L, j] <- i
            }
            list(a, i, j, h)
        }
    )) {
        g <- accelerate(f)
        for (n in c(1L, 0L, 1L))
            stopifnot(exact(g(a, x, n), f(a, x, n)))
        stopifnot(stats(g)["runs"] == 3, stats(g)["retries"] == 0, stats(g)["kernels"] == 1)
    }

    # Before processing private rows, verify entry and step alignment.
    start_at <- function(a, x, starts, by) {
        for (j in seq_len(ncol(a))) {
            i <- starts[j]
            while (i <= nrow(a)) {
                a[i, j] <- x[i] + a[i, j]
                i <- i + by
            }
        }
        list(a, i, j)
    }
    g <- accelerate(start_at)
    for (starts in list(1:9, rep(12L, 9L), rep(c(1L, 3L), length.out = 9L))) {
        for (by in 1:2) {
            before <- stats(g)
            eligible <- all(starts <= nrow(a)) && (by == 1L || all(starts %% 2L == 1L))
            stopifnot(exact(g(a, x, starts, by), start_at(a, x, starts, by)),
                      (groups(stats(g) - before) > 0) == eligible)
        }
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 6, stats(g)["retries"] == 0)
    # A common equality exit requires every start to reach it exactly.
    until <- function(a, x, starts, end, by) {
        for (j in seq_len(ncol(a))) {
            i <- starts[j]
            while (i != end) {
                a[i, j] <- a[i, j] + exp(x[i])
                i <- i + by
            }
        }
        list(a, i, j)
    }
    kernel <- accelerate(until)
    v <- seq_len(nrow(a)) / nrow(a)
    for (by in c(1L, -1L, 2L, -2L)) {
        end <- if (by > 0L) 12L else 0L
        for (starts in list(rep(end, 9L), end - by * rep(1:3, 3L))) {
            before <- stats(kernel)
            stopifnot(exact(kernel(a, v, starts, end, by), until(a, v, starts, end, by)),
                      (groups(stats(kernel) - before) > 0) == all(starts != end))
        }
    }
    stopifnot(stats(kernel)["kernels"] == 1, stats(kernel)["retries"] == 0)
    check(function(a, x) {
        for (j in seq_len(ncol(a))) {
            i <- j
            repeat {
                a[i, j] <- a[i, j] + exp(x[i])
                i <- i + 1L
                if (i == length(x) + 1L) break
            }
        }
        list(a, i, j)
    }, a, v)
    # Both endpoints move. A common window requires at least one
    # reachable shared row before any private prefix executes.
    for (f in list(
        function(a, x, width) {
            for (j in 1L:8L) {
                i <- j
                while (i <= j + width) {
                    a[i, j] <- a[i, j] + exp(x[i])
                    i <- i + 1L
                }
            }
            list(a, i, j)
        },
        function(a, x, width) {
            for (j in 1L:8L) {
                i <- j + width
                repeat {
                    a[i, j] <- a[i, j] + exp(x[i])
                    i <- i - 1L
                    if (i < j) break
                }
            }
            list(a, i, j)
        }
    )) {
        kernel <- accelerate(f)
        m <- matrix(0, 16L, 8L)
        values <- seq_len(16L) / 16
        for (w in c(8L, 0L, 4L)) {
            before <- stats(kernel)
            stopifnot(exact(kernel(m, values, w), f(m, values, w)),
                      (groups(stats(kernel) - before) > 0) == (w > 0L))
        }
        stopifnot(stats(kernel)["kernels"] == 1, stats(kernel)["retries"] == 0)
    }

    # The entire union of row ranges must fit between flat blocks,
    # including the private rows on either side of the shared interval.
    for (f in list(
        function(y, x, pitch) {
            for (j in 1L:8L)
                for (i in j:length(x))
                    y[(j - 1L) * pitch + i] <- y[(j - 1L) * pitch + i] + exp(x[i])
            list(y, i, j)
        },
        function(y, x, pitch) {
            for (j in 1L:8L) {
                i <- j
                while (i <= length(x)) {
                    y[(j - 1L) * pitch + i] <- y[(j - 1L) * pitch + i] + exp(x[i])
                    i <- i + 1L
                }
            }
            list(y, i, j)
        },
        function(y, x, pitch) {
            for (j in 1L:8L) {
                i <- j - 1L
                while (i < length(x)) {
                    i <- i + 1L
                    y[(j - 1L) * pitch + i] <- exp(x[i])
                }
            }
            list(y, i, j)
        },
        function(y, x, pitch) {
            for (j in 1L:8L) {
                i <- 0L
                repeat {
                    i <- i + 1L
                    y[(j - 1L) * pitch + i] <- exp(x[i])
                    if (i >= j) break
                }
            }
            list(y, i, j)
        },
        function(y, x, pitch) {
            for (j in 1L:8L) {
                i <- 1L
                repeat {
                    y[(j - 1L) * pitch + i] <- y[(j - 1L) * pitch + i] + exp(x[i])
                    i <- i + 1L
                    if (i > j) break
                }
            }
            list(y, i, j)
        }
    )) {
        kernel <- accelerate(f)
        y <- numeric(128L)
        for (pitch in c(16L, 1L, 16L)) {
            before <- stats(kernel)
            stopifnot(exact(kernel(y, values, pitch), f(y, values, pitch)),
                      (groups(stats(kernel) - before) > 0) == (pitch == 16L))
        }
        stopifnot(stats(kernel)["kernels"] == 1, stats(kernel)["retries"] == 0)
    }
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            i <- j
            repeat {
                a[i, j] <- x[i] + a[i, j]
                i <- i - 1L
                if (i <= 0L) break
            }
        }
        list(a, i, j)
    }, a, x)

    # A column offset can feed a saved row index only while unchanged.
    check(function(y, x, n) {
        for (j in 1L:8L) {
            start <- (j - 1L) * n
            for (i in seq_along(x)) {
                idx <- start + i
                y[idx] <- exp(x[i])
            }
        }
        list(y, i, j, start, idx)
    }, y, values, 16L)
    check(function(y, x, n) {
        for (j in 1L:8L) {
            start <- (j - 1L) * n
            for (i in seq_along(x)) {
                idx <- start + i
                y[idx] <- y[idx] + exp(x[i])
                start <- 0L
            }
        }
        list(y, i, j, start, idx)
    }, y, values, 16L, grouped = FALSE)

    # Interleaved vector blocks require distinct residues within the group.
    check(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                idx <- (j - 1L) * length(x) + i
                a[idx] <- a[idx] + x[i]
            }
        list(a, i, j, idx)
    }, a, x)
    check(function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_along(x)) {
                idx <- (i - 1L) * ncol(a) + j
                a[idx] <- a[idx] + x[i]
                idx <- i
                a[idx] <- x[i]
            }
        list(a, i, j, idx)
    }, a, x, grouped = FALSE)
    interleaved <- function(y, x, pitch) {
        for (j in 1L:8L)
            for (i in seq_along(x))
                y[(i - 1L) * pitch + j] <- x[i] + y[(i - 1L) * pitch + j]
        list(y, i, j)
    }
    g <- accelerate(interleaved)
    for (p in c(8L, 1L, 8L)) {
        before <- stats(g)
        y <- as.numeric(a)
        stopifnot(exact(g(y, x, p), interleaved(y, x, p)),
                  (groups(stats(g) - before) > 0) == (p == 8L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)

    # Different directions can meet at just the common endpoint. Preserve
    # each private final index for use by the finalisation statement.
    for (f in list(
        function(a, x) {
            for (j in 1L:ncol(a)) {
                for (i in j:4L) a[i, j] <- a[i, j] + x[i]
                a[10L, j] <- i
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:ncol(a)) {
                for (i in 4L:j) a[i, j] <- a[i, j] + x[i]
                a[10L, j] <- i
            }
            list(a, i, j)
        }
    )) check(f, a, x)

    # Moving windows have two private edges and an ordered intersection.
    # On a cache hit the windows can be disjoint or reverse direction.
    windows <- function(a, x, shift) {
        for (j in seq_len(ncol(a)))
            for (i in (j + 4L):(j + shift)) a[i, j] <- x[i] + a[i, j]
        list(a, i, j)
    }
    g <- accelerate(windows)
    wide <- matrix(0, 18L, 8L)
    rows <- as.double(1:18)
    for (shift in c(8L, 4L, 0L, 9L)) {
        before <- stats(g)
        stopifnot(exact(g(wide, rows, shift), windows(wide, rows, shift)),
                  (groups(stats(g) - before) > 0) == (shift != 4L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 4, stats(g)["retries"] == 0)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq.int(j + 8L, j, by = -1L)) a[i, j] <- x[i] - a[i, j]
        list(a, i, j)
    }, wide, rows)

    # A skipped branch must leave the argument promise untouched.
    guarded <- function(a, x, flag) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x))
                if (x[i] < 0 && flag) a[i, j] <- x[i] + 1
        function() flag
    }
    g <- accelerate(guarded)
    positive <- abs(x)
    value <- TRUE
    observed <- g(a, positive, value)
    value <- FALSE
    stopifnot(!observed(), groups(stats(g)) > 0, stats(g)["runs"] == 1)
    enclosing <- function(a, x, ok, scale) {
        for (j in seq_len(ncol(a)))
            if (ok)
                for (i in seq_along(x))
                    a[i, j] <- a[i, j] + scale * exp(x[i])
        list(a, j, function() scale)
    }
    g <- accelerate(enclosing)
    values <- seq_along(x) / 11
    for (ok in c(TRUE, FALSE, TRUE)) {
        scale <- 1
        before <- stats(g)
        expected <- enclosing(a, values, ok, scale)
        actual <- g(a, values, ok, scale)
        scale <- 2
        stopifnot(exact(actual[1:2], expected[1:2]), identical(actual[[3L]](), expected[[3L]]()),
                  (groups(stats(g) - before) > 0) == ok)
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)

    # Extra braces and a stable enclosing test retain the same traversal
    # analysis. A skipped arm must leave its sequence argument unforced.
    for (f in list(
        function(a, x, ok, n) {
            for (j in 1L:8L) {
                if (ok) {
                    for (i in seq_len(n)) a[(j - 1L) * n + i] <- exp(x[i])
                }
            }
            list(a, j, function() n)
        },
        function(a, x, ok, n) {
            for (j in 1L:8L)
                if (!ok) a[1L, j] <- -1 else
                    for (i in j:n) a[i, j] <- exp(x[i])
            list(a, j, function() n)
        },
        function(a, x, ok, n) {
            for (j in 1L:8L) {
                i <- 1L
                if (ok) while (i <= n) {
                    a[i, j] <- exp(x[i])
                    i <- i + 1L
                }
            }
            list(a, c(i, j), function() n)
        }
    )) {
        kernel <- accelerate(f)
        for (ok in c(FALSE, TRUE, FALSE)) {
            n <- length(values)
            before <- stats(kernel)
            expected <- f(a, values, ok, n)
            actual <- kernel(a, values, ok, n)
            n <- 0L
            stopifnot(exact(actual[1:2], expected[1:2]), identical(actual[[3L]](), expected[[3L]]()),
                      (groups(stats(kernel) - before) > 0) == ok)
        }
        stopifnot(stats(kernel)["kernels"] == 1, stats(kernel)["runs"] == 3, stats(kernel)["retries"] == 0)
    }
    check(function(y, x) {
        for (j in 1L:8L) {
            {
                for (i in seq_along(x)) y[(j - 1L) * length(x) + i] <- exp(x[i])
            }
        }
        list(y, i, j)
    }, as.numeric(a), values)

    # Integer overflow in a private temporary must warn once in R.
    overflow <- function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- x[i] + j
        a
    }
    g <- accelerate(overflow)
    integers <- matrix(0L, 3L, 8L)
    small <- 1:3
    stopifnot(identical(g(integers, small), overflow(integers, small)), groups(stats(g)) > 0)
    warnings <- function(expr) {
        messages <- character()
        result <- withCallingHandlers(expr, warning = function(w) {
            messages <<- c(messages, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(result, messages)
    }
    big <- c(1L, .Machine$integer.max - 7L, 2L)
    expected <- warnings(overflow(integers, big))
    stopifnot(length(expected[[2L]]) == 1L, identical(warnings(g(integers, big)), expected),
              stats(g)["retries"] == 1, all(integers == 0L))

    # Random draws retain their original order across columns.
    draws <- function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) a[i, j] <- x[i] + runif(1L)
        a
    }
    set.seed(45)
    expected <- draws(a, x)
    seed <- .Random.seed
    set.seed(45)
    g <- accelerate(draws)
    stopifnot(identical(g(a, x), expected), identical(seed, .Random.seed),
              groups(stats(g)) == 0, stats(g)["runs"] == 1)

    # Match a varying sequence at its first visit. A clipped double endpoint
    # and the final counter still belong to their own column.
    for (f in list(
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq.int(1L, j, by = 2L)) a[i, j] <- x[i] + a[i, j]
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq(1, j + 0, by = 2)) a[i, j] <- x[i] + a[i, j]
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:ncol(a)) {
                i <- 1L
                while (i <= j) {
                    a[i, j] <- sqrt(abs(x[i])) + a[i, j]
                    i <- i + 1L
                }
                a[11L, j] <- i
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in ncol(a):1L) {
                i <- 0L
                repeat {
                    i <- i + 1L
                    a[i, j] <- sqrt(abs(x[i])) + a[i, j]
                    if (i >= j) break
                }
                a[11L, j] <- i
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:5L)
                for (i in seq_along(x))
                    a[i, 2L * j - 1L] <- x[i] + a[i, 2L * j - 1L]
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq_along(x))
                    if (a[i, j] > 5) a[i, j] <- x[i] - a[i, j] else a[i, j] <- x[i] + a[i, j]
            list(a, i, j)
        },
        function(a, x) {
            for (j in 1L:ncol(a))
                for (i in seq_along(x))
                    for (k in 1L:3L) a[i, j] <- a[i, j] + x[i] * k
            list(a, i, j, k)
        }
    )) check(f, a, x)
    check(function(a, rows) {
        for (j in 1L:ncol(a))
            for (i in seq_along(rows)) a[rows[i], j] <- a[rows[i], j] + 1
        list(a, i, j)
    }, a, c(4L, 7L, 7L, 3L))
    check(function(a, x) {
        for (j in 1L:9L)
            for (i in seq_along(x))
                a[(j - 1L) * length(x) + i] <- x[i] + a[(j - 1L) * length(x) + i]
        list(a, i, j)
    }, as.numeric(a), x)
    # Overlapping blocks cannot use the disjoint column proof.
    check(function(a, x) {
        for (j in 1L:9L)
            for (i in seq_along(x))
                a[(j - 1L) * 10L + i] <- x[i] + a[(j - 1L) * 10L + i]
        list(a, i, j)
    }, as.numeric(a), x, grouped = FALSE)
    # Multiple simultaneous read-modify-write streams keep their packed path.
    check(function(a, b, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                a[i, j] <- a[i, j] - x[i]
                b[i, j] <- b[i, j] + x[i]
            }
        list(a, b)
    }, a, a, x, grouped = FALSE)

    check(function(a, b, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                a[i, j] <- sqrt(x[i]) + a[i, j]
                b[i, j] <- sqrt(x[i]) - b[i, j]
            }
        list(a, b)
    }, a, a, abs(x))

    # Different exit tests and floating steps would make the combined
    # traversal scalar. Retain all the pairs in each original column.
    values <- seq_len(256L) / 256
    m <- matrix(0, 256L, 8L)
    for (f in list(
        function(a, x) {
            for (j in seq_len(ncol(a))) {
                i <- 1L
                while (i <= length(x) - j) {
                    a[i, j] <- x[i] + a[i, j]
                    i <- i + 1L
                }
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in seq_len(ncol(a))) {
                i <- length(x)
                repeat {
                    a[i, j] <- x[i] + a[i, j]
                    i <- i - 1L
                    if (i <= j) break
                }
            }
            list(a, i, j)
        },
        function(a, x) {
            for (j in seq_len(ncol(a)))
                for (i in seq(1, length(x) - j, by = 1)) a[i, j] <- x[i] + a[i, j]
            list(a, i, j)
        }
    )) {
        s <- check(f, m, values, grouped = !paired)
        if (paired) stopifnot(s["simd_elements"] == sum(2L * ((256L - 1:8) %/% 2L)))
    }

    # Recheck overlap on the same kernel, including a late rejected group.
    varying <- function(a, x, starts) {
        for (j in seq_len(ncol(a)))
            for (i in starts[j]:length(x)) a[i, j] <- x[i] + a[i, j]
        list(a, i, j)
    }
    kernel <- accelerate(varying)
    for (starts in list(1:8, rep(c(256L, 1L, 1L, 1L), 2L), c(1:4, 256L, 1:3), 1:8)) {
        before <- stats(kernel)
        stopifnot(exact(kernel(m, values, starts), varying(m, values, starts)))
        delta <- stats(kernel) - before
        stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                  (groups(delta) > 0) == (!paired || starts[1L] == 1L))
        if (paired && starts[1L] == 256L) stopifnot(delta["simd_elements"] == 6 * 256)
    }
    stopifnot(stats(kernel)["kernels"] == 1)

    # A setup copy and literal reversal select distinct columns. Reads
    # from a common condition or element sequence also justify sharing.
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            k <- j
            for (i in seq_along(x)) a[i, k] <- sqrt(x[i]) + a[i, k]
        }
        list(a, j, k, i)
    }, a, abs(x))
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            k <- 10L - j
            for (i in seq_along(x)) a[i, k] <- x[i] + a[i, k]
        }
        list(a, j, k, i)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x)) {
                row <- i
                a[row, j] <- x[row] + a[row, j]
                row <- j
                a[i, j] <- a[i, j] - x[row]
            }
        list(a, j, i, row)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:9L) {
            start <- (j - 1L) * length(x)
            for (i in seq_along(x)) a[start + i] <- x[i] + a[start + i]
        }
        list(a, j, start, i)
    }, as.numeric(a), x)
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in seq_along(x))
                if (x[i] > 0) a[i, 10L - j] <- a[i, 10L - j] + 1
        list(a, j, i)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            s <- 0
            for (v in x) s <- s + v
            a[1L, j] <- s
        }
        list(a, j, s, v)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:9L)
            for (i in 1L:length(x))
                a[(j - 1L) * length(x) + i] <- x[i] + a[(j - 1L) * length(x) + i]
        list(a, i, j)
    }, as.numeric(a), x)
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            k <- j
            for (i in seq_along(x)) {
                a[i, k] <- x[i] + a[i, k]
                k <- 1L
            }
        }
        list(a, k, i, j)
    }, a, x, grouped = FALSE)

    # A stepped range can stop short of its specified endpoint. Only
    # columns with the same last visited row have an aligned suffix.
    shifted <- function(a, x, step) {
        for (j in 1L:ncol(a))
            for (i in seq.int(j, nrow(a), by = step)) a[i, j] <- x[i] + a[i, j]
        list(a, i, j)
    }
    g <- accelerate(shifted)
    for (step in c(1L, 2L, 1L)) {
        before <- stats(g)
        stopifnot(exact(g(a, x, step), shifted(a, x, step)),
                  (groups(stats(g) - before) > 0) == (step == 1L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)
    check(function(a, x) {
        for (j in 1L:5L)
            for (i in seq.int(2L * j, nrow(a), by = 2L))
                a[i, j] <- x[i] + a[i, j]
        list(a, i, j)
    }, a, x)

    # With no aligned suffix, the original loop must restart at the
    # first unprocessed counter, even after binding a whole group.
    for (f in list(
        function(a, x) {
            j <- 1
            while (j <= 5) {
                for (i in seq.int(j, 11, by = 2)) a[i, j] <- x[i] + a[i, j]
                j <- j + 1
            }
            list(a, i, j)
        },
        function(a, x) {
            j <- 0
            repeat {
                j <- j + 1
                for (i in seq.int(j, 11, by = 2)) a[i, j] <- x[i] + a[i, j]
                if (j >= 5) break
            }
            list(a, i, j)
        }
    )) check(f, a, x, grouped = FALSE)

    # Guard both the shared rows and each private remainder.
    check(function(a, x) {
        for (j in 1L:ncol(a))
            for (i in 1L:j)
                if (x[i] > 0) a[i, j] <- sqrt(x[i]) + a[i, j]
        list(a, i, j)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            i <- 1L
            while (i <= j) {
                if (x[i] > 0) a[i, j] <- sqrt(x[i]) + a[i, j]
                i <- i + 1L
            }
        }
        list(a, i, j)
    }, a, x)

    # Recheck stable offsets, scales and padded blocks on every cache hit.
    offset <- function(a, x, k) {
        for (j in 1L:8L)
            for (i in seq_along(x)) a[i, j + k] <- x[i] + a[i, j + k]
        list(a, i, j)
    }
    g <- accelerate(offset)
    for (k in c(1L, 0L, 1L)) {
        before <- stats(g)
        stopifnot(exact(g(a, x, k), offset(a, x, k)), groups(stats(g) - before) > 0)
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3)
    blocks <- function(y, x, pitch) {
        for (j in 1L:8L)
            for (i in seq.int(1L, length(x), by = 1L))
                y[(j - 1L) * pitch + i] <- x[i] + y[(j - 1L) * pitch + i]
        list(y, j, i)
    }
    g <- accelerate(blocks)
    y <- as.numeric(a)
    for (pitch in c(11L, 12L, 10L, 0L, 11L)) {
        before <- stats(g)
        stopifnot(exact(g(y, x, pitch), blocks(y, x, pitch)),
                  (groups(stats(g) - before) > 0) == (pitch >= length(x)))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 5, stats(g)["retries"] == 0)
    check(function(y, x) {
        for (j in 1L:8L) {
            d <- length(x) + 1L
            for (i in seq_along(x)) y[(j - 1L) * d + i] <- exp(x[i])
        }
        list(y, i, j, d)
    }, y, v)
    padded <- function(y, x, n) {
        for (j in 1L:8L)
            for (i in seq_along(x)) y[(j - 1L) * (n + 1L) + i] <- exp(x[i])
        list(y, i, j)
    }
    kernel <- accelerate(padded)
    for (n in c(11L, 9L, 10L)) {
        before <- stats(kernel)
        stopifnot(exact(kernel(y, v, n), padded(y, v, n)),
                  (groups(stats(kernel) - before) > 0) == (n + 1L >= length(v)))
    }
    stopifnot(stats(kernel)["kernels"] == 1, stats(kernel)["retries"] == 0)
    # Only the distance between visited rows matters for flat storage.
    # Leading and trailing steps must agree with the loop exit condition.
    local_bounds <- function(y, x, last) {
        for (j in 1L:8L) {
            lo <- 1L
            hi <- last
            for (i in lo:hi)
                y[(j - 1L) * 10L + i] <- x[i] + y[(j - 1L) * 10L + i]
        }
        list(y, j, i, lo, hi)
    }
    g <- accelerate(local_bounds)
    for (last in c(10L, 11L, 9L)) {
        before <- stats(g)
        stopifnot(exact(g(y, x, last), local_bounds(y, x, last)),
                  (groups(stats(g) - before) > 0) == (last <= 10L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)
    check(function(y, x, pitch) {
        for (j in 1L:8L)
            for (i in 2L:length(x))
                y[(j - 1L) * pitch + i] <- x[i] + y[(j - 1L) * pitch + i]
        list(y, j, i)
    }, y, x, 10L)
    for (f in list(
        function(y, x, p, n) {
            for (j in 1L:8L) {
                i <- 1L
                while (i <= n) {
                    y[(j - 1L) * p + i] <- x[i] + y[(j - 1L) * p + i]
                    i <- i + 1L
                }
            }
            list(y, i, j)
        },
        function(y, x, p, n) {
            for (j in 1L:8L) {
                i <- 0L
                repeat {
                    i <- i + 1L
                    y[(j - 1L) * p + i] <- x[i] + y[(j - 1L) * p + i]
                    if (i >= n) break
                }
            }
            list(y, i, j)
        }
    )) {
        g <- accelerate(f)
        for (pitch in c(11L, 10L, 12L)) {
            before <- stats(g)
            stopifnot(exact(g(y, x, pitch, 11L), f(y, x, pitch, 11L)),
                      (groups(stats(g) - before) > 0) == (pitch >= 11L))
        }
        stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3, stats(g)["retries"] == 0)
    }

    # The diagonal belongs to both axes. A read before the sweep and
    # a final write must agree with the axis used by every other access.
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            t <- a[j, j]
            for (i in seq_along(x)) a[i, j] <- a[i, j] + t * x[i]
            a[j, j] <- a[j, j] - t
        }
        list(a, t, i, j)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            t <- a[j, j]
            for (i in 1L:ncol(a)) a[j, i] <- a[j, i] + t * x[i]
        }
        list(a, t, i, j)
    }, a, x)
    check(function(a, x) {
        for (j in 1L:ncol(a)) {
            t <- a[j, j]
            for (i in 1L:ncol(a)) a[i, j] <- a[j, i] + t * x[i]
        }
        list(a, t, i, j)
    }, a, x, grouped = FALSE)

    scaled <- function(a, x, k) {
        for (j in 1L:4L)
            for (i in seq_along(x)) a[i, k * j + 1L] <- x[i] + a[i, k * j + 1L]
        list(a, i, j)
    }
    g <- accelerate(scaled)
    for (k in c(2L, 0L, 1L)) {
        before <- stats(g)
        stopifnot(exact(g(a, x, k), scaled(a, x, k)),
                  (groups(stats(g) - before) > 0) == (k != 0L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 3)

    # A dynamic origin and stride can select disjoint columns together.
    strided <- function(a, x, offset, stride) {
        for (j in 1L:4L)
            for (i in seq_along(x))
                a[i, offset + (j - 1L) * stride] <- x[i] + a[i, offset + (j - 1L) * stride]
        list(a, i, j)
    }
    g <- accelerate(strided)
    for (stride in c(2L, 0L, -2L, 1L)) {
        offset <- if (stride < 0) 9L else 2L
        before <- stats(g)
        stopifnot(exact(g(a, x, offset, stride), strided(a, x, offset, stride)),
                  (groups(stats(g) - before) > 0) == (stride != 0L))
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["runs"] == 4, stats(g)["retries"] == 0)
    check(function(a, x, k, s) {
        for (j in 1L:4L)
            for (i in seq_along(x))
                a[i, k + j * s] <- x[i] + a[i, k + (j - 1L) * s]
        list(a, i, j)
    }, a, x, 1L, 2L, grouped = FALSE)

    # A standalone loop keeps one body for a small update and groups
    # columns when there is enough work. Both update the caller.
    for (p in c(8L, 1024L, 2048L, 8192L)) for (counted in c(FALSE, TRUE)) {
        a <- matrix(0, 11L, p)
        probe <- function() NULL
        loop <- if (counted) quote(for (j in 1L:p) {
            i <- 1L
            while (i <= length(x)) { a[i, j] <- a[i, j] + x[i]; i <- i + 1L }
        }) else quote(for (j in 1L:p)
            for (i in seq_along(x)) a[i, j] <- a[i, j] + x[i])
        body(probe) <- accelerate:::prepare_loop(loop, NULL, environment())
        expected <- a + x
        eval(body(probe), envir = environment())
        s <- stats(probe)
        stopifnot(exact(a, expected), i == 11L + counted, j == p, s["runs"] == 1,
                  (groups(s) > 0) == (p > 8L),
                  s["simd_elements"] == if (paired && p == 8192L) 10 * p else 0)
    }

    # The two grouped sweeps have independent compilation costs.
    x <- seq_len(16L) / 11
    y <- seq_len(16384L) / 97
    flag <- TRUE
    # A common guard keeps the shorter traversal inside the grouped body.
    for (short in list(quote(for (i in seq_along(x)) a[i, j] <- x[i] * 2 + 1),
                       quote(if (flag) for (i in seq_along(x)) a[i, j] <- x[i] * 2 + 1),
                       quote(if (flag) {
                           i <- 1L
                           while (i <= length(x)) { a[i, j] <- x[i] * 2 + 1; i <- i + 1L }
                       }))) {
        a <- matrix(0, 16L, 8L)
        b <- matrix(0, 16384L, 8L)
        loop <- substitute(for (j in 1L:8L) {
            for (k in seq_along(y)) b[k, j] <- y[k] * 2 + 1
            SHORT
        }, list(SHORT = short))
        body(probe) <- accelerate:::prepare_loop(loop, NULL, environment())
        eval(body(probe), envir = environment())
        s <- stats(probe)
        stopifnot(exact(a, matrix(x * 2 + 1, 16L, 8L)), exact(b, matrix(y * 2 + 1, 16384L, 8L)),
                  s["runs"] == 1, s["retries"] == 0, groups(s) > 0,
                  s["simd_elements"] == if (paired) 131072L else 0)
    }
})

options(old_mode)
