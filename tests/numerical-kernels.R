library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    paired <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    pairs <- function(n) if (paired) n - n %% 2 else 0
    same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)
    stats <- function(g) accelerate:::loop_stats(g)
    groups <- function(s) sum(s[c("jammed_by_2", "jammed_by_4", "jammed_by_8")])
    check <- function(f) {
        g <- accelerate(f)
        function(...) {
            args <- list(...)
            before <- stats(g)
            expected <- do.call(f, args)
            actual <- do.call(g, args)
            stopifnot(same(actual, expected))
            changes <- Map(`-`, stats(g), before)
            stopifnot(all(vapply(changes, function(s) s["retries"] == 0, logical(1L))))
            Reduce(`+`, changes)
        }
    }

    # Reuse one kernel across disjoint and overlapping panels of one matrix.
    # The final saved element and all three counters remain visible in R.
    panel <- function(a, lo, hi, top, left, right) {
        for (k in lo:hi)
            for (j in left:right) {
                u <- a[k, j]
                for (i in top:nrow(a)) a[i, j] <- a[i, j] - a[i, k] * u
            }
        list(a, u, i, j, k)
    }
    a <- matrix(sin(seq_len(65L^2)) / 7, 65L)
    saved <- a[, ]
    g <- accelerate(panel)
    for (bounds in list(c(2L, 9L, 10L, 10L, 18L), c(2L, 9L, 9L, 10L, 18L),
                        c(2L, 9L, 10L, 9L, 18L), c(9L, 2L, 10L, 10L, 18L),
                        c(2L, 9L, 10L, 18L, 10L), c(2L, 8L, 10L, 10L, 18L),
                        c(3L, 43L, 45L, 46L, 64L))) {
        args <- c(list(a), as.list(bounds))
        before <- stats(g)[[1L]]
        stopifnot(same(do.call(g, args), do.call(panel, args)), same(a, saved))
        delta <- stats(g)[[1L]] - before
        tiled <- bounds[2L] - bounds[1L] >= 7L && bounds[5L] > bounds[4L] &&
            min(bounds[3:4]) > bounds[2L]
        stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                  (delta["reduction_tiles"] > 0) == (paired && tiled))
    }
    bad <- a
    bad[63L, 41L] <- NA_real_
    before <- stats(g)[[1L]]
    stopifnot(same(g(bad, 3L, 43L, 45L, 46L, 64L), panel(bad, 3L, 43L, 45L, 46L, 64L)),
              stats(g)[[1L]]["retries"] == 1,
              stats(g)[[1L]]["reduction_tiles"] == before["reduction_tiles"],
              same(g(a, 3L, 43L, 45L, 46L, 64L), panel(a, 3L, 43L, 45L, 46L, 64L)),
              stats(g)[[1L]]["kernels"] == 1)

    # Both transposed inputs share the destination. The pass interval
    # lies above the output indices. Columns end in a partial group.
    transposed <- check(function(a, start) {
        for (i in 2:20)
            for (k in seq.int(start, 40L, by = 1L))
                for (j in 4:18) a[i, j] <- a[i, j] + a[k, i] * a[j, k]
        list(a, i, j, k)
    })
    for (start in c(21L, 20L, 22L)) {
        s <- transposed(a, start)
        stopifnot((s["reduction_tiles"] > 0) == (paired && start > 20L))
    }

    # Back substitution updates a shrinking prefix across independent columns.
    upper <- function(a, b, first, last) {
        n <- nrow(a)
        for (k in n:1L) {
            for (j in first:last) {
                u <- b[k, j] / a[k, k]
                b[k, j] <- u
                if (k > 1L) {
                    for (i in 1L:(k - 1L)) b[i, j] <- b[i, j] - a[i, k] * u
                }
            }
        }
        list(b, u, i, j, k)
    }
    g <- accelerate(upper)
    for (n in c(7L, 16L, 17L, 65L)) {
        a <- diag(n) + 0.03
        b <- matrix(seq_len(n * 9L) / 7, n)
        for (last in c(1L, 4L, 7L, 8L, 9L)) {
            stopifnot(same(g(a, b, 1L, last), upper(a, b, 1L, last)),
                      same(g(a, b, last, 1L), upper(a, b, last, 1L)))
        }
    }
    s <- stats(g)[[1L]]
    stopifnot(s["runs"] == 40, s["kernels"] == 1, s["retries"] == 0)
    if (R.version$arch %in% c("aarch64", "arm64")) {
        stopifnot(s["jammed_by_4"] > 0, s["unrolled_by_2"] > 0)
    }
    # A failed lane in either pair discards the group's earlier writes.
    for (j in 5:8) for (i in 1:4) {
        bad <- b
        bad[i, j] <- if (i <= 2L) NA_real_ else NaN
        original <- bad[, ]
        stopifnot(same(g(a, bad, 1L, 9L), upper(a, bad, 1L, 9L)), same(bad, original))
    }
    stopifnot(stats(g)[[1L]]["retries"] == 16, same(g(a, b, 1L, 9L), upper(a, b, 1L, 9L)),
              stats(g)[[1L]]["kernels"] == 1)

    # Cross several pivot blocks on the same kernel. A final partial
    # column group and an odd row must keep the original R indices.
    n <- 337L
    a <- diag(n) + 0.0003
    b <- matrix(sin(seq_len(n * 9L)), n)
    for (width in c(1L, 3L, 4L, 7L, 8L, 9L)) {
        before <- stats(g)[[1L]]
        stopifnot(same(g(a, b, 1L, width), upper(a, b, 1L, width)))
        delta <- stats(g)[[1L]] - before
        stopifnot(delta["retries"] == 0, (delta["reduction_tiles"] > 0) == paired)
    }
    bad <- a
    bad[2L, n - 3L] <- NA_real_
    original <- b[, ]
    before <- stats(g)[[1L]]
    stopifnot(same(g(bad, b, 1L, 9L), upper(bad, b, 1L, 9L)), same(b, original),
              stats(g)[[1L]]["retries"] == before["retries"] + 1,
              stats(g)[[1L]]["reduction_tiles"] == before["reduction_tiles"],
              same(g(a, b, 1L, 9L), upper(a, b, 1L, 9L)), stats(g)[[1L]]["kernels"] == 1)

    # A zero pivot skips every read in that row loop, even when later
    # coefficient columns are absent. Mix dense, partial and empty columns.
    lower <- check(function(a, b, n) {
        i <- 0L
        for (k in seq_len(n - 1L))
            for (j in seq_len(ncol(b))) {
                u <- b[k, j]
                if (u != 0)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[i, k] * u
            }
        list(b, i, j, k, u)
    })
    z <- b
    z[, 3L] <- 0
    z[1:73, 5L] <- 0
    # The first tile needs a pair of rows beyond the host's pivot block.
    for (size in c(9L, 10L, 17L, 18L, 33L, 34L, 51L, 129L, n, 5L, n)) {
        s <- lower(a, z, size)
        tiled <- paired && size >= attr(s, "block_rows")$passes + 2L
        stopifnot((s["reduction_tiles"] > 0) == tiled)
    }
    zero <- matrix(0, n, 7L)
    stopifnot(lower(matrix(NA_real_, 1L), zero, n)["simd_elements"] == 0)
    zero[1L, 1L] <- 1
    stopifnot(lower(matrix(0, n, 1L), zero, n)["retries"] == 0)

    # The last column can skip every read of its weight.
    weighted <- check(function(a, b, w, n) {
        for (k in seq_len(n - 1L))
            for (j in seq_len(ncol(b))) {
                u <- b[k, j]
                if (u != 0)
                    for (i in (k + 1L):n) b[i, j] <- b[i, j] - a[i, k] * u * w[j]
            }
        b
    })
    z <- b[, 1:5]
    z[, 5L] <- 0
    s <- weighted(a, z, c(1, 2, 3, 4), n)
    stopifnot((s["reduction_tiles"] > 0) == paired)

    # With columns outside the pivot loop, the last active iteration in
    # R can belong to an earlier block in the transformed traversal.
    descending <- check(function(a, b, n) {
        for (j in seq_len(ncol(b)))
            for (k in seq.int(n, 2L, by = -1L))
                if (b[k, j] != 0)
                    for (i in seq_len(k - 1L)) b[i, j] <- b[i, j] - a[k, i] * b[k, j]
        list(b, i, j, k)
    })
    z <- b
    z[1:220, 9L] <- 0
    s <- descending(matrix(0, n, n), z, n)
    stopifnot((s["reduction_tiles"] > 0) == paired)

    # An in-place coefficient panel must miss every output column.
    inplace <- check(function(a, n, left) {
        for (k in 1L:(n - 1L))
            for (j in left:(left + 4L))
                for (i in (k + 1L):n) a[i, j] <- a[i, j] - a[i, k] * a[k, j]
        list(a, i, j, k)
    })
    a <- matrix(cos(seq_len(n * (n + 6L))) / n, n)
    for (left in c(n, n - 1L, n + 1L)) {
        s <- inplace(a, n, left)
        stopifnot((s["reduction_tiles"] > 0) == (paired && left >= n))
    }

    # The source may move inside an otherwise independent group on a
    # cached call. A partial group resumes before the first unsafe store.
    project <- function(a, k) {
        for (j in 2L:ncol(a)) {
            s <- 0
            for (r in seq_len(nrow(a))) s <- s + a[r, k] * a[r, j]
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] - a[i, k] * s
        }
        list(a, s, i, j)
    }
    a <- matrix(seq_len(117L) / 123, 13L)
    projection <- check(project)
    for (k in c(1L, 2L, 5L, 8L, 9L, 1L)) {
        s <- projection(a, k)
        stopifnot(s["runs"] == 1)
        if (k == 1L) stopifnot(groups(s) > 0)
    }
    rows <- check(function(a, k) {
        for (i in 2L:nrow(a))
            for (j in seq_len(ncol(a))) a[i, j] <- a[i, j] - a[k, j] * 0.75
        list(a, i, j)
    })
    for (k in c(1L, 4L, 9L, 1L)) rows(a, k)

    # Elimination can reuse the pivot column until a destination reaches
    # it. With a shifted destination, compare k with j + 1 on every call.
    eliminate <- check(function(a, k) {
        for (j in seq_len(ncol(a) - 1L)) {
            u <- a[1L, j + 1L]
            for (i in 2L:nrow(a))
                a[i, j + 1L] <- a[i, j + 1L] - a[i, k] * u
        }
        list(a, i, j, u)
    })
    for (k in c(1L, 2L, 5L, 7L, 9L, 1L)) {
        s <- eliminate(a, k)
        if (k == 1L) stopifnot(groups(s) > 0)
    }

    # Running totals keep their exact order, even across the odd tail.
    x <- rep(c(1e16, 1, -1e16, 1, -0, 0.25, -0.5), 5L)
    integral <- check(function(x, y) {
        z <- numeric(length(x))
        for (i in 2L:length(x))
            z[i] <- z[i - 1L] + (x[i] - x[i - 1L]) * (y[i] + y[i - 1L]) / 2
        list(z, i)
    })
    for (n in c(16L, 2L, 3L, 35L, 10L)) {
        s <- integral(seq_len(n) / n, x[seq_len(n)])
        stopifnot(s["simd_elements"] == pairs(n - 1L))
    }
    reverse <- check(function(y) {
        i <- length(y) - 1L
        while (i > 0L) {
            y[i] <- y[i] - y[i + 1L]
            i <- i - 1L
        }
        list(y, i)
    })
    s <- reverse(x)
    stopifnot(s["simd_elements"] == pairs(length(x) - 1L))
    scan <- check(function(a) {
        j <- 2L
        repeat {
            a[2L, j] <- a[2L, j - 1L] + a[1L, j]
            j <- j + 1L
            if (j > ncol(a)) break
        }
        list(a, j)
    })
    stopifnot(scan(a)["simd_elements"] == pairs(ncol(a) - 1L))
    rowscan <- check(function(a, k) {
        for (j in 2L:ncol(a)) a[2L, j] <- a[2L, j - 1L] + a[k, j - 1L]
        a
    })
    for (k in c(1L, 2L, 3L))
        stopifnot(rowscan(a, k)["simd_elements"] == if (k == 2L) 0 else pairs(ncol(a) - 1L))

    # Direction determines which neighbour carries the running result.
    # Lookahead and non-unit steps keep the independent paired traversal.
    both <- check(function(x, first, last, by) {
        for (i in seq.int(first, last, by = by)) x[i] <- x[i + 1L] + x[i - 1L]
        x
    })
    for (by in c(1L, -1L, 2L, -2L)) {
        ends <- c(2L, length(x) - 1L)
        if (by < 0L) ends <- rev(ends)
        n <- length(seq.int(ends[1L], ends[2L], by = by))
        stopifnot(both(x, ends[1L], ends[2L], by)["simd_elements"] == pairs(n))
    }

    # Selected and skipped values must match on the same cached kernel.
    branch <- check(function(x, flag) {
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            if (flag) y[i] <- x[i] * 2 + 1 else y[i] <- x[i] - 2
        }
        list(y, i)
    })
    for (flag in c(TRUE, FALSE, TRUE))
        stopifnot(branch(x, flag)["simd_elements"] == pairs(length(x)))
    # Counted loops evaluate the invariant choice after the entry test.
    # Keep integer and logical output types through the packed prefix.
    counted <- check(function(x, flag) {
        y <- integer(length(x))
        i <- 1L
        while (i <= length(x)) {
            if (flag) y[i] <- x[i] * 2L else y[i] <- x[i] - 1L
            i <- i + 1L
        }
        list(y, i)
    })
    post <- check(function(x, flag) {
        y <- logical(length(x))
        i <- 1L
        repeat {
            if (flag) y[i] <- x[i] > 2L else y[i] <- x[i] == 1L
            i <- i + 1L
            if (i > length(x)) break
        }
        list(y, i)
    })
    for (flag in c(TRUE, FALSE)) for (n in 10:11) {
        stopifnot(counted(seq_len(n), flag)["simd_elements"] == pairs(n),
                  post(seq_len(n), flag)["simd_elements"] == pairs(n))
    }

    # The first store can change a counted loop's bound. Every choice,
    # including the lookahead inside the second branch, must check it.
    changing <- check(function(x, flag) {
        i <- 1L
        while (i <= x[1L]) {
            if (flag) x[i] <- 0 else x[i] <- x[i + 1L] + 1
            i <- i + 1L
        }
        list(x, i)
    })
    for (flag in c(FALSE, TRUE, FALSE)) {
        s <- changing(c(8, numeric(8L)), flag)
        stopifnot(s["runs"] == 1, s["simd_elements"] == 0)
    }

    select <- check(function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) if (x[i] > 0) y[i] <- x[i]
        y
    })
    stopifnot(select(x)["simd_elements"] == pairs(length(x)))
    lazy <- accelerate(function(x, y) {
        for (i in seq_along(x)) if (x[i] > 0) y[i] <- x[i]
        function() y
    })
    src <- c(1, 2)
    result <- lazy(c(-1, -2), src)
    src <- c(3, 4)
    stopifnot(identical(result(), src))

    # A forced promise still carries its original expression until an
    # assignment actually occurs. The last odd cell can be the only write.
    selected <- function(x, y) {
        force(y)
        for (i in seq_along(x)) if (x[i] > 0) y[i] <- x[i]
        substitute(y)
    }
    g <- accelerate(selected)
    for (values in list(c(-1, -2), c(1, -2), c(-1, 2), c(-1, -2, -3), c(-1, -2, 3))) {
        z <- numeric(length(values))
        stopifnot(same(g(values, z), selected(values, z)))
    }
    stopifnot(stats(g)[[1L]]["runs"] == 5, stats(g)[[1L]]["simd_elements"] == pairs(2L) * 5)

    copy <- check(function(x, y) {
        for (i in seq_along(x)) if (x[i] > 0) y[i] <- x[i]
        y
    })
    for (x1 in list(c(-2, 3), c(-2L, 3L), c(2L, 3L))) {
        y <- if (is.integer(x1)) rep(NA_integer_, 2L) else rep(NA_real_, 2L)
        stopifnot(copy(x1, y)["simd_elements"] == pairs(2L))
    }

    # Both arms reuse the tested cell. Inactive lanes must not report
    # integer overflow, 0/0 or a missing value in a preserved destination.
    scale <- check(function(x, y, cutoff) {
        for (i in seq_along(x))
            if (cutoff < x[i]) y[i] <- x[i] * 2L else y[i] <- abs(x[i])
        y
    })
    for (v in list(c(-2147483647L, 3L, 0L, 2L, 1L), c(-0, 1, -2, 3, 0)))
        stopifnot(scale(v, v, 0L)["simd_elements"] == pairs(length(v)))
    # Equivalent eager conditions can skip a store with next or if.
    # The leading step in the counted loop always executes.
    for (f in list(
        function(x, y) {
            for (i in seq_along(x)) if (x[i] > -1 & x[i] < 1) y[i] <- x[i] * 2
            list(i, y)
        },
        function(x, y) {
            for (i in seq_along(x)) {
                if (x[i] <= -1 | x[i] >= 1) next
                y[i] <- x[i] * 2
            }
            list(i, y)
        },
        function(x, y) {
            for (i in length(x):1L)
                if (x[i]) y[i] <- x[i]^2 else next
            list(i, y)
        },
        function(x, y) {
            i <- 0L
            while (i < length(x)) {
                i <- i + 1L
                if (!x[i]) next else y[i] <- x[i] + 2
            }
            list(i, y)
        }
    )) {
        masked <- check(f)
        for (v in list(c(-2, 0, 0.5, 1, -0), c(TRUE, FALSE, TRUE, TRUE)))
            stopifnot(masked(v, numeric(length(v)))["simd_elements"] == pairs(length(v)))
    }
    # A skipped short-circuit operand may read past the end.
    short <- check(function(x, y) {
        for (i in seq_along(x))
            if (x[i] > 0 && x[i + 1L] > 0) y[i] <- 1
        y
    })
    stopifnot(short(c(1, 1, 0, 0), numeric(4L))["simd_elements"] == 0)
    threshold <- check(function(x, y, k) {
        for (i in seq_along(x))
            if (x[i] > k) y[i] <- x[i] - k
        y
    })
    clamp <- check(function(x, y, j) {
        for (i in seq_len(nrow(x)))
            if (x[i, j] > y[i, j]) y[i, j] <- x[i, j]
        y
    })
    for (k in c(-1L, 0L, 3L)) {
        v <- -4L:4L
        m <- matrix(c(v, -v), ncol = 2L)
        stopifnot(threshold(v, v, k)["simd_elements"] == pairs(length(v)),
                  clamp(m, -m, 2L)["simd_elements"] == pairs(length(v)))
    }
    rows <- check(function(x, y) {
        i <- ncol(x)
        while (i >= 1L) {
            if (x[1L, i] != 0) y[i, 2L] <- x[1L, i] / x[1L, i]
            i <- i - 1L
        }
        list(y, i)
    })
    for (n in 8:9) {
        a1 <- matrix(rep(c(0, 1, 1, 2), length.out = n * 2L), 2L)
        a2 <- matrix(NA_real_, n, 2L)
        stopifnot(rows(a1, a2)["simd_elements"] == pairs(n))
    }
    selected <- function(x) {
        for (i in seq_along(x))
            if (x[i] > 0L) x[i] <- x[i] + 1L
        x
    }
    g <- accelerate(selected)
    v <- c(1:7, 2147483647L)
    copy_v <- v + 0L
    stopifnot(same(g(1:8), selected(1:8)),
              same(suppressWarnings(g(v)), suppressWarnings(selected(v))),
              same(v, copy_v), same(g(1:8), selected(1:8)),
              stats(g)[[1L]]["retries"] == 1)
    lazy <- accelerate(function(x, y, k) {
        for (i in seq_along(x)) if (x[i] < 0) y[i] <- x[i] * k
        function() k
    })
    k <- 9
    deferred <- lazy(1:8, numeric(8L), k)
    k <- 0
    stopifnot(identical(deferred(), k))

    # An invalid indirect read must discard earlier writes.
    permute <- function(x, ix) {
        y <- numeric(length(ix))
        for (i in seq_along(ix)) y[i] <- x[ix[i]]
        y
    }
    g <- accelerate(permute)
    for (ix in list(c(4L, 2L, 2L, 1L), c(1L, 2L, 3L, 99L), 5:1))
        stopifnot(same(g(x, ix), permute(x, ix)))
    stopifnot(stats(g)[[1L]]["retries"] == 1, stats(g)[[1L]]["simd_elements"] == pairs(4L) * 2)

    for (input in list(1:8, (1:8) > 4L))
        stopifnot(check(permute)(input, c(4L, 3L, 2L, 2L, 6L))["simd_elements"] == pairs(5L))

    # Only the final matrix escapes the frame. Repeated uses of a private
    # temporary do not require another traversal or a second result array.
    chain <- function(x, y) {
        d <- x - y
        sq <- d * d
        sq + 1
    }
    g <- accelerate(chain)
    for (n in c(3L, 4L, 5L)) {
        x <- matrix(seq_len(3L * n) / 7, n)
        y <- seq_len(n)
        stopifnot(same(g(x, y), chain(x, y)))
    }
    stopifnot(length(stats(g)) == 1L, stats(g)[[1L]]["runs"] == 3,
              stats(g)[[1L]]["simd_elements"] == pairs(9) + pairs(12) + pairs(15))
    passes <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- x[i] * 2
        for (i in seq_along(x)) y[i] <- y[i] + 1
        list(y, i)
    }
    g <- accelerate(passes)
    stopifnot(same(g(a), passes(a)), length(stats(g)) == 1L,
              stats(g)[[1L]]["simd_elements"] == pairs(length(a)))
    # Replacing the current cell preserves the next seq_along extent.
    in_place <- function(x) {
        for (i in seq_along(x)) x[i] <- x[i] * 2
        for (i in seq_along(x)) x[i] <- x[i] + 1
        list(x, i)
    }
    g <- accelerate(in_place)
    for (x in list(seq_len(8L) / 7, seq_len(9L) / 7, a)) {
        original <- serialize(x, NULL)
        stopifnot(same(g(x), in_place(x)), identical(original, serialize(x, NULL)))
    }
    stopifnot(length(stats(g)) == 1L, stats(g)[[1L]]["runs"] == 3,
              stats(g)[[1L]]["simd_elements"] == pairs(8) + pairs(9) + pairs(length(a)))

    for (x in list(numeric(), 1:7, c(2, NA_real_, 5))) {
        stopifnot(same(g(x), in_place(x)))
    }

    # A changed count must be read again before the second pass.
    new_count <- function(x) {
        for (i in seq_len(x)) x[i] <- x[i] + 1L
        for (i in seq_len(x)) x[i] <- x[i] + 1L
        list(x, i)
    }
    g <- accelerate(new_count)
    stopifnot(same(g(1L), new_count(1L)))

    # When a promise needs evaluation, the original passes can still
    # run natively. Its effects occur once, at the original R read.
    supplied <- function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] * 2
        for (i in seq_along(x)) y[i] <- y[i] + 1
        y
    }
    g <- accelerate(supplied)
    y <- numeric(16L)
    calls <- 0L
    answer <- g({ calls <- calls + 1L; rep(2, 16L) }, y)
    stopifnot(same(answer, rep(5, 16L)), calls == 1L, length(stats(g)) == 2L,
              all(vapply(stats(g), function(s) s["runs"] == 1, logical(1L))))
    g <- accelerate(function(x, y) {
        d <- x * 2
        d + y
    })
    stopifnot(same(g(y, rep(2, 16L)), rep(2, 16L)), stats(g)[[1L]]["runs"] == 1)

    changed <- function(x) {
        for (i in seq_along(x)) x[i] <- x[i] + 1
        for (i in seq_along(x)) x[i] <- x[1L] + x[i]
        x
    }
    g <- accelerate(changed)
    stopifnot(same(g(a), changed(a)), length(stats(g)) == 2L)

    # An NA or NaN in a data stream may be copied or scaled. It still
    # triggers recovery as an index, predicate or invalid arithmetic result.
    scaled <- check(function(x) {
        y <- matrix(0, nrow(x), ncol(x))
        for (j in seq_len(ncol(x)))
            for (i in seq_len(nrow(x))) y[i, j] <- x[i, j] * 2 + 1
        y
    })
    for (v in list(NA_real_, NaN, 0.5)) {
        a[c(1L, 4L, length(a))] <- v
        stopifnot(scaled(a)["runs"] == 1)
    }

    typed <- check(function(x) {
        y <- integer(length(x))
        for (i in seq_along(x)) {
            w <- x[i] + 1L
            y[i] <- w * 2L
        }
        list(y, w)
    })
    stopifnot(typed(1:11)["simd_elements"] == pairs(11L))
    dims <- check(function(x, a) x + nrow(a) + ncol(a) + length(a))
    for (x in list(1:8, as.double(1:8))) {
        stopifnot(dims(x, a)["simd_elements"] == pairs(8L))
        for (f in list(function(x) x + length(x), function(x) x == length(x))) {
            s <- check(f)(x)
            stopifnot(s["runs"] == 1, s["simd_elements"] == pairs(8L))
        }
        s <- check(function(a, x) x + length(a))(1, x)
        stopifnot(s["runs"] == 1, s["simd_elements"] == pairs(8L))
    }
})

# Inspecting a loop body must not dispatch methods on embedded constants.
is.numeric.uninspected <- function(x) stop("unexpected method call")
local({
    k <- structure(1, class = "uninspected")
    f <- function(x) NULL
    body(f) <- bquote({
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- .(k)
        y
    })
    g <- accelerate(f)
    stopifnot(identical(g(1:4), f(1:4)))
})
rm(is.numeric.uninspected)

options(old_mode)
