library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    pairs <- function(n) if (packed) n - n %% 2L else 0L
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    check <- function(f) {
        g <- accelerate(f)
        total <- runs <- 0
        function(n, ...) {
            args <- list(...)
            stopifnot(same(do.call(g, args), do.call(f, args)))
            runs <<- runs + 1
            total <<- total + pairs(n)
            s <- stats(g)
            stopifnot(s["runs"] == runs, s["retries"] == 0,
                      s["kernels"] == 1, s["simd_elements"] == total)
            invisible(s)
        }
    }

    # The sum is sensitive to reassociation. Exercise both lane orders
    # and all remainders on the same kernel, including a singleton.
    x <- rep(c(1e16, 1, -1e16, 1, -0, 0.5, -0.25), 5L)
    range <- check(function(x, a, b, s) {
        for (i in a:b) s <- s + x[i]
        list(s, i)
    })
    for (n in 1:31) {
        range(n, x, 2L, n + 1L, -0)
        range(n, x, n + 1L, 2L, 0.25)
    }
    chain <- check(function(x, k) {
        s <- 0
        for (i in k:length(x)) s <- s + x[i] - x[i - 1L]
        list(s, i)
    })
    chain(length(x) - 1L, x, 2L)
    # Adjacent updates and a local carrying an intermediate value have
    # the same row order as a composed expression. The local stays visible.
    adjacent <- check(function(x, k) {
        s <- 0
        for (i in k:length(x)) {
            s <- s + x[i]
            s <- s - x[1L]
        }
        list(s, i)
    })
    via_local <- check(function(x, k) {
        s <- 1
        for (i in k:length(x)) {
            a <- s + x[i]
            b <- a / length(x)
            s <- b - x[1L]
        }
        list(a, b, s, i)
    })
    for (k in 1:4) {
        adjacent(length(x) - k + 1L, x, k)
        via_local(length(x) - k + 1L, x, k)
    }
    previous <- check(function(x) {
        s <- 0
        for (i in 1L:length(x)) {
            prev <- s
            s <- prev + x[i]
        }
        list(s, prev)
    })
    previous(12L, x[1:12])
    previous(13L, x[1:13])
    changed <- check(function(x) {
        s <- 0
        for (i in 1L:length(x)) {
            s <- s + x[i]
            x[i] <- x[i] * 3
            s <- s - x[i]
        }
        list(x, s)
    })
    # The original load and the value read after the assignment now
    # use separate slots. The two sum updates retain their source order.
    changed(12L, as.double(1:12))
    changed(length(x), x)
    clipped <- function(x, bound) {
        s <- 0
        for (i in 1L:length(x)) s <- s + min(x[i], bound) / length(x)
        s
    }
    clipped_sum <- check(clipped)
    clipped_sum(length(x), x, 2)
    g <- accelerate(clipped)
    missing <- x
    missing[2L] <- NA_real_
    stopifnot(same(g(missing, 1), clipped(missing, 1)), stats(g)["retries"] == 1,
              same(g(x, 1), clipped(x, 1)), stats(g)["kernels"] == 1)
    shifted <- check(function(x, m, a, b, step) {
        s <- 1
        z <- 0
        for (i in seq.int(a, b, by = step)) {
            v <- m[2L, i] - x[i + 1L]
            s <- s - v * m[1L, i]
            z <- x[i]^2 + z
        }
        list(s, z, v, i)
    })
    m <- matrix(sin(1:70), 2L)
    for (by in c(1L, 2L, 3L, 5L)) {
        n <- length(seq.int(2L, 33L, by = by))
        shifted(n, x, m, 2L, 33L, by)
        shifted(n, x, m, 33L, 2L, -by)
    }
    stepped <- check(function(x, step) {
        s <- 1
        for (i in seq(1, 15, by = step)) s <- s / (x[i] + 1)
        list(s, i)
    })
    stepped(8L, abs(x), 2)
    stepped(5L, abs(x), 3)

    fractions <- check(function(a, b, by) {
        s <- 0
        for (i in seq(a, b, by = by)) s <- s + i * i
        list(s, i)
    })
    fractions(11L, 0, 1, 0.1)
    fractions(10L, 1, -1.25, -0.25)

    # Counter values can be ordinary numeric data as well as addresses.
    counter <- check(function(x, a, b) {
        s <- 0
        for (i in a:b) s <- s + i * x[i]
        list(s, i)
    })
    counter(14L, x, 3L, 16L)
    counter(15L, x, 17L, 3L)
    for (v in list(x, seq_len(17L), rep(c(TRUE, FALSE), 7L))) {
        each <- check(function(x) {
            s <- 0
            t <- -1
            for (a in x) {
                s <- s + a^2
                t <- t * a
            }
            list(s, t, a)
        })
        each(length(v), v)
        each(4L, v[1:4])
    }

    mixed <- check(function(x, y, z) {
        a <- 0L
        b <- 0
        for (i in seq_along(x)) {
            u <- x[i] + z[i]
            a <- a + u
            b <- b + (y[i] / 2L - u)^2
        }
        list(a, b, u, i)
    })
    mixed(15L, 1:15, x, rep(c(TRUE, FALSE, FALSE), 5L))
    mixed(8L, 8:1, x, rep(TRUE, 8L))
    count <- function(x) {
        positive <- outside <- 0L
        for (i in 1L:length(x)) {
            hit <- x[i] > 0
            positive <- positive + hit
            outside <- outside + (!hit | x[i] >= 3)
        }
        list(positive, outside, hit)
    }
    check(count)(12L, as.double(-6:5))
    check(count)(13L, -6:6)
    g <- accelerate(count)
    for (v in list(c(1, 2, NA_real_, 4), c(NaN, 3, 0, -Inf), c(0, -1, 1, Inf)))
        stopifnot(same(g(v), count(v)))
    stopifnot(stats(g)["retries"] == 2, stats(g)["runs"] == 1)
    flags <- function(x) {
        any_hit <- odd <- FALSE
        all_hit <- TRUE
        for (a in x) {
            hit <- a > 0
            any_hit <- any_hit | hit
            all_hit <- all_hit & hit
            odd <- xor(odd, hit)
        }
        list(any_hit, all_hit, odd, hit)
    }
    check(flags)(12L, as.double(-6:5))
    check(flags)(9L, rep(TRUE, 9L))
    g <- accelerate(flags)
    for (v in list(c(1, NA_real_, -1, 0), c(1, 1, 1, 1)))
        stopifnot(same(g(v), flags(v)))
    stopifnot(stats(g)["retries"] == 1, stats(g)["runs"] == 1)
    extrema <- check(function(x) {
        a <- 0
        b <- -0
        for (i in seq_len(length(x))) {
            a <- min(a, x[i])
            b <- max(x[i], b)
        }
        list(a, b, i)
    })
    extrema(6L, c(0, -0, -0, 0, -0, -0))
    extrema(length(x), x)

    # Leading and trailing induction steps, pre- and post-tested exits.
    leading <- check(function(x, i, by) {
        s <- 0
        while (i < length(x)) {
            i <- i + by
            s <- s + x[i] * x[i]
        }
        list(s, i)
    })
    leading(17L, x, 1L, 2L)
    leading(34L, x, 1L, 1L)
    leading(0L, x, length(x), 1L)
    before <- check(function(x, i) {
        s <- 0
        repeat {
            if (i < 2L) break
            s <- s + x[i]
            i <- i - 2L
        }
        list(s, i)
    })
    before(16L, x, 33L)
    before(0L, x, 1L)
    after <- check(function(x, n) {
        i <- 1L
        s <- 0
        repeat {
            s <- s + x[i]
            i <- i + 1L
            if (i > n) break
        }
        list(s, i)
    })
    for (n in 0:9) after(max(1L, n), x, n)

    # Group independent outputs even without a common vector. Verify
    # every live binding after whole groups and the two- and one-column tails.
    columns <- function(m, k) {
        y <- numeric(ncol(m))
        for (j in 1L:ncol(m)) {
            s <- 0.25
            for (i in k:nrow(m)) s <- s + m[i, j]^2
            y[j] <- s
        }
        list(y, s, i, j)
    }
    g <- accelerate(columns)
    total <- 0
    for (p in c(1:10, 15:17)) {
        m <- matrix(rep(x, p), length(x), p)
        k <- 2L + p %% 2L
        stopifnot(same(g(m, k), columns(m, k)))
        total <- total + p * pairs(nrow(m) - k + 1L)
        stopifnot(stats(g)["simd_elements"] == total)
    }
    stopifnot(stats(g)["kernels"] == 1, stats(g)["retries"] == 0,
              stats(g)["jammed_by_2"] > 0, stats(g)["jammed_by_4"] > 0)
    dots <- check(function(m, x) {
        y <- numeric(ncol(m))
        for (j in 1L:ncol(m)) {
            s <- 0
            for (i in 2L:nrow(m)) s <- s + x[i] * m[i, j]
            y[j] <- s
        }
        y
    })
    s <- dots(16L * 34L, m[, 1:16], x)
    wide <- R.version$arch %in% c("aarch64", "arm64")
    stopifnot(s["jammed_by_8"] == if (wide) 2 else 0)

    # An invariant output cell holds its own seed. Distinct selectors
    # can be paired on one call and alias on the next.
    indexed <- check(function(m, out) {
        for (j in 1L:ncol(m))
            for (i in 1L:nrow(m)) out[j] <- out[j] + m[i, j]
        list(out, i, j)
    })
    s <- indexed(8L * 4L, matrix(as.double(1:32), 8L), rep(0.5, 4L))
    if (packed) stopifnot(2 * s["jammed_by_2"] + 4 * s["jammed_by_4"] == 4)

    # Replacing a double cell converts FALSE to double zero. Multiplying
    # it by -1L then gives -0. Inside one expression the product is 0L.
    stored <- check(function(x) {
        out <- 1
        for (i in seq_along(x)) {
            out[1L] <- out[1L] > x[i]
            out[1L] <- 1 / (out[1L] * -1L)
        }
        out
    })
    inline <- check(function(x) {
        out <- 1
        for (i in seq_along(x)) out[1L] <- 1 / ((out[1L] > x[i]) * -1L)
        out
    })
    saved <- check(function(x) {
        out <- 1
        for (i in seq_along(x)) {
            hit <- out[1L] > x[i]
            out[1L] <- hit
            out[1L] <- 1 / (out[1L] * -1L)
        }
        list(out, hit)
    })
    for (n in c(2L, 3L, 8L)) {
        stored(n, numeric(n))
        inline(n, numeric(n))
        saved(n, numeric(n))
    }
    # An incorrect zero sign here changes a finite result in each column.
    finite <- check(function(x, out) {
        for (j in seq_len(ncol(x)))
            for (i in seq_len(nrow(x))) {
                out[1L, j] <- out[1L, j] > x[i, j]
                out[1L, j] <- 1 * (1 / (out[1L, j] * -1L) > 0)
            }
        out
    })
    s <- finite(16L, matrix(0, 2L, 8L), matrix(1, 1L, 8L))
    if (packed) stopifnot(s["jammed_by_2"] + s["jammed_by_4"] > 0)
    # A logical result fits each storage type. Short-circuit evaluation
    # still needs the native scalar loop.
    flag <- function(x, out) {
        for (i in seq_along(x)) out[1L] <- out[1L] | (x[i] > 0)
        out
    }
    for (out in list(0, 0L, FALSE)) {
        check_flag <- check(flag)
        check_flag(2L, c(0, 0), out)
        check_flag(5L, c(-1, 0, 1, 0, -1), out)
    }
    short <- check(function(x, out) {
        for (i in seq_along(x)) out[1L] <- out[1L] || (x[i] > 0)
        out
    })
    short(0L, c(1, NA_real_), 0)

    # Grouping columns interleaves updates to independent sums.
    # A temporary may hold an intermediate or a shared input.
    grouped <- check(function(m, v) {
        out <- numeric(ncol(m))
        for (j in 1L:ncol(m)) {
            s <- 0
            for (i in 1L:nrow(m)) {
                tmp <- s + m[i, j]^2
                s <- tmp - v[i]
            }
            out[j] <- s
        }
        list(out, tmp, s)
    })
    grouped(96L, matrix(as.double(1:96), 12L), x[1:12])
    repeated <- check(function(m) {
        out <- numeric(ncol(m))
        for (j in 1L:ncol(m))
            for (i in 1L:nrow(m)) {
                out[j] <- out[j] + m[i, j]
                out[j] <- out[j] - 2
            }
        out
    })
    repeated(96L, matrix(as.double(1:96), 12L))
    cells <- check(function(m, x, k) {
        for (i in 2L:length(x)) {
            m[1L, 1L] <- m[1L, 1L] + x[i]
            m[1L, k] <- x[i] - m[1L, k]
        }
        m
    })
    for (k in c(2L, 1L, 2L))
        cells(if (k == 1L) 0L else length(x) - 1L, matrix(1:4 / 3, 2L), x, k)
    selected <- check(function(x, out, k) {
        for (i in 1L:length(x))
            out[+k[1L]] <- out[+k[1L]] + x[i]
        out
    })
    for (k in 1:2) selected(12L, x[1:12], c(0, 1), k)
    shared <- check(function(x, k) {
        for (i in length(x):k) {
            x[1L] <- x[1L] + x[i]^2
            x[i] <- x[i] + 1
        }
        x
    })
    for (k in c(2L, 1L, 2L))
        shared(if (k == 1L) 0L else 12L, as.double(1:13), k)
    # A failed term in a later column must discard all earlier stores.
    prior <- stats(g)
    for (v in list(NA_real_, NaN, Inf)) {
        bad <- m
        bad[34L, 15L] <- v
        stopifnot(same(g(bad, k), columns(bad, k)))
    }
    stopifnot(stats(g)["retries"] == 2, stats(g)["runs"] == prior["runs"] + 1,
              same(g(m, k), columns(m, k)), stats(g)["kernels"] == 1)
    integer_sum <- function(x) {
        s <- 0L
        for (i in 1L:length(x)) s <- s + x[i] * 2L
        s
    }
    g <- accelerate(integer_sum)
    for (v in list(c(1L, 2L), c(1L, NA_integer_), c(2L, 2147483647L),
                   c(1073741823L, 1L, -1L), c(-2L, 9L))) {
        stopifnot(same(suppressWarnings(g(v)), suppressWarnings(integer_sum(v))))
    }
    stopifnot(stats(g)["runs"] == 2, stats(g)["retries"] == 3)
    # A second sum consumes both ordered prefixes. The store sees the
    # original input before the next iteration. An early exit stays scalar.
    dependent <- check(function(x) {
        s <- 0
        t <- 0
        for (i in 1L:length(x)) {
            s <- s + x[i]
            t <- t + s
            x[i] <- s
        }
        list(x, s, t)
    })
    dependent(length(x), x)
    prefixes <- check(function(a, s, t, n) {
        for (i in n:1L) {
            s <- s + a[1L, i]
            t <- t - s * 2L
            a[2L, i] <- s * a[1L, i] + t
        }
        list(a, s, t, i)
    })
    for (n in 8:9)
        prefixes(n, matrix(seq_len(2L * n), 2L), 0L, 1L, n)
    flags <- check(function(x, y) {
        seen <- FALSE
        for (i in seq_along(x)) {
            seen <- seen | x[i]
            y[i] <- seen & !x[i]
        }
        list(y, seen, i)
    })
    flags(11L, rep(c(FALSE, FALSE, TRUE), length.out = 11L), logical(11L))
    # An intermediate prefix remains observable. Folding across its use
    # would instead store the value after both updates.
    intermediate <- check(function(x, y) {
        s <- 0
        for (i in seq_along(x)) {
            s <- s + x[i]
            y[i] <- s * 2
            s <- s - 3
        }
        list(y, s, i)
    })
    intermediate(0L, x, numeric(length(x)))
    early <- check(function(x) {
        s <- 0
        for (i in seq_along(x)) {
            if (x[i] < 0) break
            s <- s + x[i]
        }
        list(i, s)
    })
    early(0L, x)
    alias <- check(function(x, lag) {
        s <- 0
        for (i in 3L:length(x)) {
            s <- s + x[i - lag]
            x[i] <- x[i] * 2
        }
        list(x, i, s)
    })
    alias(0L, x, 1L)
    alias(length(x) - 2L, x, 2L)
})

# Even without a vector store, the second scalar observes every prefix.
local({
    old <- options(accelerate.numeric.mode = "relaxed", accelerate.threads = 2L)
    on.exit(options(old))
    sums <- function(x) {
        s <- 0
        t <- 0
        for (i in seq_along(x)) {
            s <- s + x[i]
            t <- t + s
        }
        c(s, t)
    }
    last <- function(x) {
        s <- 0
        for (i in length(x):1L) {
            s <- s + x[i]
            t <- s * 2
        }
        c(s, t)
    }
    for (f in list(sums, last)) {
        g <- accelerate(f)
        for (x in list(as.double(1:8), c(1e16, 1, -1e16, 1, 1), rep(1, 1048576L)))
            stopifnot(identical(g(x), f(x)))
        s <- accelerate:::loop_stats(g)[[1L]]
        stopifnot(s["workers"] == 0, s["runs"] == 3, s["retries"] == 0)
        if (R.version$arch %in% c("x86_64", "aarch64", "arm64"))
            stopifnot(s["simd_elements"] == 1048588)
    }
})

options(old_mode)
