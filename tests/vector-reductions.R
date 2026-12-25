library(accelerate)

local({
    saved <- options(accelerate.threads = 2L, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    same <- function(x, y) identical(x, y, num.eq = FALSE, single.NA = FALSE)
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    magnitude <- function(x, s) {
        for (i in seq_along(x)) s <- s + abs(x[i])
        list(s, i)
    }
    g <- accelerate(magnitude)
    x <- c(-0, -1.5, 0.25, 1e16, rep(0.5, 29L))
    stopifnot(same(g(x, -1), magnitude(x, -1)), (stats(g)["simd_elements"] > 0) == paired)
    f <- accelerate(function(x) abs(x))
    for (v in list(c(-1L, 0L, 2L), c(TRUE, FALSE), c(0, -0, -Inf, Inf), c(NA, -1, NaN)))
        stopifnot(same(f(v), abs(v)))
    masked <- local({
        abs <- function(x) x + 1
        accelerate(function(x) {
            s <- 0
            for (i in seq_along(x)) s <- s + abs(x[i])
            s
        })
    })
    stopifnot(masked(rep(-3, 17L)) == -34)

    maximum <- function(x, j, a, b) {
        for (i in a:b) if (abs(x[i]) > abs(x[j])) j <- i
        list(j, i)
    }
    peak <- accelerate(maximum)
    z <- c(1, -2, 3, rep(1, 9L), -9, 9, rep(3, 20L), -10)
    for (a in c(1L, 3L, 15L, 34L))
        for (b in c(2L, 17L, 32L, 35L))
            for (j in c(1L, 14L, 35L))
                stopifnot(same(peak(z, j, a, b), maximum(z, j, a, b)))
    stopifnot(stats(peak)["retries"] == 0, (stats(peak)["simd_elements"] > 0) == paired)
    bad <- z
    bad[8L] <- NA_real_
    stopifnot(inherits(try(peak(bad, 1L, 1L, 32L), silent = TRUE), "try-error"),
              same(peak(z, 1L, 1L, 32L), list(13L, 32L)))
    minimum <- function(x, k) {
        p <- k
        for (i in k:nrow(x)) if (x[p, k] > x[i, k]) p <- i
        list(p, i)
    }
    low <- accelerate(minimum)
    m <- unname(cbind(z, -z))
    for (k in 1:2) stopifnot(same(low(m, k), minimum(m, k)))
    stopifnot(stats(low)["retries"] == 0, (stats(low)["simd_elements"] > 0) == paired)

    # A value scan can discard a group only if no entry improves the seed.
    # Equal values keep the first sign of zero, even across a group boundary.
    largest <- function(x, a, b, best) {
        for (i in a:b) if (best < abs(x[i])) best <- abs(x[i])
        list(best, i)
    }
    smallest <- function(x, j, best) {
        for (i in seq_len(nrow(x))) if (x[i, j] < best) best <- x[i, j]
        list(best, i)
    }
    hi <- accelerate(largest)
    lo <- accelerate(smallest)
    for (ends in list(c(2L, 35L), c(1L, 32L), c(35L, 2L), c(4L, 4L))) {
        a <- ends[1L]
        b <- ends[2L]
        stopifnot(same(hi(z, a, b, 0), largest(z, a, b, 0)))
    }
    w <- cbind(c(rep(1, 7L), -0, rep(0, 11L)), rep(2, 19L))
    for (j in 1:2) stopifnot(same(lo(w, j, Inf), smallest(w, j, Inf)))
    stopifnot(same(lo(w, 2L, -0), list(-0, 19L)),
              (stats(hi)["simd_elements"] > 0) == paired,
              (stats(lo)["simd_elements"] > 0) == paired,
              inherits(try(hi(bad, 1L, 32L, Inf), silent = TRUE), "try-error"),
              same(hi(z, 1L, 32L, Inf), list(Inf, 32L)))
    # The assigned value must match the expression being compared.
    signed_peak <- function(x) {
        best <- 0
        for (i in seq_along(x)) if (abs(x[i]) > best) best <- x[i]
        best
    }
    stopifnot(same(accelerate(signed_peak)(z), signed_peak(z)))

    # Use exact sums so changes to the seed, partition ends and counter
    # are visible independently of the permitted arithmetic ordering.
    v <- rep_len(c(-3, -2, 1, 0), 2097161L)
    ref <- list(11 + sum(abs(v)), length(v))
    for (mode in c("strict", "ordered")) {
        options(accelerate.numeric.mode = mode)
        stopifnot(same(g(v, 11), ref), stats(g)["workers"] == 0)
    }
    options(accelerate.numeric.mode = "relaxed")
    # Indexed work and sums can use workers even on scalar-only hosts.
    control <- accelerate(function(x) {
        for (i in seq_along(x)) x[i] <- x[i] + 1
        x
    })
    invisible(control(v))
    parallel <- stats(control)["workers"] > 0
    stopifnot(same(g(v, 11), ref), (stats(g)["workers"] > 0) == parallel,
              stats(g)["retries"] == 0)
    square <- accelerate(function(x) {
        s <- 5
        for (v in x) s <- v^2 + s
        list(s, v)
    })
    stopifnot(same(square(v), list(5 + sum(v^2), v[length(v)])),
              (stats(square)["workers"] > 0) == parallel, stats(square)["retries"] == 0)
    signed <- accelerate(function(x) {
        s <- -0
        for (i in length(x):1L) s <- s + x[i]
        list(s, i)
    })
    stopifnot(same(signed(rep(-0, length(v))), list(-0, 1L)))
    v[100L] <- NA_real_
    stopifnot(same(g(v, 11), magnitude(v, 11)), stats(g)["retries"] == 1)
    v[100L] <- 0
    stopifnot(same(g(v, 11), ref))
    # is.nan on a double calls R even when nested inside a selector.
    select <- accelerate(function(x, v, n) {
        s <- 0
        for (i in seq_len(n)) s <- s + x[is.nan(v) + 1L]
        s
    })
    store <- accelerate(function(x, v) {
        for (i in seq_len(nrow(x))) x[i, is.nan(v) + 1L] <- x[i, is.nan(v) + 1L] + 1
        x
    })
    n <- 1048581L
    values <- c(1, 2)
    stopifnot(select(values, 1, n) == n, stats(select)["workers"] == 0,
              all(store(matrix(0, n, 2L), 1)[, 1L] == 1), stats(store)["workers"] == 0,
              stats(select)["runs"] == 1, stats(store)["runs"] == 1)
    dependent <- accelerate(function(x) {
        s <- 1
        for (i in seq_along(x)) s <- s + x[s]
        s
    })
    zeros <- numeric(length(v))
    stopifnot(dependent(zeros) == 1, stats(dependent)["workers"] == 0,
              stats(dependent)["runs"] == 1)
})

local({
    stats <- function(g) accelerate:::loop_stats(g)[[1L]]
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    # Check each traversal individually. The two largest magnitudes tie
    # in different groups, so the direction and comparison both matter.
    search <- list(
        function(x, n) {
            m <- 1L
            for (i in n:1L) if (abs(x[i]) > abs(x[m])) m <- i
            list(m, i)
        },
        function(x, n) {
            m <- 1L
            for (i in seq.int(n, 1L, by = -2L)) if (abs(x[i]) >= abs(x[m])) m <- i
            list(m, i)
        },
        function(x, n) {
            m <- 1L
            i <- 1L
            while (i <= n) {
                if (x[m] <= x[i]) m <- i
                i <- i + 1L
            }
            list(m, i)
        },
        function(x, n) {
            m <- 1L
            i <- n
            repeat {
                if (i < 1L) break
                if (x[i] < x[m]) m <- i
                i <- i - 1L
            }
            list(m, i)
        }
    )
    n <- 65L
    z <- rep_len(c(0L, 1L, -1L), n)
    z[c(7L, 47L)] <- c(-9L, 9L)
    for (f in search) {
        g <- accelerate(f)
        for (x in list(z, z > 0, as.double(z))) {
            before <- stats(g)
            stopifnot(identical(g(x, n), f(x, n)))
            delta <- stats(g) - before
            stopifnot(delta["runs"] == 1, delta["retries"] == 0,
                      (delta["simd_elements"] > 0) == packed)
            bad <- x
            bad[17L] <- NA
            stopifnot(inherits(try(g(bad, n), silent = TRUE), "try-error"),
                      identical(g(x, n), f(x, n)))
        }
    }
    row <- function(a) {
        m <- 1L
        for (i in ncol(a):1L) if (a[2L, i] <= a[2L, m]) m <- i
        m
    }
    a <- rbind(as.double(z), -as.double(z))
    g <- accelerate(row)
    stopifnot(identical(g(a), row(a)), (stats(g)["simd_elements"] > 0) == packed)
    direct <- function(x) {
        m <- 1
        for (v in x) if (v <= m) m <- v
        list(m, v)
    }
    g <- accelerate(direct)
    x <- c(0, rep(1, 14L), -0)
    stopifnot(identical(g(x), direct(x), num.eq = FALSE),
              (stats(g)["simd_elements"] > 0) == packed)
})
