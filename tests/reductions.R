library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    counts <- function(g) accelerate:::loop_stats(g)[[1L]]
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    lanes <- function(n) if (packed) n else 0
    equal <- function(a, b) identical(a, b, num.eq = FALSE)

    # Splitting this sum between odd and even rows changes the answer.
    dot <- function(x, y, s) {
        for (i in seq_along(x)) s <- s + x[i] * y[i]
        list(s, i)
    }
    g <- accelerate(dot)
    x <- c(1e16, 1, -1e16, 1, -0, 2, 3)
    for (n in c(1L, 4L, 7L)) {
        a <- x[seq_len(n)]
        b <- rep(1, n)
        stopifnot(equal(g(a, b, 0), dot(a, b, 0)))
    }
    stopifnot(counts(g)["runs"] == 3, counts(g)["kernels"] == 1,
              counts(g)["simd_elements"] == lanes(10))
    # An out-of-bounds vector read yields NA in R.
    b <- c(1, 2)
    stopifnot(equal(g(x, b, 1), dot(x, b, 1)), counts(g)["retries"] == 1)

    # A complete group must preserve the final bindings of both counters
    # and the accumulator. Vary both dimensions without recompiling.
    columns <- function(x, y) {
        out <- numeric(ncol(x))
        for (k in seq_len(ncol(x))) {
            s <- 0.5
            for (i in seq_len(nrow(x))) {
                s <- s + x[i, k] * y[i]
            }
            out[k] <- s
        }
        list(out, s, i, k)
    }
    g <- accelerate(columns)
    total <- 0
    for (p in c(1L, 3L, 4L, 5L, 6L, 7L, 8L)) {
        n <- if (p == 8L) 3L else 7L
        a <- matrix(rep(x, length.out = n * p), n, p)
        b <- seq_len(n) + 0.25
        stopifnot(equal(g(a, b), columns(a, b)))
        total <- total + n * p - (p %% 4L) * (n %% 2L)
        stopifnot(counts(g)["simd_elements"] == lanes(total))
    }
    stopifnot(counts(g)["runs"] == 7, counts(g)["kernels"] == 1)

    # Both packed registers and the scalar tail must trigger a retry.
    for (k in c(1L, 2L, 3L, 4L, 5L)) {
        a <- matrix(1, 3L, 5L)
        a[3L, k] <- if (k %% 2L) NA_real_ else NaN
        stopifnot(equal(g(a, b), columns(a, b)))
    }
    stopifnot(counts(g)["retries"] == 5, counts(g)["simd_elements"] == lanes(total))

    # A failed guard in a later group must discard earlier output stores.
    a <- matrix(1, 3L, 8L)
    a[2L, 8L] <- Inf
    b <- c(1, 0, 1)
    stopifnot(equal(g(a, b), columns(a, b)), counts(g)["retries"] == 6)

    # The two inputs have different origins. Keep the R counters for the
    # output expression and the final bindings, including a scalar tail.
    shifted <- function(a, x, y, first, last, lo) {
        for (j in first:last) {
            s <- 0
            for (k in lo:8L) s <- s + x[1L + k, j - 1L] * y[k - 1L]
            v <- s / 2 + j
            a[j] <- v + a[j]
        }
        list(a, s, v, j, k)
    }
    values <- function(m, n) matrix(as.double(seq_len(m * n) %% 17L - 5L), m)
    a <- double(130L)
    m <- values(9L, 129L)
    y <- as.double(1:7)
    h <- accelerate(shifted)
    stopifnot(equal(h(a, m, y, 2L, 129L, 2L), shifted(a, m, y, 2L, 129L, 2L)),
              counts(h)["simd_elements"] == lanes(128L * 7L),
              equal(h(a, m, y, 2L, 130L, 2L), shifted(a, m, y, 2L, 130L, 2L)),
              counts(h)["retries"] == 0)
    # A short vector yields NA. A zero subscript or a short matrix can
    # raise an error. Recheck both ends on every invocation.
    retry <- function(x, weights, first = 2L, lo = 2L) {
        args <- list(a, x, weights, first, 129L, lo)
        result <- function(f) tryCatch(do.call(f, args), error = conditionMessage)
        stopifnot(equal(result(h), result(shifted)))
    }
    retry(m, y[-7L])
    retry(m[-9L, ], y)
    retry(m, y, first = 1L)
    retry(m, y, lo = 1L)
    stopifnot(counts(h)["retries"] == 4)

    # A dot tile and its remaining groups must use the same input shifts,
    # including the factor whose column is fixed by the enclosing loop.
    triangle <- function(a, x, y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(j)) {
            s <- 0
            for (i in seq_len(7L)) s <- s + x[i + 1L, k + 1L] * y[i + 2L, j + 2L]
            a[k, j] <- s
        }
        list(a, s, i, j, k)
    }
    h <- accelerate(triangle)
    args <- list(values(9L, 9L), values(8L, 10L), values(9L, 11L))
    stopifnot(equal(do.call(h, args), do.call(triangle, args)),
              counts(h)["reduction_tiles"] == lanes(1), counts(h)["retries"] == 0)

    # An odd row count distinguishes full column groups from paired rows
    # with a scalar tail. Adding only negative zeros exposes the seed sign.
    for (seed in alist(-0, -1, +1, -(-0))) {
        f <- eval(bquote(function(a, x) {
            for (j in seq_along(a)) {
                s <- .(seed)
                for (k in seq_len(nrow(x))) s <- s + x[k, j]
                a[j] <- s / 2
            }
            list(a, s, j, k)
        }))
        h <- accelerate(f)
        out <- double(128L)
        for (m in list(matrix(-0, 7L, 128L), matrix(1, 7L, 128L)))
            stopifnot(equal(h(out, m), f(out, m)))
        stopifnot(counts(h)["simd_elements"] == lanes(2L * 128L * 7L),
                  counts(h)["runs"] == 2, counts(h)["retries"] == 0)
    }

    # Products use the same ordered traversal, including signed zero.
    products <- function(x) {
        out <- numeric(ncol(x))
        for (k in seq_len(ncol(x))) {
            s <- 1
            for (i in seq_len(nrow(x))) s <- s * x[i, k]
            out[k] <- s
        }
        out
    }
    g <- accelerate(products)
    a <- matrix(rep(c(-0, -2, 3, 1e-200, 1e-200, 1e200), 5L), 3L)
    stopifnot(equal(g(a), products(a)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == lanes(28))

    # Same triangular bounds and shared column as the README's OLS loop.
    gram <- function(x) {
        n <- nrow(x)
        p <- ncol(x)
        a <- matrix(0, p, p)
        for (j in seq_len(p)) {
            for (k in seq_len(j)) {
                s <- 0
                for (i in seq_len(n)) s <- s + x[i, k] * x[i, j]
                a[k, j] <- s
            }
        }
        list(a, s, i, k, j)
    }
    a <- matrix(sin(seq_len(81L)), 9L)
    g <- accelerate(gram)
    stopifnot(equal(g(a), gram(a)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == lanes(9 * 45 - sum((1:9) %% 4)))

    # Two ways to accumulate the same rectangle. Resume a reduction tile
    # after 1,024 rows without seeding it again. Reuse both kernels as the
    # output crosses the register, tile and scalar remainder boundaries.
    dots <- function(a, x, y) {
        for (j in seq_len(ncol(y))) {
            for (i in seq_len(ncol(x))) {
                s <- 0.5
                for (k in seq_len(nrow(x))) s <- s + x[k, i] * y[k, j]
                a[i, j] <- s
            }
        }
        list(a, i, j, k)
    }
    add <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(y)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        list(a, i, j, k)
    }
    reduce <- accelerate(dots)
    update <- accelerate(add)
    compare <- function(n, p, passes, invalid = FALSE) {
        # Only the update reads its initial matrix. The first dot-product
        # block must use the literal seed even when the destination differs.
        dest <- matrix(-1, n, p)
        initial <- matrix(0.5, n, p)
        x <- matrix(seq_len(passes * n) / 11, passes)
        y <- matrix(seq_len(passes * p) / 7, passes)
        if (invalid) y[passes, p] <- NaN
        expected <- dots(dest, x, y)
        stopifnot(equal(reduce(dest, x, y), expected),
                  equal(update(initial, t(x), y), expected),
                  all(dest == -1), all(initial == 0.5))
    }
    compare(4L, 4L, 1025L)
    compare(2L, 5L, 1L)
    compare(5L, 5L, 1024L)
    compare(4L, 4L, 1025L, invalid = TRUE)
    compare(4L, 4L, 1025L)
    for (f in list(reduce, update))
        stopifnot(counts(f)["kernels"] == 1, counts(f)["runs"] == 4,
                  counts(f)["retries"] == 1)
    stopifnot(counts(update)["fixed_updates"] == lanes(2),
              counts(update)["register_columns"] == lanes(4 + 5 + 4),
              counts(reduce)["simd_elements"] == lanes(2 * 16 * 1025 + 25 * 1024))

    # A different row count per column prevents grouping.
    triangular <- function(x) {
        out <- numeric(ncol(x))
        for (k in seq_len(ncol(x))) {
            s <- 0
            for (i in seq_len(k)) s <- s + x[i, k] ^ 2
            out[k] <- s
        }
        out
    }
    g <- accelerate(triangular)
    stopifnot(equal(g(a), triangular(a)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == lanes(40))

    # Each result changes a column read by the next iteration.
    updates <- function(x) {
        for (j in seq_len(1L)) {
            for (k in seq_len(ncol(x))) {
                s <- 1
                for (i in seq_len(nrow(x))) s <- s + x[i, k] * x[i, j]
                x[k, j] <- s
            }
        }
        x
    }
    g <- accelerate(updates)
    stopifnot(equal(g(a), updates(a)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == lanes(72))

    # A short dot-product tile and a long column reduction can share an
    # outer loop. Only the traversal that earns back compilation packs.
    for (n in c(4L, 16384L)) {
        x <- matrix(1, n, 8L)
        y <- matrix(1, 16388L - n, 8L)
        out <- matrix(0, 8L, 8L)
        z <- numeric(8L)
        probe <- function() NULL
        body(probe) <- accelerate:::prepare_loop(quote(for (j in seq_len(ncol(x))) {
            for (k in seq_len(ncol(x))) {
                s <- 0
                for (i in seq_len(nrow(x))) s <- s + x[i, k] * x[i, j]
                out[k, j] <- s
            }
            t <- -1
            for (r in seq_len(nrow(y))) t <- t + y[r, j]
            z[j] <- t
        }), NULL, environment())
        eval(body(probe), envir = environment())
        stats <- accelerate:::loop_stats(probe)[[1L]]
        rows <- attr(stats, "block_rows")$dots
        stopifnot(rows %in% 2^(8:11), all(out == n), all(z == nrow(y) - 1), stats["runs"] == 1,
                  stats["retries"] == 0, stats["reduction_tiles"] == lanes(if (n == 4L) 0 else 4 * ceiling(n / rows)),
                  stats["simd_elements"] == lanes(if (n == 4L) 131072 else 1048576))
    }
})

options(old_mode)
