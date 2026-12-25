library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

local({
    counts <- function(g) accelerate:::loop_stats(g)[[1L]]
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    paired <- function(n) if (packed) n - n %% 2L else 0
    equal <- function(a, b) identical(a, b, num.eq = FALSE)

    # Reuse one kernel across changing lengths. Even lengths have no scalar
    # tail, so the packed loop must preserve the final R counter by itself.
    linear <- function(x, scale) {
        out <- numeric(length(x))
        for (i in seq_along(x)) out[i] <- x[i] * scale + 1
        list(out, i)
    }
    g <- accelerate(linear)
    total <- 0
    # The long case keeps packed values live across two interrupt checks.
    for (n in c(1:17, 0L, 262145L)) {
        x <- as.double(seq_len(n))
        stopifnot(equal(g(x, 2), linear(x, 2)))
        total <- total + paired(n)
        stopifnot(counts(g)["simd_elements"] == total)
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == 18,
              counts(g)["retries"] == 1, counts(g)["unrolled_by_2"] == 0,
              counts(g)["unrolled_by_4"] == as.integer(packed))

    # The additional assignment limits this loop to two copies. Descending
    # stores must retain the last local with and without a scalar tail.
    backwards <- function(x, y) {
        for (i in length(x):1L) {
            z <- x[i] * 0.5
            y[i] <- y[i] - z
        }
        list(y, z, i)
    }
    g <- accelerate(backwards)
    total <- 0
    for (n in 1:17) {
        x <- seq_len(n) / 7
        stopifnot(equal(g(x, x), backwards(x, x)))
        total <- total + paired(n)
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == 17,
              counts(g)["unrolled_by_2"] == as.integer(packed),
              counts(g)["unrolled_by_4"] == 0,
              counts(g)["simd_elements"] == total)

    # The four-copy path can end with two pairs, one pair, or both.
    # A descending traversal keeps the low lane of the final pair.
    copy <- function(x, y) {
        for (i in length(x):1L) {
            z <- x[i]
            y[i] <- z
        }
        list(y, z, i)
    }
    g <- accelerate(copy)
    for (n in 1:17) {
        x <- seq_len(n) / 7
        y <- numeric(n)
        stopifnot(equal(g(x, y), copy(x, y)))
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == 17,
              counts(g)["unrolled_by_4"] == as.integer(packed),
              counts(g)["simd_elements"] == total)

    # Fail in each copy, each remaining pair and the scalar tail. No
    # stores or successful work counts may escape an unsuccessful group.
    g <- accelerate(linear)
    x <- seq_len(15L) / 7
    stopifnot(equal(g(x, 2), linear(x, 2)))
    for (j in c(1L, 4L, 5L, 8L, 9L, 12L, 14L, 15L)) {
        bad <- x
        bad[j] <- NA_real_
        stopifnot(equal(g(bad, 2), linear(bad, 2)))
    }
    stopifnot(counts(g)["runs"] == 1, counts(g)["retries"] == 8,
              counts(g)["simd_elements"] == paired(15))

    # Fully paired, odd and reverse traversals retain the last scalar local.
    # An intermediate array read sees the assignment from the same iteration.
    reverse <- function(x, y) {
        a <- numeric(length(x))
        b <- numeric(length(x))
        for (i in length(x):1L) {
            delta <- x[i] - y[i]
            a[i] <- delta ^ 2
            b[i] <- -(a[i] + x[i]) / 2
            a[i] <- a[i] + 1
        }
        list(a, b, delta, i)
    }
    g <- accelerate(reverse)
    for (n in c(6L, 7L)) {
        x <- seq(-1, 2, length.out = n)
        y <- rev(x)
        stopifnot(equal(g(x, y), reverse(x, y)))
    }
    stopifnot(counts(g)["runs"] == 2, counts(g)["simd_elements"] == 2 * paired(6),
              counts(g)["unrolled_by_2"] == 0, counts(g)["unrolled_by_4"] == 0)

    # A shift on a separate input is safe. An aliased R argument retains its
    # initial value while the destination updates its own elements in place.
    shifted <- function(x, y) {
        for (i in 2L:length(x)) y[i] <- y[i] + x[i - 1L]
        y
    }
    g <- accelerate(shifted)
    x <- c(0, -0, 3, .Machine$double.xmin, 5, 6, 7)
    snapshot <- serialize(x, NULL)
    stopifnot(equal(g(x, x), shifted(x, x)), identical(serialize(x, NULL), snapshot),
              counts(g)["runs"] == 1, counts(g)["simd_elements"] == paired(6))

    columns <- function(x) {
        y <- matrix(0, nrow(x), ncol(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) y[i, j] <- x[i, j] * 2 - 1
        }
        list(y, i, j)
    }
    g <- accelerate(columns)
    x <- matrix(seq(-1, 1, length.out = 15L), 5L, 3L)
    stopifnot(equal(g(x), columns(x)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == 3 * paired(5))

    # Row inputs are shared by adjacent columns. Reuse the kernel across
    # partial blocks, a single odd row and every possible column remainder.
    update <- function(a, x, y, n, p) {
        for (j in seq_len(p))
            for (i in seq_len(n))
                a[i, j] <- a[i, j] - x[i] * y[j]
        list(a, i, j)
    }
    g <- accelerate(update)
    total <- 0
    # Rows, columns, expected panels. Without a pivot the last case uses
    # three panels per row block.
    blocks <- attr(counts(g), "block_rows")
    streamed <- as.integer(3 * ceiling(32769 / blocks$stream))
    for (dims in list(c(1L, 4L, 1L), c(2L, 3L, 3L), c(5L, 6L, 3L), c(32769L, 9L, streamed))) {
        n <- dims[1L]
        p <- dims[2L]
        x <- rep(c(-0, 1.25, 0, -2.5), length.out = n)
        y <- seq_len(p) / 3
        a <- matrix(rep(c(0, -0, -1), length.out = (n + 1L) * (p + 1L)), n + 1L)
        before <- counts(g)["update_panels"]
        stopifnot(equal(g(a, x, y, n, p), update(a, x, y, n, p)),
                  counts(g)["update_panels"] - before == if (packed) dims[3L] else 0)
        total <- total + p * paired(n)
        stopifnot(counts(g)["simd_elements"] == total)
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == 4)

    # A late failure must discard earlier stores and preserve the caller.
    a <- matrix(1, 9L, 7L)
    x <- as.double(1:9)
    for (y in list(c(1:6, NA_real_), c(1:3, NaN, 5:7), rep(1, 6))) {
        stopifnot(equal(g(a, x, y, 9L, 7L), update(a, x, y, 9L, 7L)), all(a == 1))
    }
    stopifnot(counts(g)["retries"] == 3, counts(g)["simd_elements"] == total)

    # The last column's scalar and the input matrix survive an aliased call.
    affine <- function(a, b, x, y) {
        for (j in seq_along(y)) {
            u <- y[j] / 2
            for (i in seq_along(x)) a[i, j] <- b[i, j] * x[i] + u
        }
        list(a, b, i, j, u)
    }
    g <- accelerate(affine)
    y <- as.double(1:7)
    stopifnot(equal(g(a, a, x, y), affine(a, a, x, y)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == 7 * paired(9))

    # A column read before a write keeps its original value even when the
    # selected row is also part of the packed update or the scalar remainder.
    saved <- function(a, x, k) {
        for (j in seq_len(ncol(a))) {
            u <- a[k, j]
            a[k, j] <- u / 3
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] * u
        }
        list(a, i, j, u)
    }
    g <- accelerate(saved)
    for (k in c(1L, 9L)) {
        before <- counts(g)["update_panels"]
        stopifnot(equal(g(a, x, k), saved(a, x, k)),
                  counts(g)["update_panels"] - before == if (packed) 4 else 0)
    }
    stopifnot(counts(g)["runs"] == 2, counts(g)["simd_elements"] == 14 * paired(9))

    # Every column's validity bits must survive the following row pairs.
    # A failed panel must also discard the earlier writes to the pivot row.
    for (j in seq_len(4L)) for (i in 3:4) {
        bad <- a
        bad[i, j] <- if (i == 3L) NA_real_ else NaN
        original <- bad + 0
        before <- counts(g)
        stopifnot(equal(g(bad, x, 1L), saved(bad, x, 1L)), equal(bad, original))
        delta <- counts(g) - before
        stopifnot(delta["retries"] == 1, delta["runs"] == 0,
                  delta["simd_elements"] == 0, delta["update_panels"] == 0)
    }
    stopifnot(equal(g(a, x, 1L), saved(a, x, 1L)), counts(g)["kernels"] == 1)

    # Reading the pivot, with or without a subsequent store, requires one
    # full-height row block. Five columns use one group and one remainder.
    capture <- function(a, x, k) {
        for (j in seq_len(ncol(a))) {
            u <- a[k, j]
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] * u
        }
        list(a, i, j, u)
    }
    a <- matrix(rep(as.double(1:5), each = 32769L), 32769L)
    x <- rep(2, nrow(a))
    for (f in list(capture, saved)) {
        g <- accelerate(f)
        # A read of the final row can give the right result even if repeated.
        for (k in c(nrow(a), 1L)) {
            before <- counts(g)["update_panels"]
            stopifnot(equal(g(a, x, k), f(a, x, k)),
                      counts(g)["update_panels"] - before == if (packed) 2 else 0)
        }
        stopifnot(counts(g)["runs"] == 2, counts(g)["simd_elements"] == 10 * paired(nrow(a)))
    }

    # A repeated update preserves the order of each cell's contributions.
    # The final two terms expose reassociation and an incorrect resume value.
    accumulate <- function(a, x, y) {
        for (k in seq_len(ncol(x))) {
            for (j in seq_len(ncol(a))) {
                for (i in seq_len(nrow(a))) {
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
                }
            }
        }
        list(a, i, j, k)
    }
    g <- accelerate(accumulate)
    total <- 0
    for (n in c(511L, 512L, 513L, 1025L)) {
        a <- matrix(1, n, 7L)
        x <- matrix(rep(c(1e16, -1e16, 1), each = n + 1L), n + 1L)
        y <- matrix(rep(as.double(1:7), each = 4L), 4L)
        stopifnot(equal(g(a, x, y), accumulate(a, x, y)))
        total <- total + paired(n) * 7 * 3
        stopifnot(counts(g)["simd_elements"] == total)
    }
    y[3, 7] <- NaN
    stopifnot(equal(g(a, x, y), accumulate(a, x, y)), counts(g)["retries"] == 1,
              counts(g)["simd_elements"] == total, all(a == 1))

    # At the same short height, y[k,j] can consume all passes together.
    a <- matrix(0, 2L, 5L)
    x <- matrix(seq_len(34L) / 7, 2L)
    y <- matrix(seq_len(85L) / 11, 17L)
    before <- counts(g)["update_panels"]
    stopifnot(equal(g(a, x, y), accumulate(a, x, y)),
              counts(g)["register_columns"] == if (packed) 5 else 0,
              counts(g)["update_panels"] - before == if (packed) 5 else 0)

    # With y[k,j] both traversals use three panels. Check the register
    # path directly, including its boundary at a third row.
    for (n in 1:3) {
        a <- matrix(0, n, 3L)
        x <- matrix(seq_len(n * 17L) / 7, n)
        before <- counts(g)
        stopifnot(equal(g(a, x, y), accumulate(a, x, y)))
        delta <- counts(g) - before
        stopifnot(delta["update_panels"] == if (packed) 3 else 0,
                  delta["register_columns"] == if (packed && n <= 2L) 3 else 0)
    }

    # A panel is one column group (or one remaining column) for a row
    # block and a batch of passes. Reuse one kernel across all traversals.
    scale_add <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] * x[i, k] + y[j, k]
        list(a, i, j, k)
    }
    g <- accelerate(scale_add)
    total <- 0
    # Rows, columns, passes, expected panels.
    sizes <- list(c(1L, 3L, 17L, 3L), c(2L, 2L, 9L, 2L), c(3L, 3L, 9L, 6L),
                  c(1L, 8L, 17L, 8L), c(2L, 5L, 17L, 5L), c(3L, 7L, 9L, 8L),
                  c(128L, 5L, 16L, 4L),
                  c(129L, 5L, 17L, as.integer(2 * ceiling(129 / blocks$panel) * ceiling(17 / blocks$passes))),
                  c(512L, 3L, 9L, if (blocks$panel < 512) 27L else 3L), c(513L, 1L, 3L, 3L), c(513L, 3L, 9L, 27L),
                  c(513L, 4L, 9L, as.integer(ceiling(513 / blocks$panel) * ceiling(9 / blocks$passes))),
                  c(9L, 7L, 2L, 4L))
    for (dims in sizes) {
        n <- dims[1L]
        p <- dims[2L]
        r <- dims[3L]
        a <- matrix(seq_len(n * p) / 5, n)
        x <- matrix(seq_len(n * r) / (n * r), n)
        y <- matrix(seq_len(p * r) / 7, p)
        total <- total + if (packed && n == 1L && p <= 16L) (p - p %% 4L) * r else paired(n) * p * r
        before <- counts(g)
        stopifnot(equal(g(a, x, y), scale_add(a, x, y)), counts(g)["simd_elements"] == total)
        delta <- counts(g) - before
        stopifnot(delta["update_panels"] == if (packed) dims[4L] else 0,
                  delta["register_columns"] == if (packed && n <= 2L && p <= 16L) p else 0)
    }
    stopifnot(counts(g)["kernels"] == 1, counts(g)["runs"] == length(sizes))

    # Keep both rows live across interrupt polls. The last three passes
    # make the result sensitive to the order of the arithmetic.
    a <- matrix(0, 2L, 3L)
    x <- matrix(1, 2L, 65538L)
    y <- matrix(1, 3L, 65538L)
    y[, 65536L] <- 1e16
    y[, 65537L] <- -1e16
    before <- counts(g)["update_panels"]
    stopifnot(equal(g(a, x, y), scale_add(a, x, y)),
              counts(g)["update_panels"] - before == if (packed) 3 else 0)

    # A register can span a full column or just its leading rows. Check
    # independent strides, aliased inputs, final indices and a late retry.
    narrow <- function(a, b, x, y, u, v, n, s) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(3L))
                for (i in seq_len(n))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j] - b[i, j] * u[i] + s * v[j]
        list(a, b, i, j, k)
    }
    g <- accelerate(narrow)
    a <- matrix(seq_len(12L) / 3, 3L)
    x <- matrix(seq_len(36L) / 7, 4L)
    y <- matrix(seq_len(30L) / 9, 10L)
    u <- c(-0, 2)
    v <- c(1, -1, 0)
    for (n in 1:2)
        stopifnot(equal(g(a, a, x, y, u, v, n, 2), narrow(a, a, x, y, u, v, n, 2)),
                  counts(g)["register_columns"] == if (packed) 3 * n else 0)
    before <- counts(g)
    y[9L, 3L] <- NA_real_
    stopifnot(equal(g(a, a, x, y, u, v, 2L, 2), narrow(a, a, x, y, u, v, 2L, 2)),
              equal(a, matrix(seq_len(12L) / 3, 3L)), before["runs"] == 2,
              counts(g)["retries"] == 1, counts(g)["update_panels"] == before["update_panels"],
              counts(g)["register_columns"] == before["register_columns"])

    # Revisit a padded output across pass batches. A partial batch, odd
    # row and final column all use the same kernel as complete tiles.
    repeat_cells <- function(a, b, x, y, n, m) {
        for (k in seq_len(m))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(n))
                    a[i, j] <- a[i, j] - x[i, k] * y[k, j] + b[i, j]
        list(a, b, i, j, k)
    }
    g <- accelerate(repeat_cells)
    a <- matrix(seq_len(60L) / 11, 12L)
    m <- 2L * blocks$passes + 1L
    x <- matrix(seq_len(65L * m) / 13, 65L)
    y <- matrix(seq_len((m + 1L) * 5L) / 9, m + 1L)
    y[blocks$passes + 0:1, ] <- c(1e16, -1e16)
    for (passes in c(7L, 8L, m)) {
        before <- counts(g)
        stopifnot(equal(g(a, a, x, y, 11L, passes), repeat_cells(a, a, x, y, 11L, passes)))
        delta <- counts(g) - before
        # Holding the second matrix across passes leaves room for four
        # rows on Arm and two on x86. The final pair runs separately.
        per_batch <- if (R.version$arch %in% c("aarch64", "arm64")) 3L else 5L
        tiles <- per_batch * (if (passes < 8L) 0 else if (passes == m) 2 else 1)
        stopifnot(delta["reduction_tiles"] == if (packed) tiles else 0,
                  delta["runs"] == 1, delta["retries"] == 0)
    }
    bad <- x
    bad[10L, m - 2L] <- NA_real_
    before <- counts(g)
    stopifnot(equal(g(a, a, bad, y, 11L, m), repeat_cells(a, a, bad, y, 11L, m)),
              equal(a, matrix(seq_len(60L) / 11, 12L)), counts(g)["retries"] == 1,
              counts(g)["reduction_tiles"] == before["reduction_tiles"],
              equal(g(a, a, x, y, 11L, m), repeat_cells(a, a, x, y, 11L, m)),
              counts(g)["kernels"] == 1)

    # A short input pitch keeps every pass in one batch. Cross a column
    # block boundary with full tiles, a row pair, and scalar remainders.
    product <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a)))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j]
        a
    }
    g <- accelerate(product)
    for (n in c(13L, 10L, 9L)) {
        z <- matrix(0, n, 69L)
        lhs <- matrix(sin(seq_len(n * 513L)), n)
        rhs <- matrix(cos(seq_len(513L * 69L)), 513L)
        before <- counts(g)
        stopifnot(equal(g(z, lhs, rhs), product(z, lhs, rhs)))
        delta <- counts(g) - before
        height <- if (R.version$arch == "x86_64") 4L else 10L
        groups <- n %/% height + (n %% height) %/% 2L
        stopifnot(delta["reduction_tiles"] == if (packed) groups * 17L else 0,
                  delta["runs"] == 1, delta["retries"] == 0, counts(g)["kernels"] == 1)
    }

    # A later overwrite can erase an earlier NaN. Check each assignment.
    overwrite <- function(a, x, y) {
        for (k in seq_len(ncol(x)))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- x[i, k] * y[k, j]
        a
    }
    g <- accelerate(overwrite)
    for (n in c(2L, 11L)) {
        z <- a[seq_len(n), ]
        bad <- x
        bad[n, 2L] <- NaN
        stopifnot(equal(g(z, bad, y), overwrite(z, bad, y)))
    }
    stopifnot(counts(g)["retries"] == 2, counts(g)["reduction_tiles"] == 0)

    # A cached kernel must recheck each matrix dimension independently.
    # Transposing any operand preserves its storage type and length.
    spans <- function(a, x, y, z) {
        for (k in seq_len(9L))
            for (j in seq_len(5L))
                for (i in seq_len(3L))
                    a[i, j] <- a[i, j] + x[i, k] * y[k, j] - z[j, k]
        a
    }
    inputs <- list(matrix(1, 3L, 5L), matrix(2, 3L, 9L),
                   matrix(3, 9L, 5L), matrix(4, 5L, 9L))
    g <- accelerate(spans)
    expected <- do.call(spans, inputs)
    stopifnot(equal(do.call(g, inputs), expected))
    lanes <- paired(3) * 5 * 9
    stopifnot(counts(g)["simd_elements"] == lanes)
    failure <- function(f, args) tryCatch(do.call(f, args), error = conditionMessage)
    for (v in seq_along(inputs)) {
        bad <- inputs
        bad[[v]] <- t(bad[[v]])
        error <- failure(spans, bad)
        stopifnot(is.character(error), identical(failure(g, bad), error),
                  counts(g)["retries"] == v, counts(g)["simd_elements"] == lanes,
                  all(bad[[1L]] == 1))
    }
    stopifnot(equal(do.call(g, inputs), expected), counts(g)["kernels"] == 1,
              counts(g)["runs"] == 2)

    # Cross-column dependences and changing row limits keep source order.
    a <- matrix(seq_len(63L) / 5, 9L)
    x <- as.double(1:9)
    dependent <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, 1L] + x[i]
        a
    }
    triangle <- function(a, x) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(j)) a[i, j] <- a[i, j] + x[i]
        list(a, i, j)
    }
    for (f in list(dependent, triangle)) {
        g <- accelerate(f)
        stopifnot(equal(g(a, x), f(a, x)), counts(g)["runs"] == 1)
    }

    # The leading and trailing update forms have different exit counters.
    descending <- function(x) {
        y <- numeric(length(x))
        i <- length(x)
        while (i >= 1L) {
            y[i] <- x[i] / 2
            i <- i - 1L
        }
        list(y, i)
    }
    leading <- function(x) {
        y <- numeric(length(x))
        i <- 0
        repeat {
            i <- i + 1
            y[i] <- x[i] / 2
            if (i >= length(x)) break
        }
        list(y, i)
    }
    for (f in list(leading, descending)) {
        g <- accelerate(f)
        for (n in c(5L, 6L)) {
            x <- c(0, -0, Inf, -Inf, .Machine$double.xmin, 3)[seq_len(n)]
            stopifnot(equal(g(x), f(x)))
        }
        stopifnot(counts(g)["runs"] == 2,
                  counts(g)["simd_elements"] == paired(5) + paired(6))
    }

    # Failures in either lane or in the odd tail restore all outputs.
    ratio <- function(x) {
        y <- numeric(length(x))
        z <- numeric(length(x))
        for (i in seq_along(x)) {
            y[i] <- y[i] + 1
            z[i] <- x[i] / x[i]
            z[i] <- 2
        }
        list(y, z, i)
    }
    g <- accelerate(ratio)
    for (i in seq_len(5L)) {
        x <- rep(1, 5L)
        x[i] <- c(NA_real_, NaN, 0, Inf, 0)[i]
        stopifnot(equal(g(x), ratio(x)), counts(g)["retries"] == i,
                  counts(g)["simd_elements"] == 0)
    }

    # Prefix sums preserve order. Calls and early exits stay scalar.
    x <- as.double(1:9)
    for (f in list(
        function(x) {
            for (i in 2L:length(x)) x[i] <- x[i - 1L] + x[i]
            x
        },
        function(x) {
            s <- 0
            for (i in seq_along(x)) {
                s <- s + x[i]
                x[i] <- s
            }
            x
        }
    )) {
        g <- accelerate(f)
        stopifnot(equal(g(x), f(x)), counts(g)["runs"] == 1,
                  counts(g)["simd_elements"] == paired(length(x)))
    }
    for (f in list(
        function(x) {
            for (i in seq_along(x)) x[i] <- sqrt(x[i])
            x
        },
        function(x) {
            for (i in seq_along(x)) {
                if (x[i] > 4) break
                x[i] <- x[i] - 1
            }
            list(x, i)
        }
    )) {
        g <- accelerate(f)
        stopifnot(equal(g(x), f(x)), counts(g)["runs"] == 1,
                  counts(g)["simd_elements"] == 0)
    }
    g <- accelerate(linear)
    x <- 1:8
    stopifnot(equal(g(x, 2), linear(x, 2)), counts(g)["runs"] == 1,
              counts(g)["simd_elements"] == paired(length(x)))

    # Direct console loops share the same compiler and caller assignments.
    x <- as.double(1:8)
    y <- numeric(length(x))
    accelerate(for (i in seq_along(x)) y[i] <- x[i] * 2 + 1)
    stopifnot(equal(y, x * 2 + 1), identical(i, length(x)))
})

options(old_mode)
