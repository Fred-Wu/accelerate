library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

# A console call executes once in the caller, including writes to new names.
x <- c(2, 4, -1, 6)
y <- numeric(length(x))
old <- y
result <- withVisible(accelerate(for (i in seq_along(x)) {
    tmp <- x[i] * 2
    y[i] <- tmp + 1
}))
stopifnot(identical(result, list(value = NULL, visible = FALSE)),
          identical(old, numeric(4)), identical(y, 2 * x + 1),
          identical(i, 4L), identical(tmp, 12))

# Inspect the plan used by the same standalone evaluation path.
s <- 0
code <- accelerate:::prepare_loop(quote(for (v in x) s <- s + v), NULL, environment())
stopifnot(identical(code[[1L]], accelerate:::dispatch_loop))
eval(code, envir = environment())
stopifnot(identical(s, sum(x)), identical(v, 6),
          identical(accelerate:::stats(code[[2L]])[1:3], c(1, 1, 0)))

# Inspect the code that runs in the caller, including a plan inside an
# enclosing R loop. Each standalone expression gets its own fresh plan.
local({
    run <- function(expr) {
        probe <- function() NULL
        body(probe) <- accelerate:::prepare_loop(expr, NULL, parent.frame())
        eval(body(probe), envir = parent.frame())
        accelerate:::loop_stats(probe)[[1L]]
    }
    update <- quote(for (k in seq_len(passes))
        for (j in seq_len(ncol(a)))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[k, j])
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    # A direct loop pays for all generated paths on this invocation.
    # Keep the same arithmetic in a cached function eligible even at length two.
    index <- quote(for (i in seq_along(x)) y[i] <- x[i] * 2 + 1)
    for (n in c(2L, 32768L, 32770L)) {
        x <- seq_len(n) / 7
        y <- numeric(n)
        s <- run(index)
        stopifnot(identical(y, x * 2 + 1), i == n, s["runs"] == 1, s["retries"] == 0,
                  s["simd_elements"] == if (packed && n > 32768L) n else 0)
    }
    # The outer repetition count contributes to the work of an inner loop.
    x <- seq_len(16L) / 7
    for (times in c(1L, 2048L, 2049L)) {
        y <- numeric(16L)
        s <- run(quote(for (j in seq_len(times))
            for (i in seq_along(x)) y[i] <- x[i] * 2 + 1))
        stopifnot(identical(y, x * 2 + 1), i == 16L, j == times, s["runs"] == 1,
                  s["simd_elements"] == if (packed && times > 2048L) 16 * times else 0)
    }
    # Siblings with different lengths share the enclosing repetitions.
    y <- numeric(16L)
    u <- seq_len(32768L) / 7
    z <- numeric(length(u))
    s <- run(quote(for (j in 1L:2L) {
        for (i in seq_along(x)) y[i] <- x[i] * 2 + 1
        for (k in seq_along(u)) z[k] <- u[k] * 2 + 1
    }))
    stopifnot(identical(y, x * 2 + 1), identical(z, u * 2 + 1), s["runs"] == 1,
              s["simd_elements"] == if (packed) 65536L else 0)
    for (expr in list(quote(for (i in length(x):1L) total <- total + x[i]),
                      quote(for (i in seq.int(1L, length(x), by = 2L)) total <- total + x[i]),
                      quote(for (v in x) total <- total + v),
                      quote(while (i <= length(x)) { total <- total + x[i]; i <- i + 1L }),
                      quote(repeat { total <- total + x[i]; i <- i + 1L; if (i > length(x)) break }))) {
        total <- 0
        i <- 1L
        s <- run(expr)
        actual <- list(total, i)
        total <- 0
        i <- 1L
        eval(expr)
        stopifnot(identical(actual, list(total, i), num.eq = FALSE),
                  s["runs"] == 1, s["retries"] == 0, s["simd_elements"] == 0)
    }
    for (loop in list(quote(for (v in seq(0, 1, by = 0.125)) total <- total + v),
                      quote(for (v in seq.int(1, 0, by = -0.125)) total <- total + v))) {
        total <- 0
        s <- run(loop)
        stopifnot(total == 4.5, s["runs"] == 1, s["retries"] == 0, s["simd_elements"] == 0)
    }
    step <- 2L
    x <- rep(1, 32L)
    for (loop in list(quote(for (i in seq.int(length(x), 1L, by = -step)) total <- total + x[i]),
                      quote(for (i in seq.int(1L, +length(x), by = +step)) total <- total + x[i]))) {
        total <- 0
        s <- run(loop)
        stopifnot(total == 16, s["runs"] == 1, s["retries"] == 0, s["simd_elements"] == 0)
    }
    for (n in c(65536L, 65538L)) {
        # Iterating over values reads the same stream as indexing it.
        for (value in list(1, 1L, TRUE)) {
            x <- rep(value, n)
            for (expr in list(quote(for (v in x) total <- total + v),
                              quote(for (i in seq_along(x)) total <- total + x[i]))) {
                total <- 0
                s <- run(expr)
                stopifnot(total == n, s["runs"] == 1, s["retries"] == 0,
                          s["simd_elements"] == if (packed && n > 65536L) n else 0)
            }
            stopifnot(identical(v, value), i == n)
        }
        x <- rep(1, n)
        for (expr in list(quote(while (i < length(x)) { i <- i + 1L; total <- total + x[i] }),
                          quote(repeat { i <- i + 1L; total <- total + x[i]; if (i == length(x)) break }))) {
            i <- 0L
            total <- 0
            s <- run(expr)
            stopifnot(total == n, i == n, s["runs"] == 1, s["retries"] == 0,
                      s["simd_elements"] == if (packed && n > 65536L) n else 0)
        }
    }
    g <- accelerate(function(x, y) {
        for (i in seq_along(x)) y[i] <- x[i] * 2 + 1
        y
    })
    for (n in c(2L, 32770L, 2L)) {
        x <- seq_len(n) / 7
        y <- numeric(n)
        stopifnot(identical(g(x, y), x * 2 + 1))
    }
    s <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(s["kernels"] == 1, s["simd_elements"] == if (packed) 32774L else 0)
    # A constant counter reset belongs to each pass. A changing limit
    # must still use the general loop.
    x <- seq_len(11L) / 11
    for (loop in list(quote(for (j in 1L:8L) {
        i <- 1L
        while (i <= length(x)) { a[i, j] <- a[i, j] + x[i]; i <- i + 1L }
    }), quote(for (j in 1L:8L) {
        i <- 0L
        repeat { i <- i + 1L; a[i, j] <- a[i, j] + x[i]; if (i >= length(x)) break }
    }))) {
        a <- matrix(0, 11L, 8L)
        s <- run(loop)
        stopifnot(identical(a, matrix(x, 11L, 8L)), j == 8L, s["runs"] == 1,
                  s["simd_elements"] == 0, s["jammed_by_4"] == 0)
    }
    # Braces and unrelated setup leave a known reset in place. A
    # conditional write may change it, so keep the general traversal.
    x <- rep(1, 8L)
    flag <- TRUE
    for (inner in list(quote(while (i <= length(x)) { total <- total + x[i]; i <- i + 1L }),
                       quote(repeat { total <- total + x[i]; i <- i + 1L; if (i > length(x)) break }))) {
        for (change in c(FALSE, TRUE)) {
            reset <- if (change) quote(if (flag) i <- 3L) else quote({})
            y <- numeric(4L)
            loop <- substitute(for (j in 1L:4L) {
                { i <- 1L }
                total <- 0
                RESET
                if (flag) INNER
                y[j] <- total
            }, list(RESET = reset, INNER = inner))
            s <- run(loop)
            stopifnot(all(y == if (change) 6 else 8), i == 9L, j == 4L,
                      s["runs"] == 1, s["retries"] == 0, s["jammed_by_4"] == 0,
                      s["simd_elements"] == if (change && packed) 24L else 0)
        }
    }
    # Unit ranges and counts have the same rectangular update cost.
    for (n in c(128L, 40960L)) {
        x <- matrix(1, 11L, n)
        y <- matrix(1, 8L, n)
        for (seq in list(quote(1L:n), quote(seq.int(1L, n)), quote(seq_len(n)))) {
            a <- matrix(0, 11L, 8L)
            s <- run(substitute(for (k in SEQ) for (j in 1L:8L) for (i in 1L:11L)
                a[i, j] <- a[i, j] + x[i, k] * y[j, k], list(SEQ = seq)))
            stopifnot(all(a == n), k == n, s["runs"] == 1, s["retries"] == 0,
                      s["compact_kernels"] == as.integer(packed && n == 128L),
                      (s["update_panels"] > 0) == (packed && n > 128L))
        }
    }
    # Strided ranges have an earlier crossover. Counts keep their
    # existing budget, including when the pass loop is innermost.
    for (limit in c(8L, 9L)) {
        x <- matrix(2, 512L, limit)
        y <- matrix(3, 128L, limit)
        for (expr in list(
            quote(for (i in 1L:nrow(a)) for (k in 1L:ncol(x)) for (j in 1L:ncol(a))
                a[i, j] <- a[i, j] + x[i, k] * y[j, k]),
            quote(for (k in seq.int(1L, ncol(x))) for (i in seq_len(nrow(a))) for (j in seq_len(ncol(a)))
                a[i, j] <- a[i, j] + x[i, k] * y[j, k]),
            quote(for (i in 1L:nrow(a)) for (j in 1L:ncol(a)) for (k in 1L:ncol(x))
                a[i, j] <- a[i, j] + x[i, k] * y[j, k]),
            quote(for (k in 1L:ncol(x)) for (j in 1L:ncol(a)) for (i in 1L:nrow(a))
                a[i, j] <- a[i, j] + xt[k, i] * y[j, k])
        )) {
            a <- matrix(0, 512L, 128L)
            xt <- t(x)
            s <- run(expr)
            stopifnot(all(a == 6 * limit), s["runs"] == 1, s["retries"] == 0,
                      s["compact_kernels"] == as.integer(packed && limit == 8L),
                      (s["update_panels"] > 0) == (packed && limit == 9L))
        }
        a <- matrix(0, 512L, 128L)
        s <- run(quote(for (i in seq_len(nrow(a))) for (j in seq_len(ncol(a)))
            for (k in seq_len(ncol(x))) a[i, j] <- a[i, j] + x[i, k] * y[j, k]))
        stopifnot(all(a == 6 * limit), s["runs"] == 1, s["retries"] == 0,
                  s["compact_kernels"] == as.integer(packed))
    }
    # Rows, columns, last compact pass count on ARM64 and x86-64, then
    # panels one pass later. The tall case streams two columns per pass.
    # The last two shapes pack the entire rectangle in each batch.
    x86 <- R.version$arch == "x86_64"
    blocks <- attr(accelerate:::loop_stats(accelerate(function(x) x + 1))[[1L]], "block_rows")
    cases <- list(c(1L, 1L, 786432L, 786432L, 1L), c(2L, 1L, 524288L, 524288L, 1L),
                  c(1L, 2L, 655360L, 589824L, 2L), c(2L, 2L, 327680L, 294912L, 2L),
                  c(1L, 3L, 611669L, 393216L, 3L), c(2L, 3L, 305834L, 196608L, 3L),
                  c(2L, 4L, 262144L, 196608L, 4L), c(3L, 2L, 349525L, 262144L, 2L),
                  c(4L, 128L, 4096L, 3072L, 32L), c(8L, 2L, 262144L, 163840L, 2L),
                  c(32768L, 2L, 64L, 40L, if (x86) 82L else 130L),
                  c(32L, 1024L, 96L, 56L, as.integer(ceiling((if (x86) 57 else 97) / blocks$dense_depth))),
                  c(512L, 256L, 24L, 14L, as.integer(ceiling((if (x86) 15 else 25) / blocks$dense_depth))))
    for (dims in cases) {
        n <- dims[1L]
        p <- dims[2L]
        limit <- if (x86) dims[4L] else dims[3L]
        x <- matrix(2, n, limit + 1L)
        y <- matrix(3, limit + 1L, p)
        for (passes in c(limit, limit + 1L)) {
            a <- matrix(0, n, p)
            stats <- run(update)
            stopifnot(all(a == 6 * passes), identical(c(i, j, k), c(n, p, passes)),
                      stats["runs"] == 1, stats["retries"] == 0,
                      stats["compact_kernels"] == as.integer(packed && passes == limit),
                      stats["update_panels"] == if (packed && passes > limit) dims[5L] else 0,
                      stats["packed_panels"] == if (packed && passes > limit && n >= 32L && p >= 16L)
                          dims[5L] else 0)
        }
    }

    # Equal work can select different kernels. Use logical extents from
    # scalar inputs even when the backing matrix has more rows and columns.
    for (n in c(2L, 8L)) {
        a <- matrix(0, 9L, 4L)
        passes <- 1048576L %/% n
        x <- matrix(2, n, passes)
        y <- matrix(3, passes, 2L)
        stats <- run(quote(for (k in seq_len(passes))
            for (j in seq_len(2L))
                for (i in seq_len(n)) a[i, j] <- a[i, j] + x[i, k] * y[k, j]))
        stopifnot(all(a[seq_len(n), 1:2] == 6 * passes), all(a[-seq_len(n), ] == 0),
                  all(a[, 3:4] == 0), stats["runs"] == 1, stats["retries"] == 0,
                  stats["compact_kernels"] == as.integer(packed && n == 8L),
                  stats["register_columns"] == if (packed && n == 2L) 2 else 0)
    }

    # Both bounds yield five passes. Only the literal can be estimated
    # without evaluating the addition before the loop starts.
    x <- matrix(2, 2L, 5L)
    y <- matrix(3, 5L, 3L)
    passes <- 4L
    for (limit in list(5L, quote(passes + 1L))) {
        a <- matrix(0, 2L, 3L)
        expr <- substitute(for (k in seq_len(LIMIT))
            for (j in seq_len(ncol(a)))
                for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i, k] * y[k, j],
            list(LIMIT = limit))
        stats <- run(expr)
        stopifnot(all(a == 30), k == 5L, stats["runs"] == 1, stats["retries"] == 0,
                  stats["compact_kernels"] == as.integer(packed && is.integer(limit)),
                  stats["register_columns"] == if (packed && is.call(limit)) 3 else 0)
    }

    # A two-loop sweep counts the outer columns once. The extra row
    # crosses both the compilation cutoff and the row-block boundary.
    for (n in c(32768L, 32769L)) {
        a <- matrix(0, n, 32L)
        u <- rep(2, n)
        v <- rep(3, 32L)
        stats <- run(quote(for (j in seq_along(v))
            for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + u[i] * v[j]))
        stopifnot(all(a == 6), i == n, j == 32L, stats["runs"] == 1, stats["retries"] == 0,
                  stats["compact_kernels"] == as.integer(packed && n == 32768L),
                  stats["update_panels"] == if (packed && n == 32769L) 8 * ceiling(n / blocks$stream) else 0)
    }

    a <- matrix(0, 2L, 3L)
    passes <- 5L
    nested <- substitute(for (z in 1:2) {
        invisible(z)
        UPDATE
    }, list(UPDATE = update))
    stats <- run(nested)
    stopifnot(all(a == 60), stats["runs"] == 2, stats["kernels"] == 1,
              stats["compact_kernels"] == 0,
              stats["register_columns"] == if (packed) 6 else 0,
              stats["update_panels"] == if (packed) 6 else 0)

    a <- matrix(0, 2L, 3L)
    y[5L, 3L] <- NA_real_
    stats <- run(update)
    stopifnot(stats["retries"] == 1, stats["runs"] == 0,
              stats["compact_kernels"] == as.integer(packed), stats["register_columns"] == 0,
              all(a[, 1:2] == 30), all(is.na(a[, 3L])))

    # Capture the pivot before overwriting it. The inner loop must use
    # the saved value even when the pivot is also the final row.
    saved <- quote(for (j in seq_len(ncol(a))) {
        pivot <- a[k, j]
        a[k, j] <- pivot / 3
        for (i in seq_len(nrow(a))) a[i, j] <- a[i, j] + x[i] * pivot
    })
    for (n in c(1L, 2L, 32769L)) {
        original <- matrix(seq_len(n * 5L) / 7, n)
        for (last in c(FALSE, TRUE)) {
            k <- if (last) n else 1L
            x <- if (last) seq_len(n) / 11 else -seq_len(n) / 13
            a <- original
            eval(saved)
            expected <- a

            a <- original
            i <- j <- 0L
            pivot <- 0
            stats <- run(saved)
            stopifnot(identical(a, expected, num.eq = FALSE),
                      identical(pivot, original[k, 5L]), identical(c(i, j), c(n, 5L)),
                      stats["runs"] == 1, stats["retries"] == 0,
                      stats["compact_kernels"] == as.integer(packed),
                      stats["update_panels"] == 0)
        }
    }
})

# Setup, multiple loops, control transfers and the block value follow R rules.
block <- withVisible(accelerate({
    total <- 0
    for (j in seq_along(x)) {
        if (x[j] < 0) next
        if (x[j] > 5) break
        total <- total + x[j]
    }
    for (k in 3:1) total <- total + k
    total
}))
stopifnot(identical(block, list(value = 12, visible = TRUE)),
          identical(total, 12), identical(j, 4L), identical(k, 1L))
accelerate({
    if (TRUE) for (k in seq_along(x)) y[k] <- x[k]
})
stopifnot(identical(y, x))

# A standalone block shares the calling function's return target.
early <- function(hide) {
    accelerate(for (i in 1:3) {
        if (i == 2L) {
            if (hide) return(invisible(i))
            return(i)
        }
    })
    99L
}
guarded <- function(x) {
    accelerate({
        for (i in seq_along(x)) if (x[i] > 0) return(i)
    })
    99L
}
stopifnot(identical(withVisible(early(FALSE)), withVisible(2L)),
          identical(withVisible(early(TRUE)), withVisible(invisible(2L))),
          identical(guarded(c(0, 0, 1)), 3L), identical(guarded(c(0, 0)), 99L))

local({
    counts <- 0:4
    p <- numeric(length(counts))
    accelerate(for (i in seq_along(counts)) {
        p[i] <- stats::dpois(counts[i], 2) * choose(4, counts[i])
    })
    stopifnot(identical(p, dpois(counts, 2) * choose(4, counts)), identical(i, 5L))
})

empty <- numeric()
accelerate(for (i in seq_along(empty)) stop("unreachable"))
stopifnot(is.null(i))

# R fallback sees the original data after a native retry.
bad <- c(2, NA_real_, 3)
out <- c(1, 2, 3)
accelerate(for (i in seq_along(bad)) out[i] <- out[i] + bad[i])
stopifnot(identical(out, c(3, NA_real_, 6)), identical(i, 3L))

# Evaluate a sequence only once and keep a callback's writes on error.
calls <- 0L
sequence <- function() {
    calls <<- calls + 1L
    2:4
}
accelerate(for (i in sequence()) calls <- calls + i)
stopifnot(identical(calls, 10L))
seen <- integer()
record <- function(i) {
    seen <<- c(seen, i)
    if (i == 2L) stop("second item")
}
err <- tryCatch(accelerate(for (i in seq_along(x)) record(i)), error = conditionMessage)
stopifnot(identical(err, "second item"), identical(i, 2L), identical(seen, 1:2))

# A guarded callback must leave only the user's bindings behind on error.
seen <- integer()
err <- tryCatch(accelerate(for (i in seq_along(x)) {
    if (x[i] > 0) record(i)
}), error = conditionMessage)
stopifnot(identical(err, "second item"), identical(i, 2L), identical(seen, 1:2),
          !exists(".accelerate_cursor", inherits = FALSE))

hits <- numeric(1000)
hits[c(500, 995)] <- 1
seen <- integer()
accelerate(for (i in seq_along(hits)) if (hits[i] > 0) record(i))
stopifnot(identical(seen, c(500L, 995L)), identical(i, 1000L),
          !exists(".accelerate_cursor", inherits = FALSE))

# A local execution must not accidentally update the global workspace.
local({
    x <- c(1, 3)
    y <- numeric(2)
    accelerate(for (i in seq_along(x)) y[i] <- x[i] * 3)
    stopifnot(identical(y, c(3, 9)), identical(i, 2L))
})
stopifnot(identical(y, x))

# A function-producing expression still returns an accelerated function.
factory <- function() function(x) {
    ans <- 0
    for (v in x) ans <- ans + v
    ans
}
g <- accelerate({ factory() })
stopifnot(identical(g(x), sum(x)), accelerate:::loop_stats(g)[[1L]]["runs"] == 1)

options(old_mode)
