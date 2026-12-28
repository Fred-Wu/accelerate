library(accelerate)

local({
    saved <- options(accelerate.numeric.mode = "strict", accelerate.threads = 2L)
    on.exit(options(saved))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    count <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    check <- function(f, g, args, packed = TRUE, paired.loop = FALSE) {
        expected <- do.call(f, args)
        before <- count(g)
        result <- do.call(g, args)
        delta <- count(g) - before
        stopifnot(identical(result, expected, num.eq = FALSE, single.NA = FALSE),
                  delta["runs"] > 0, delta["retries"] == 0,
                  (delta["packed_panels"] > 0) == (packed && paired))
        if (paired && paired.loop) stopifnot(delta["simd_elements"] > 0)
    }
    n <- 53L
    m <- 63L
    values <- function(m, n) matrix(sin(seq_len(m * n)) / 10, m)
    x <- values(n, m)
    y <- values(n, m) + 0.5
    z <- values(n, n)
    # Prepared extents and scalars select the branch on every call.
    # Eager tests evaluate both operands. A skipped integer overflow
    # must remain skipped, even when the loop would pack otherwise.
    decision <- function(test) eval(bquote(function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0
            for (k in seq_len(ncol(x))) if (.(test))
                s <- s + x[i,k] / y[k,j] else s <- s - x[i,k] / y[k,j]
            z[i,j] <- s
        }
        list(z, i, j, k, s)
    }))
    for (test in list(quote(nrow(x) == ncol(z) & (length(z) <= length(x) | a)),
                      quote(xor(is.finite(a), abs(-a) >= 1)),
                      quote(1 / a < 0), quote(min(a, 1) < max(-a, 0)),
                      quote((a + nrow(x)) / ncol(z) >= 1))) {
        f <- decision(test)
        g <- accelerate(f)
        for (a in c(-0, 0, -2, 1, Inf)) check(f, g, list(x, t(y), z, a))
    }
    f <- decision(quote(a > 0L || a + 1L > 0L))
    check(f, accelerate(f), list(x, t(y), z, .Machine$integer.max))
    f <- decision(quote(a + 1L > 0L))
    fail <- function(g) tryCatch(suppressWarnings(g(x, t(y), z, .Machine$integer.max)),
                                 error = conditionMessage)
    stopifnot(is.character(fail(f)), identical(fail(f), fail(accelerate(f))))
    # A scalar seed or scaled old cell can look like a plain product
    # after selection, even when the original nest cannot pack it.
    for (init in list(quote(alpha), quote(0.5 * z[i,j]), quote(z[i,j] * alpha))) {
        f <- eval(bquote(function(x, y, z, alpha) {
            for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
                s <- .(init)
                for (k in seq_len(ncol(x))) s <- s + x[i,k] * y[k,j]
                z[i,j] <- s
            }
            list(z, s, i, j, k)
        }))
        g <- accelerate(f)
        for (a in c(-0, 0.75)) check(f, g, list(x, t(y), z, a))
    }
    # A runtime step of one must not surrender a packed path that also
    # handles larger steps on the same compiled signature.
    for (op in c("seq", "seq.int")) for (dot in c(FALSE, TRUE)) {
        passes <- call(op, 1L, quote(ncol(x)), by = quote(step))
        update <- if (dot) quote(s <- s + x[i,k] * y[k,j]) else
            quote(z[i,j] <- z[i,j] + x[i,k] * y[k,j])
        inner <- call("for", quote(k), passes, update)
        if (dot) inner <- bquote({s <- 0; .(inner); z[i,j] <- s})
        f <- eval(bquote(function(x, y, z, step) {
            for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) .(inner)
            list(z, i, j, k)
        }))
        g <- accelerate(f)
        for (step in c(1L, 2L, 1L)) check(f, g, list(x, t(y), z, step))
    }
    # A moving bound can meet its opposite endpoint. The original
    # suffix must publish the exact singleton index type and exit state.
    cell <- quote({
        s <- 0
        for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[k,j]
        z[i,j] <- s
    })
    triangle <- function(inner) eval(bquote(function(x, y, z, step) {
        for (j in ncol(z):1L) .(inner)
        list(z, i, j, k, s)
    }))
    for (op in c("seq", "seq.int")) for (reverse in c(FALSE, TRUE)) {
        rows <- if (reverse) call(op, quote(j), 1L, by = quote(-step)) else
            call(op, 1L, quote(j), by = quote(step))
        f <- triangle(call("for", quote(i), rows, cell))
        g <- accelerate(f)
        for (step in c(1L, 2L, 1L)) check(f, g, list(x, t(y), z, step), step == 1L)
        # A runtime double stride can change the singleton storage type.
        stopifnot(identical(f(x, t(y), z, 1), g(x, t(y), z, 1), num.eq = FALSE))
    }
    f <- triangle(bquote(for (i in seq.int(j, 1L, by = -1)) .(cell)))
    check(f, accelerate(f), list(x, t(y), z, 1L))
    for (inner in list(
        bquote({ i <- 1L; while (i <= j) { .(cell); i <- i + 1L } }),
        bquote({ i <- j; while (i <= nrow(z)) { .(cell); i <- i + 1L } }),
        bquote({ i <- nrow(z); while (i >= j) { .(cell); i <- i - 1L } }),
        bquote({ i <- 0L; repeat { if (i >= j) break; i <- i + 1L; .(cell) } }),
        bquote({ i <- 0L; while (i != j) { i <- i + 1L; .(cell) } }),
        bquote({ i <- j; repeat { .(cell); i <- i - 1L; if (i < 1L) break } })
    )) {
        f <- triangle(inner)
        check(f, accelerate(f), list(x, t(y), z, 1L))
    }
    # Independent physical rows can drive multiple sums and stores.
    # Old output reads must agree with the store orientation.
    by.row <- function(x, y, z, w, upper) {
        for (i in seq_len(nrow(z))) {
            end <- ncol(z)
            if (upper) end <- i
            for (j in seq_len(end)) {
                s <- z[i,j] * 0.5
                r <- 0
                for (k in seq_len(ncol(x))) {
                    s <- s + x[i,k] / y[j,k]
                    r <- r - y[j,k] * x[i,k]
                }
                z[i,j] <- s
                w[i,j] <- w[i,j] + r
            }
        }
        list(z, w, s, r, i, j, k)
    }
    g <- accelerate(by.row)
    for (upper in c(FALSE, TRUE)) {
        w <- values(n, n + 5L)
        check(by.row, g, list(x, values(n + 5L, m) + 1, w, w, upper))
    }
    crossing <- function(x, y, z) {
        for (i in seq_len(nrow(z))) for (j in seq_len(ncol(z))) {
            s <- z[j,i]
            for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[j,k]
            z[i,j] <- s
        }
        list(z, i, j, k, s)
    }
    check(crossing, accelerate(crossing), list(x, y, z), FALSE)
    # Positive and negative output offsets leave both margins untouched.
    # A seed in an overlapping but different window carries a dependence.
    window <- function(x, y, z, a, b, other) {
        for (j in 2L:nrow(y)) for (i in seq_len(nrow(x))) {
            if (other) s <- z[i,j-1L] else s <- z[i+1L,j-1L]
            for (k in seq_len(ncol(x))) s <- s + (a * x[i,k]) * (y[j,k] * b)
            z[i+1L,j-1L] <- s
        }
        list(z, i, j, k, s)
    }
    g <- accelerate(window)
    for (other in c(FALSE, TRUE)) {
        check(window, g, list(x, y, values(n + 2L, n), -0.7, 1.3, other), !other)
    }
    offset <- function(x, y, z, a) {
        for (i in seq_len(nrow(x))) for (j in seq_len(nrow(y))) for (k in seq_len(ncol(x)))
            z[i+1L,j+1L] <- z[i+1L,j+1L] - y[j,k] / (x[i,k] * a)
        list(z, i, j, k)
    }
    check(offset, accelerate(offset), list(x + 1, y, values(n + 2L, n + 2L), -0.5))
    # The logical origin of this output lies before its allocation.
    negative <- function(x, y, z) {
        for (j in 2L:nrow(y)) for (i in 2L:nrow(x)) for (k in seq_len(ncol(x)))
            z[i-1L,j-1L] <- z[i-1L,j-1L] + (x[i,k] - y[j,k])
        list(z, i, j, k)
    }
    v <- matrix(seq_len(n * m) %% 5L, n)
    check(negative, accelerate(negative), list(v, v + 1L, matrix(0L, n-1L, n-1L)))
    # An inactive destination can be a scalar or have a different shape.
    # The same signature selects either store on successive invocations.
    destinations <- function(x, y, z, w, first) {
        for (j in seq_len(ncol(y))) for (i in seq_len(nrow(x))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[k,j]
            if (first) z[i,j] <- s else w[i,j] <- s
        }
        list(z, w, i, j, k, s)
    }
    direct <- function(x, y, z, w, first) {
        for (j in seq_len(ncol(y))) for (i in seq_len(nrow(x))) for (k in seq_len(ncol(x)))
            if (first) z[i,j] <- z[i,j] + x[i,k] / y[k,j] else
                w[i,j] <- w[i,j] - x[i,k] / y[k,j]
        list(z, w, i, j, k)
    }
    for (f in list(destinations, direct)) {
        g <- accelerate(f)
        for (inactive in list(0, matrix(0, 1L, 2L), z)) {
            check(f, g, list(x, t(y), z, inactive, TRUE))
            check(f, g, list(x, t(y), inactive, z, FALSE))
        }
    }
    # Non-commuting operators and distinct seeds expose reordering.
    for (op in c("+", "-", "*", "/")) for (inner in c("+", "-", "*", "/")) {
        expr <- call(op, quote(s), call(inner, quote(y[k,j]), quote(x[i,k])))
        f <- eval(bquote(function(x, y, z) {
            for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
                s <- 0.75
                for (k in seq_len(ncol(x))) s <- .(expr)
                z[i,j] <- s
            }
            list(z, i, j, k, s)
        }))
        check(f, accelerate(f), list(x + 0.5, t(y + 0.25), z))
    }
    # The same cell recurrence admits six orders of the three axes.
    # Peel the actual outer iteration, including a pass or a row.
    for (order in c("ijk", "ikj", "jik", "jki", "kij", "kji")) {
        inner <- quote(z[i,j] <- z[i,j] - y[j,k] / x[i,k])
        extent <- list(i = quote(nrow(z)), j = quote(ncol(z)), k = quote(ncol(x)))
        for (axis in rev(strsplit(order, "")[[1L]]))
            inner <- call("for", as.name(axis), call("seq_len", extent[[axis]]), inner)
        f <- eval(bquote(function(x, y, z) {
            .(inner)
            list(z, i, j, k)
        }))
        check(f, accelerate(f), list(x + 0.75, y, z))
        # Whichever destination axis comes second can depend on the
        # first. Exercise both orientations on non-square storage.
        row.first <- grepl("i.*j", order)
        dim.z <- if (row.first) c(n, n + 5L) else c(n + 5L, n)
        for (narrow in c(FALSE, TRUE)) {
            inner <- if (narrow) quote(z[i,j] <- z[i,j] - (y[j,k] + x[i,k])) else
                quote(z[i,j] <- z[i,j] - y[j,k] / x[i,k])
            limits <- list(i = quote(nrow(z):1L), j = quote(ncol(z):1L), k = quote(ncol(x):1L))
            if (row.first) limits$j <- if (narrow) quote(i:ncol(z)) else quote(seq_len(i))
            else limits$i <- if (narrow) quote(j:nrow(z)) else quote(seq_len(j))
            for (axis in rev(strsplit(order, "")[[1L]]))
                inner <- call("for", as.name(axis), limits[[axis]], inner)
            f <- eval(bquote(function(x, y, z) { .(inner); list(z, i, j, k) }))
            data <- function(m, n) if (narrow) matrix(seq_len(m * n) %% 7L, m) else
                values(m, n) + 0.75
            check(f, accelerate(f), list(data(dim.z[1L], m), data(dim.z[2L], m),
                                         data(dim.z[1L], dim.z[2L])))
        }
    }
    # Descending axes peel the opposite physical end of the destination.
    reversed <- function(x, y, z, flip) {
        for (k in ncol(x):1L) for (i in nrow(z):1L)
            for (j in seq(1L, ncol(z), by = 1L))
                if (flip) z[i,j] <- z[i,j] + x[i,k] / y[j,k] else
                    z[i,j] <- z[i,j] - x[i,k] / y[j,k]
        list(z, i, j, k)
    }
    check(reversed, accelerate(reversed), list(x, y, z, TRUE))
    backward <- function(x, y, z) {
        for (j in ncol(z):1L) for (i in seq_len(nrow(z))) {
            s <- 0
            for (k in seq.int(ncol(x), 1L, by = -1L)) s <- s + x[i,k] / y[j,k]
            z[i,j] <- s
        }
        list(z, i, j, k, s)
    }
    check(backward, accelerate(backward), list(x, y, z))
    # Several reductions can share a traversal. A seed may read a private
    # output cell that is overwritten only after all reductions finish.
    series <- function(x, y, z, w) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0
            t <- 1
            u <- w[i,j]
            for (k in seq.int(ncol(x), 2L, by = -2L)) {
                s <- s + x[i,k] * y[j,k]
                t <- t - x[i,k] / y[j,k]
                u <- u + (x[i,k] + y[j,k])
            }
            z[i,j] <- s + t + u
            w[i,j] <- u - s
        }
        list(z, w, s, t, u, i, j, k)
    }
    steps <- function(x, y, z) {
        for (k in seq.int(2L, ncol(x), by = 2L)) for (i in seq.int(nrow(z), 1L, by = -2L))
            for (j in seq.int(2L, ncol(z), by = 2L)) z[i,j] <- z[i,j] + x[i,k] * y[j,k]
        list(z, i, j, k)
    }
    ints <- function(x, y, z) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0L
            for (k in seq_len(ncol(x))) s <- s + x[i,k] * y[j,k]
            z[i,j] <- s
        }
        list(z, i, j, k, s)
    }
    mapped <- function(x, y, z) {
        for (i in seq_along(x)) y[i] <- x[i] + 1
        for (i in seq_along(x)) z[i] <- y[i] * 2
        for (i in seq_along(x)) x[i] <- z[i] + y[i]
        list(x, y, z, i)
    }
    three <- function(x, y, z) {
        for (j in seq_len(ncol(z))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(z)))
                z[i,j] <- z[i,j] + x[i,k] * y[j,k] - y[i,k] * x[j,k] + x[i,k] * x[j,k]
        list(z, i, j, k)
    }
    check(series, accelerate(series), list(x, y, z, z))
    check(three, accelerate(three), list(x, y, z))
    # Visit the actual last element of each progression. Unvisited
    # neighbours and final counters expose a wrong stride or peeled axis.
    xx <- values(83L, 89L)
    yy <- xx + 1
    zz <- matrix(-0, 83L, 83L)
    g <- accelerate(steps)
    check(steps, g, list(xx, yy, zz))
    xi <- matrix(as.integer(xx * 40), 83L)
    yi <- matrix(as.integer(yy * 8), 83L)
    zi <- matrix(0L, 83L, 83L)
    check(steps, g, list(xi, yi, zi))
    check(steps, g, list(xi, yi, zz))
    g <- accelerate(ints)
    check(ints, g, list(xi, yi, zi))
    check(ints, g, list(xi, yi > 7L, zz))
    # Overflow can happen in the product or in the subsequent addition.
    observe <- function(f, x, y) {
        messages <- character()
        value <- withCallingHandlers(f(x, y, zi), warning = function(w) {
            messages <<- c(messages, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, messages)
    }
    bad <- xi
    bad[1,1] <- .Machine$integer.max
    stopifnot(identical(observe(ints, bad, yi), observe(g, bad, yi)))
    bad[1,2] <- 1L
    unit <- matrix(1L, nrow(yi), ncol(yi))
    stopifnot(identical(observe(ints, bad, unit), observe(g, bad, unit)))
    # Current-cell dependences allow several destinations to share a pass.
    g <- accelerate(mapped)
    v1 <- as.vector(x)
    v2 <- as.vector(y)
    check(mapped, g, list(v1, v2, v2), FALSE, TRUE)
    stopifnot(count(g)[["runs"]] == 1)
    # Large multi-output passes retain the individual native loops.
    large <- rep(v1, 12L)
    before <- count(g)
    check(mapped, g, list(large, large, large), FALSE, TRUE)
    stopifnot((count(g) - before)[["runs"]] == 3)
    check(mapped, g, list(v1, v2, v2), FALSE, TRUE)
    # A different subscript needs the original pass order. The incoming
    # contents of a read-modify-write buffer must remain available.
    neighbour <- function(x, y, z) {
        for (i in seq_along(x)) y[i] <- x[i] + y[i]
        for (i in seq_along(x)) z[i] <- y[length(y) - i + 1L]
        list(y, z, i)
    }
    check(neighbour, accelerate(neighbour), list(v1, v2, v2), FALSE)
    chain <- function(x, y) {
        a <- x + y
        a <- a * 2
        a <- a - y
        a + x
    }
    for (value in list(v1, x, xi)) {
        g <- accelerate(chain)
        check(chain, g, list(value, value), FALSE, TRUE)
        stopifnot(count(g)[["runs"]] == 1)
    }
    # Counted axes preserve the reset, pre/post step, exit and last index.
    # Check physical offsets on both axes of transposed and direct inputs.
    counted.product <- function(x, y, z) {
        j <- ncol(z)
        repeat {
            for (i in seq_len(nrow(z))) {
                s <- 1
                k <- nrow(y)
                while (k > 0L) {
                    s <- s - x[i+1L,k] / y[k,j]
                    k <- k - 1L
                }
                z[i,j] <- s
            }
            j <- j - 1L
            if (j <= 0L) break
        }
        list(z, i, j, k, s)
    }
    leading <- function(x, y, z) {
        for (j in seq_len(ncol(z))) {
            i <- 0L
            while (i < nrow(z)) {
                i <- i + 1L
                s <- 1
                k <- 2L
                repeat {
                    if (k > nrow(y)) break
                    s <- s - x[k-1L,i] / y[j,k-1L]
                    k <- k + 2L
                }
                z[i,j] <- s
            }
        }
        list(z, i, j, k, s)
    }
    offset <- function(x, y, z) {
        for (j in 2L:ncol(z)) for (i in 2L:nrow(z))
            for (k in 2L:nrow(y)) z[i,j] <- z[i,j] - x[k-1L,i-1L] / y[j-1L,k-1L]
        list(z, i, j, k)
    }
    guarded <- function(x, y, z, flip) {
        j <- 1L
        while (j <= ncol(z)) {
            for (i in seq_len(nrow(z))) {
                s <- 1
                for (k in seq_len(nrow(y)))
                    if (flip) s <- s + x[i+1L,k] / y[k,j] else s <- s - x[i+1L,k] / y[k,j]
                z[i,j] <- s
            }
            j <- j + 1L
        }
        list(z, i, j, k, s)
    }
    xx <- values(n + 1L, n)
    yy <- z + 1
    for (f in list(counted.product, leading, offset)) check(f, accelerate(f), list(xx, yy, z))
    g <- accelerate(guarded)
    check(guarded, g, list(xx, yy, z, TRUE))
    stopifnot(inherits(try(g(z, yy, z, TRUE), silent = TRUE), "try-error"))
    check(guarded, g, list(xx, yy, z, FALSE))
    # An earlier ordinary assignment cannot supply a scale after the
    # counted index has been reset. The checked loop must see each index.
    scale.counter <- function(a, b) {
        for (j in seq_len(ncol(b))) {
            lo <- 1L
            hi <- j - 1L
            i <- 2
            i <- 1
            while (i <= nrow(b)) {
                b[i,j] <- i * b[i,j]
                i <- i + 1
            }
            if (lo <= hi) for (k in lo:hi) if (a[k,j] != 0) {
                i <- 1
                while (i <= nrow(b)) {
                    b[i,j] <- b[i,j] + a[k,j] * b[i,k]
                    i <- i + 1
                }
            }
        }
        b
    }
    coeff <- matrix(0, n, n)
    coeff[1L,n] <- 1
    check(scale.counter, accelerate(scale.counter), list(coeff, matrix(1, n, n)), FALSE)
    saved.counter <- function(a, b) {
        i <- 0
        for (j in seq_len(ncol(b))) {
            lo <- 1L
            hi <- j - 1L
            if (lo <= hi) for (k in lo:hi) if (a[k,j] != 0) {
                i <- 2 * a[k,j]
                i <- 1
                while (i <= nrow(b)) {
                    b[i,j] <- b[i,j] + i * b[i,k]
                    i <- i + 1
                }
            }
        }
        b
    }
    coeff[1L,] <- 1
    check(saved.counter, accelerate(saved.counter), list(coeff, matrix(1, n, n)), FALSE)
    # Selecting a branch exposes a product the original nest hides.
    orient <- function(x, z, flip) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0
            for (k in seq_len(nrow(x)))
                if (flip) s <- s + x[i,k] * x[k,j] else s <- s + x[k,i] * x[k,j]
            z[i,j] <- s
        }
        list(z, i, j, k, s)
    }
    update <- function(x, z, flip) {
        for (j in seq_len(ncol(z))) for (k in seq_len(nrow(x)))
            for (i in seq_len(nrow(z)))
                if (flip) z[i,j] <- z[i,j] + x[i,k] * x[k,j] else
                    z[i,j] <- z[i,j] + x[k,i] * x[k,j]
        list(z, i, j, k)
    }
    for (f in list(orient, update)) {
        g <- accelerate(f)
        for (flip in c(FALSE, TRUE)) check(f, g, list(x[,seq_len(n)], z, flip))
    }
    # Each side of a split diagonal uses a different orientation.
    split <- function(x, y, z, a, b) {
        for (j in seq_len(ncol(z))) {
            t <- a * y[j,j]
            for (i in seq_len(nrow(z))) z[i,j] <- b * z[i,j] + t * x[i,j]
            for (k in seq_len(j - 1L)) {
                t <- a * y[j,k]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
            }
            if (j < ncol(z)) for (k in (j + 1L):ncol(z)) {
                t <- a * y[k,j]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
            }
        }
        list(z, i, j, k, t)
    }
    check(split, accelerate(split), list(x, y, z, -0.7, 0.3))
    split.edges <- function(x, y, z, a, b) {
        for (j in seq_len(ncol(z))) {
            t <- y[j,j] * a
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] * b + x[i,j] * t
            if (j > 1L) for (k in seq.int(1L, j - 1L, by = 1L)) {
                t <- a * y[j,k]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
            }
            if (j < ncol(z)) for (k in seq(j + 1L, ncol(z), by = 1L)) {
                t <- a * y[k,j]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
            }
        }
        list(z, i, j, k, t)
    }
    check(split.edges, accelerate(split.edges), list(x, y, z, -0.7, 0.3))
    # A split can swap coefficient views at the diagonal. Every other
    # property of the shared arithmetic must agree on both sides.
    split.scales <- function(x, y, z, a, b) {
        for (j in seq_len(ncol(z))) {
            t <- 1 * y[j,j]
            for (i in seq_len(nrow(z))) z[i,j] <- t * x[i,j]
            for (k in seq_len(j - 1L)) {
                t <- y[j,k]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + (t + a * x[i,k])
            }
            if (j < ncol(z)) for (k in (j + 1L):ncol(z)) {
                t <- y[k,j]
                for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + (t + b * x[i,k])
            }
        }
        z
    }
    g <- accelerate(split.scales)
    ones <- matrix(1, n, n)
    for (mode in c("ordered", "relaxed", "strict")) {
        options(accelerate.numeric.mode = mode)
        check(split.scales, g, list(ones, ones, ones, 2, 3), FALSE)
        check(split.scales, g, list(ones, ones, ones, 2, 2))
        check(split.scales, g, list(ones, ones, ones, -0, 0), FALSE)
    }
    # The grouped and small tile paths have the same ordered arithmetic.
    groups <- function(x, y, z) {
        for (j in seq_along(z)) {
            s <- 1
            for (k in seq_len(nrow(x))) s <- s / (x[k,j] + y[k,j])
            z[j] <- s
        }
        list(s, j, k, z)
    }
    tiles <- function(x, y, z) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 1
            for (k in seq_len(nrow(x))) s <- s * (y[k,j] - x[k,i])
            z[i,j] <- s
        }
        list(s, j, k, i, z)
    }
    check(groups, accelerate(groups), list(t(x), t(y), numeric(n)), FALSE, TRUE)
    check(tiles, accelerate(tiles), list(t(x), t(y), z[1:9,1:9]), FALSE, TRUE)
    # The zero guard covers two updates, including the final definitions
    # of the saved factors. Neither trailing pass nor trailing column runs.
    rank <- function(x, y, z, upper, a) {
        for (j in seq_len(ncol(z))) {
            lo <- 1L
            hi <- nrow(z)
            if (upper) hi <- j else lo <- j
            for (k in seq_len(ncol(x))) if (0 != x[j,k] || y[j,k] != 0) {
                t <- a * x[j,k]
                u <- a * y[j,k]
                for (i in lo:hi) z[i,j] <- z[i,j] + t * y[i,k] - x[i,k] * u
            }
        }
        list(z, lo, hi, i, j, k, t, u)
    }
    g <- accelerate(rank)
    x[17,23] <- y[17,23] <- 0
    x[n,] <- y[n,] <- 0
    x[,m] <- y[,m] <- 0
    z[,n] <- -0
    for (upper in c(FALSE, TRUE)) check(rank, g, list(x, y, z, upper, -0.7))
    check(rank, g, list(x[,1:2], y[,1:2], z, TRUE, -0.7), FALSE, TRUE)
    # A full set of register rows, both ends of the triangle, and two
    # depth boundaries. Reuse the kernel with a newly inactive term.
    deep <- values(41L, 275L)
    other <- 0.5 + deep
    for (upper in c(FALSE, TRUE)) {
        check(rank, g, list(deep, other, matrix(-0, 41L, 41L), upper, 0.75))
        deep[17L, 130L] <- other[17L, 130L] <- 0
    }
    # Full and partial tiles must preserve disjoint destinations and
    # independently scaled seeds across the same depth panels.
    block <- function(x, y, z, w, a) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- a * z[i,j]
            u <- w[i,j]
            for (k in seq_len(ncol(x))) {
                s <- s + x[i,k] * y[j,k]
                u <- u - y[i,k] * x[j,k]
            }
            z[i,j] <- s - a * u
            w[i,j] <- a * s + w[i,j] - u
        }
        list(z, w, i, j, k, s, u)
    }
    out <- values(41L, 39L)
    check(block, accelerate(block), list(deep, other, out, out, -0.75))
    # Cross a column panel with an incomplete row strip. Even the
    # smallest cache budget fits the two short interleaved terms.
    wide <- values(143L, 13L)
    second <- wide + 1
    plain <- function(x, y, z) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[j,k]
            z[i,j] <- s
        }
        z
    }
    direct.panel <- accelerate(plain)
    check(plain, direct.panel, list(wide, second + 1, matrix(0, 143L, 143L)))
    stopifnot(count(direct.panel)["shared_panels"] == 0)
    for (upper in c(FALSE, TRUE)) {
        before <- count(g)
        check(rank, g, list(wide, second, matrix(-0, 143L, 143L), upper, 0.5))
        stopifnot((count(g)["shared_panels"] > before["shared_panels"]) == paired)
        wide[21L, 4L] <- second[21L, 4L] <- 0
    }
    # Each chain selects its own depth offset in the shared panel.
    # Hosts with less cache pack a strip locally for each job.
    long <- values(143L, 275L)
    rect <- values(29L, 143L)
    h <- accelerate(block)
    check(block, h, list(long, long + 1, rect, rect, 0.5))
    check(block, h, list(long + 1, long, rect, rect, -0.5))
    # A long run of entirely skipped columns resumes the ordinary
    # interruptible loop. The only active pass defines the exit locals.
    zeros <- matrix(0, 129L, 513L)
    zeros[1L,2L] <- 1
    check(rank, g, list(zeros, zeros, matrix(-0,129L,129L), TRUE, 2), FALSE)
    # Separate sums have independent rounding points. The destination
    # participates both in the seed and in final arithmetic.
    two <- function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (i in seq_len(j)) {
            s <- z[i,j]
            v <- -0
            for (k in seq_len(nrow(x))) {
                s <- s + x[k,i] * y[k,j]
                v <- v + y[k,i] * x[k,j]
            }
            z[i,j] <- z[i,j] + a * s + a * v
        }
        list(z, i, j, k, s, v)
    }
    check(two, accelerate(two), list(t(x), t(y), z, 0.75))
    # The inactive arm requires a different extent on the same input.
    layout <- function(x, z, trans) {
        for (j in seq_len(ncol(z))) {
            if (trans) s <- x[1L,j] else s <- x[j,1L]
            for (i in seq_len(j)) z[i,j] <- z[i,j] + x[i,1L] * s
        }
        list(z, i, j, s)
    }
    g <- accelerate(layout)
    check(layout, g, list(x[,1L,drop = FALSE], z, FALSE), FALSE, TRUE)
    check(layout, g, list(x, z, TRUE), FALSE, TRUE)
    # A pivot can be zero before division or underflow to zero afterwards.
    pivot <- function(a, b, unit, scale) {
        for (j in seq_len(ncol(b))) {
            if (scale != 1) for (i in seq_len(nrow(b))) b[i,j] <- scale * b[i,j]
            for (k in nrow(b):1L) if (0 != b[k,j]) {
                if (!unit) b[k,j] <- b[k,j] / a[k,k]
                for (i in seq_len(k - 1L)) b[i,j] <- b[i,j] - b[k,j] * a[i,k]
            }
        }
        list(b, i, j, k)
    }
    a <- values(n, n) + diag(n)
    b <- values(n, 55L)
    b[,55L] <- -0
    b[n,1L] <- 0
    b[n,2L] <- 1e-300
    a[n,n] <- 1e300
    g <- accelerate(pivot)
    for (unit in c(TRUE, FALSE)) for (scale in c(1, -0.5))
        check(pivot, g, list(a, b, unit, scale))
    postmultiply <- function(a, b, scale) {
        for (j in seq_len(ncol(b))) {
            for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] * scale
            for (k in nrow(b):1L) if (b[k,j] != 0)
                for (i in seq_len(k - 1L)) b[i,j] <- b[i,j] - a[i,k] * b[k,j]
        }
        list(b, i, j, k)
    }
    check(postmultiply, accelerate(postmultiply), list(a, b, 0.5))
    # Pre-tested traversals skip the empty pivot edge. A trailing
    # repeat test must still perform the first store on that pivot.
    update <- quote(b[i,j] <- b[i,j] - b[k,j] * a[i,k])
    edges <- list(
        bquote(if (k > 1L) for (i in seq.int(1L, k - 1L, by = 1L)) .(update)),
        bquote(if (k > 1L) for (i in seq(1L, k - 1L, by = 1L)) .(update)),
        bquote({ i <- 1L; while (i < k) { .(update); i <- i + 1L } }),
        bquote({ i <- k + 1L; while (i <= nrow(b)) { .(update); i <- i + 1L } }),
        bquote({ i <- 1L; repeat { .(update); i <- i + 1L; if (i >= k) break } })
    )
    for (idx in seq_along(edges)) {
        f <- eval(bquote(function(a, b) {
            for (j in seq_len(ncol(b))) for (k in nrow(b):1L) if (b[k,j] != 0) {
                b[k,j] <- b[k,j] / a[k,k]
                .(edges[[idx]])
            }
            list(b, i, j, k)
        }))
        check(f, accelerate(f), list(a, b), idx != length(edges))
    }
    # A missing condition must fail even when a store overwrites its operand.
    overwrite <- function(a, b) {
        for (j in seq_len(ncol(b))) for (k in nrow(b):1L) if (b[k,j] != 0) {
            b[k,j] <- a[k,k]
            for (i in seq_len(k - 1L)) b[i,j] <- b[i,j] - b[k,j] * a[i,k]
        }
        b
    }
    bad <- b
    bad[n,1L] <- NA_real_
    original <- tryCatch(overwrite(a, bad), error = identity)
    generated <- tryCatch(accelerate(overwrite)(a, bad), error = identity)
    stopifnot(inherits(generated, "error"), identical(conditionMessage(original),
                                                        conditionMessage(generated)))
    # A skipped pivot must not require a missing diagonal column.
    b[n,] <- 0
    check(pivot, g, list(a[,-n], b, FALSE, 1), FALSE)
    # An outer pivot can have an implicitly empty coefficient loop.
    apply.column <- quote(if (a[k,j] != 0) for (i in seq_len(nrow(b)))
        b[i,j] <- b[i,j] + a[k,j] * b[i,k])
    for (edge in list(
        bquote(for (k in seq_len(j - 1L)) .(apply.column)),
        bquote({ k <- 1L; while (k < j) { .(apply.column); k <- k + 1L } }),
        bquote(if (j > 1L) for (k in seq.int(1L, j - 1L, by = 1L)) .(apply.column))
    )) {
        f <- eval(bquote(function(a, b) {
            for (j in ncol(b):1L) .(edge)
            list(b, i, j, k)
        }))
        g <- accelerate(f)
        check(f, g, list(a, t(b)), FALSE, TRUE)
        check(f, g, list(values(137L, 137L), values(129L, 137L)))
    }
    # With an outer pivot the independent dimension runs down the rows.
    columns <- function(a, b, alpha, upper) {
        n <- ncol(b)
        first <- if (upper) n else 1L
        last <- if (upper) 1L else n
        for (j in first:last) {
            lo <- 1L
            hi <- n
            if (upper) hi <- j - 1L else lo <- j + 1L
            t <- alpha
            t <- t * a[j,j]
            for (i in seq_len(nrow(b))) b[i,j] <- t * b[i,j]
            if (lo <= hi) for (k in lo:hi) if (0 != a[k,j]) {
                t <- alpha * a[k,j]
                for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] + t * b[i,k]
            }
        }
        list(b, t, i, j, k, lo, hi)
    }
    g <- accelerate(columns)
    for (upper in c(TRUE, FALSE)) for (scale in c(1, -0.5))
        check(columns, g, list(a, t(b), scale, upper))
    # Identify the coefficient by its subscripts in either factor.
    # A scalar may be saved before the row loop or applied inline.
    for (store in list(
        quote(b[i,j] <- b[i,j] + b[i,k] * t),
        quote(b[i,k] <- b[i,k] - b[i,j] * t),
        quote(b[i,k] <- b[i,k] - b[i,j] * (a[k,j] * alpha))
    )) {
        prepare <- if ("t" %in% all.vars(store)) quote(t <- a[k,j] * alpha) else quote({})
        f <- eval(bquote(function(a, b, alpha) {
            for (j in seq_len(ncol(b))) {
                t <- a[j,j] * alpha
                for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] * t
                for (k in seq_len(j - 1L)) if (a[k,j] != 0) {
                    .(prepare)
                    for (i in seq_len(nrow(b))) .(store)
                }
            }
            list(b, t, i, j, k)
        }))
        check(f, accelerate(f), list(a, t(b), -0.5))
    }
    # A promise used only to size one guarded scale must be read before
    # its caller changes the binding. Preserve a wholly skipped promise.
    extent <- function(a, b, m) {
        for (j in seq_len(ncol(b))) {
            lo <- 1L
            hi <- j - 1L
            t <- 1 * a[j,j]
            if (t != 1) for (i in seq_len(m)) b[i,j] <- t * b[i,j]
            if (lo <= hi) for (k in lo:hi) if (a[k,j] != 0)
                for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] - a[k,j] * b[i,k]
        }
        supplied <<- 777L
        m
    }
    g <- accelerate(extent)
    for (pos in c(1L, 60L, 0L)) {
        supplied <- 65L
        a1 <- matrix(1, supplied, supplied)
        if (pos > 0L) a1[pos,pos] <- 2
        expected <- extent(a1, a1, supplied)
        supplied <- 65L
        stopifnot(identical(g(a1, a1, supplied), expected))
    }
    mixed <- function(a, b, z, scale) {
        for (j in seq_len(ncol(z))) for (k in seq_len(nrow(z))) {
            u <- scale * b[k,j]
            v <- 0
            for (i in seq_len(k - 1L)) {
                z[i,j] <- z[i,j] - u * a[i,k]
                v <- v + a[i,k] * b[i,j]
            }
            z[k,j] <- u * a[k,k] + scale * v
        }
        list(z, i, j, k, u, v)
    }
    check(mixed, accelerate(mixed), list(a, b, b, 0.8))
    # A reverse sweep reads the local rows before the common suffix,
    # and publishes each diagonal before its next scatter.
    back <- function(a, b, z) {
        m <- nrow(z)
        for (j in seq_len(ncol(z))) for (k in m:1L) {
            t <- b[k,j]
            u <- z[k,j]
            if (k < m) for (i in (k + 1L):m) {
                z[i,j] <- z[i,j] + t * a[k,i]
                u <- u - a[k,i] * b[i,j]
            }
            z[k,j] <- u / a[k,k]
        }
        list(z, i, j, k, t, u)
    }
    # A solve gathers from previously completed pivots. A reverse solve
    # must consume its local dependency before the rest of that suffix.
    gather <- function(a, z, forward) {
        m <- nrow(z)
        first <- if (forward) 1L else m
        last <- if (forward) m else 1L
        for (j in seq_len(ncol(z))) for (k in first:last) {
            u <- z[k,j]
            if (forward) {
                for (i in seq_len(k-1L)) u <- u - a[i,k] * z[i,j]
            } else if (k < m) {
                for (i in (k + 1L):m) u <- u - a[i,k] * z[i,j]
            }
            z[k,j] <- u / a[k,k]
        }
        list(z, i, j, k, u)
    }
    agg <- accelerate(gather)
    reverse.sweep <- accelerate(back)
    for (rows in 52:54) {
        aa <- values(rows, rows) + diag(rows)
        bb <- values(rows, 55L)
        for (forward in c(FALSE, TRUE)) check(gather, agg, list(aa, bb, forward))
        check(back, reverse.sweep, list(aa, bb, bb))
        # Partial masks at every position, including the short final strip.
        bb[rows - 0:2, c(1L, 9L, 52L)] <- diag(3L)
        bb[, 14L] <- -0
        check(pivot, accelerate(pivot), list(aa, bb, FALSE, 1))
    }
    # The peeled column is the ordinary Cranelift reference, including
    # on hosts without FMA. Products saved in locals have already rounded.
    finish <- function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 1.0000000000000002
            for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[k,j]
            z[i,j] <- a * s + z[i,j]
        }
        z
    }
    pivot.finish <- function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (k in seq_len(nrow(z))) {
            t <- a * x[k,j]
            s <- 0
            for (i in seq_len(k - 1L)) {
                z[i,j] <- z[i,j] - t * y[i,k]
                s <- s + y[i,k] * x[i,j]
            }
            z[k,j] <- t * y[k,k] + z[k,j]
        }
        z
    }
    pivot.saved <- function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (k in seq_len(nrow(z))) {
            t <- a * x[k,j]
            for (i in seq_len(k - 1L)) z[i,j] <- z[i,j] - t * y[i,k]
            u <- t * y[k,k]
            z[k,j] <- u + z[k,j]
        }
        z
    }
    inline <- function(x, y, z, a) {
        for (j in seq_len(ncol(z))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + (x[i,k] + a * y[k,j])
        z
    }
    selected <- function(x, y, z, a, flip) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 0
            for (k in seq_len(ncol(x)))
                if (flip) s <- s + (x[i,k] + a * y[k,j]) else
                    s <- s + (x[k,i] + a * y[k,j])
            z[i,j] <- s
        }
        z
    }
    one <- matrix(1, n, n)
    epsilon <- 2^-52
    # The second inline product has priority when both can contract.
    for (term in list(quote(a * x[i,k] - y[k,j]), quote(y[k,j] - a * x[i,k]),
                      quote(a * x[i,k] - a * y[k,j]), quote(a * y[k,j] - a * x[i,k]))) {
        f <- eval(bquote(function(x, y, z, a) {
            for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + .(term)
                z[i,j] <- s
            }
            z
        }))
        g <- accelerate(f)
        args <- list(one + epsilon, one, one, 1 - epsilon)
        for (mode in c("ordered", "relaxed", "strict")) {
            options(accelerate.numeric.mode = mode)
            before <- count(g)
            result <- do.call(g, args)
            delta <- count(g) - before
            stopifnot(delta["retries"] == 0, (delta["packed_panels"] > 0) == paired,
                      all(result == result[1L,n]))
            if (mode == "strict") stopifnot(identical(result, do.call(f, args), num.eq = FALSE))
        }
    }
    for (f in list(finish, pivot.finish, pivot.saved, inline, selected)) {
        g <- accelerate(f)
        args <- if (identical(f, finish)) list(one - 1, one, -one, 1 - epsilon) else
            list(one + epsilon, diag(1 - epsilon, n), -one, 1)
        if (identical(f, inline) || identical(f, selected))
            args <- list(-one, one + epsilon, one - 1, 1 - epsilon)
        if (identical(f, selected)) args[[5L]] <- TRUE
        for (mode in c("ordered", "relaxed", "strict")) {
            options(accelerate.numeric.mode = mode)
            before <- count(g)
            result <- do.call(g, args)
            delta <- count(g) - before
            stopifnot(delta["retries"] == 0, (delta["packed_panels"] > 0) == paired,
                      all(result == result[1L,n]))
            if (mode == "strict" || identical(f, pivot.saved)) stopifnot(all(result == 0))
        }
    }
    # Guarded folds can switch back to the ordered native traversal.
    classify <- function(x, low, high) {
        small <- medium <- large <- 0
        for (i in seq_along(x)) {
            v <- abs(x[i])
            if (v > high) {
                t <- v / 1e100
                large <- large + t * t
            } else if (v < low) {
                if (large == 0) small <- small + v
            } else medium <- medium + v * v
        }
        list(small, medium, large, v, i)
    }
    g <- accelerate(classify)
    v <- sin(seq_len(101L))
    check(classify, g, list(v, 1e-10, 2), FALSE, TRUE)
    v[c(2,5,6,101)] <- c(0, 1e200, 0, -3)
    check(classify, g, list(v, 1e-10, 2), FALSE)
    check(classify, g, list(v[1:3], 1e-10, 2), FALSE)
    # Both uniform arms, reversed comparisons, shifts and narrow streams.
    either <- function(x) {
        s <- 1
        for (i in seq_along(x)) if (0 < x[i]) s <- s + x[i] else s <- s - x[i]
        list(s, i)
    }
    g <- accelerate(either)
    for (x in list(rep(1, 101L), rep(-2, 101L), rep(1L, 101L), rep(TRUE, 101L)))
        check(either, g, list(x), FALSE, TRUE)
    check(either, g, list(v), FALSE, TRUE)
    stopifnot(inherits(try(g(c(NA_integer_, rep(1L, 70L))), silent = TRUE), "try-error"))
    skip <- function(x, z) {
        for (i in seq_along(x)) {
            v <- x[i]
            if (v <= 0) next
            z[1L] <- z[1L] + v
        }
        list(z, v, i)
    }
    early <- function(x, z) {
        for (i in seq_along(x)) {
            if (x[i] <= 0) break
            z[1L] <- z[1L] + x[i]
        }
        list(z, i)
    }
    for (f in list(skip, early)) {
        g <- accelerate(f)
        check(f, g, list(c(rep(1, 100L), -1), numeric(2)), FALSE, TRUE)
        check(f, g, list(v, numeric(2)), FALSE)
    }
    shifted <- function(x) {
        s <- 0
        for (i in seq_len(nrow(x) - 1L))
            if (0 < x[i+1L,1L] && x[i+1L,1L] <= 2) s <- s + x[i+1L,1L]
        list(s, i)
    }
    check(shifted, accelerate(shifted), list(matrix(c(-1, rep(2, 101L)))), FALSE, TRUE)
    # The complement of equality must also reject NaNs on every host.
    different <- function(x, bound) {
        s <- 0
        for (i in seq_along(x)) if (x[i] != bound) s <- s + i
        list(s, i)
    }
    complement <- function(x, bound) {
        s <- 0
        for (i in seq_along(x)) if (x[i] == bound) s <- 0 else s <- s + i
        list(s, i)
    }
    for (f in list(different, complement)) {
        g <- accelerate(f)
        check(f, g, list(rep(1, 72L), 0), FALSE, TRUE)
        stopifnot(inherits(try(g(c(NaN, rep(1, 71L)), 0), silent = TRUE), "try-error"))
    }
    descending <- function(x, bound) {
        s <- -0
        for (i in length(x):1L) if (x[i] < bound) s <- s + x[i]
        list(s, i)
    }
    counted <- function(x, bound) {
        s <- 0
        i <- 1L
        while (i <= length(x)) {
            if (x[i] < bound) s <- s + x[i]
            i <- i + 1L
        }
        list(s, i)
    }
    for (f in list(descending, counted)) {
        g <- accelerate(f)
        check(f, g, list(v, Inf), FALSE, TRUE)
        check(f, g, list(v, 0.5), FALSE, TRUE)
    }
    # Missing integer or logical operands on skipped lanes are inert.
    # The condition and all unconditional temporaries still require checks.
    skipped <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) {
            if (x[i] < 0) next
            s <- s + x[i] * y[i]
        }
        s
    }
    prefix <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) {
            v <- y[i]
            if (x[i] > 0) s <- s + x[i] * v
        }
        list(v, s)
    }
    separate <- function(x, y) {
        s <- 0
        for (i in seq_along(x)) if (x[i] > 0) s <- s + y[i]
        s
    }
    gathered <- function(x, y, idx) {
        s <- 0
        for (i in seq_along(x)) if (x[i] > 0) s <- s + x[i] * y[idx[i]]
        s
    }
    columns.mask <- function(y) {
        s <- 0
        for (i in seq_len(nrow(y))) {
            v <- y[i,1L]
            if (v > 0) s <- s + v * y[i,2L]
        }
        list(s, v)
    }
    conditional <- function(x) {
        s <- 0
        for (v in x) if (v > 0) s <- s + 1
        list(s, v)
    }
    inputs <- rep(c(-2L, 1L), 64L)
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        g <- accelerate(skipped)
        h <- accelerate(separate)
        check(conditional, accelerate(conditional), list(inputs), FALSE, TRUE)
        for (ys in list(rep(c(NA_integer_, 1L), 64L), rep(c(NA, TRUE), 64L))) {
            check(skipped, g, list(inputs, ys), FALSE, TRUE)
            check(separate, h, list(inputs, ys), FALSE, TRUE)
            check(gathered, accelerate(gathered), list(inputs, rev(ys), rev(seq_along(ys))),
                  FALSE, TRUE)
            check(columns.mask, accelerate(columns.mask), list(unname(cbind(inputs, ys))), FALSE, TRUE)
            stopifnot(is.na(g(inputs, rev(ys))), is.na(h(inputs, rev(ys))))
            f <- accelerate(prefix)
            stopifnot(identical(f(rev(inputs), rev(ys)), prefix(rev(inputs), rev(ys))))
        }
    }
    options(accelerate.numeric.mode = "strict")
    bounded <- function(x, limit) {
        s <- -0
        for (i in seq_along(x))
            if (x[i] < limit && x[i] > -0.1) s <- s + x[i] * x[i]
        list(s, i)
    }
    masked <- function(x, limit) {
        s <- -0
        t <- 1
        for (i in seq_along(x)) {
            v <- abs(x[i])
            if (v < limit) {
                s <- s + v * v
                t <- t - x[i]
            }
        }
        list(s, t, v, i)
    }
    skip <- function(x, limit) {
        s <- numeric(2L)
        for (i in seq_along(x)) {
            if (x[i] <= limit) next
            s[1L] <- s[1L] + x[i]
        }
        list(s, i)
    }
    for (f in list(masked, skip, bounded)) {
        g <- accelerate(f)
        for (input in list(sin(seq_len(103L)), rep(c(-1L, 0L, 1L), 41L)))
            check(f, g, list(input, 0.7), FALSE, TRUE)
        stopifnot(inherits(try(g(c(1, 0, NA_real_, rep(1, 63L)), 0.7),
                               silent = TRUE), "try-error"))
    }
})
