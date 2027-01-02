library(accelerate)

local({
    saved <- options(accelerate.threads = 1L, accelerate.numeric.mode = "strict")
    on.exit(options(saved))
    same <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)
    stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
    native <- function(f, inputs) {
        g <- accelerate(f)
        for (x in inputs) {
            stopifnot(same(g(x), f(x)))
        }
        stopifnot(stats(g)["runs"] == length(inputs), stats(g)["retries"] == 0)
        invisible(g)
    }

    # One signature serves empty and nonempty inputs. No iteration means
    # the incoming scalar or array retains its exact R type.
    half <- function(x) {
        s <- 0L
        for (i in seq_along(x)) s <- s + x[i] / 2
        s
    }
    total <- function(x) {
        s <- 0L
        for (v in x) s <- s + v
        list(s, v)
    }
    fill <- function(x) {
        y <- integer(length(x))
        for (i in seq_along(x)) y[i] <- x[i] / 2
        y
    }
    inputs <- list(integer(), 1L, 1:17, numeric(), c(1, 2.5), 1:16, integer())
    g <- accelerate(half)
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        for (x in inputs) stopifnot(same(g(x), half(x)))
        native(total, inputs)
        native(fill, inputs)
    }
    stopifnot(stats(g)["kernels"] == 6, stats(g)["runs"] == 3 * length(inputs),
              stats(g)["retries"] == 0)
    if (R.version$arch %in% c("aarch64", "arm64", "x86_64")) {
        stopifnot(stats(g)["simd_elements"] > 0)
    }
    options(accelerate.numeric.mode = "strict")

    # The branch can skip, narrow, or widen a binding on the next iteration.
    paths <- list(integer(), 0L, 1L, 2L, 3L, c(1L, 0L, 2L), c(2L, 3L, 1L), 0:4)
    native(function(x) {
        s <- 0L
        for (i in seq_along(x)) {
            if (x[i] == 0L) next
            if (x[i] > 3L) break
            if (x[i] == 1L) s <- s + 1L
            if (x[i] == 2L) s <- s / 2
            if (x[i] == 3L) s <- FALSE
        }
        list(s, i)
    }, paths)
    native(function(x) {
        s <- FALSE
        y <- integer(length(x))
        z <- 0L
        for (i in seq_along(x)) {
            if (x[i] > 1L) s <- 1L
            z <- s + 1L
            y[i] <- s
        }
        list(s, y, z)
    }, paths)
    native(function(x) {
        s <- 0L
        t <- -1L
        i <- 0L
        while (i < length(x)) {
            i <- i + 1L
            t <- s
            s <- if (x[i] > 1L) s + x[i] / 2 else s + 1L
        }
        list(s, t, i)
    }, paths)
    native(function(x) {
        s <- 0L
        i <- 0L
        repeat {
            if (i >= length(x)) break
            i <- i + 1
            s <- s + x[i] / 2
        }
        list(s, i)
    }, paths)
    native(function(x) {
        s <- 0L
        for (i in seq.int(length(x), 1L, by = -2L)) {
            s <- s + x[i] / 2
        }
        list(s, i)
    }, list(1:9, 1:10, 1L))
    native(function(x) {
        s <- 1L
        for (i in 1L:3L) {
            for (j in seq(1L, 5L, by = s)) x[j] <- x[j] + s
            s <- s + 1
        }
        list(s, j, x)
    }, list(1:5, as.double(1:5)))

    # Indexed replacement widens the whole array, including unvisited cells.
    # A later integer store keeps that storage. The caller retains its input.
    update <- function(a, x) {
        for (i in seq_along(x)) {
            a[2L, 1L] <- 1L
            if (x[i] > 1L) a[1L, 2L] <- x[i] / 2
            a[2L, 2L] <- a[2L, 1L] + 1L
        }
        a
    }
    g <- accelerate(update)
    for (a in list(matrix(c(NA, TRUE, FALSE, FALSE), 2L),
                   matrix(c(NA_integer_, 2:4), 2L), matrix(1:6, 2L))) {
        before <- serialize(a, NULL)
        for (x in paths) stopifnot(same(g(a, x), update(a, x)))
        stopifnot(identical(serialize(a, NULL), before))
    }
    stopifnot(stats(g)["runs"] == 3 * length(paths), stats(g)["retries"] == 0)
    native(function(x) {
        a <- matrix(0L, nrow(x), ncol(x))
        for (j in seq_len(ncol(x))) {
            for (i in seq_len(nrow(x))) a[i, j] <- a[i, j] + x[i, j] / 2
        }
        a
    }, list(matrix(integer(), 0L, 2L), matrix(1:15, 3L), matrix(1:8, 4L)))
    native(function(x) {
        for (i in seq_along(x)) x[i] <- if (x[i] > 1L) -0 else 1L
        x
    }, paths)

    # Coercing a compact sequence can produce another compact sequence.
    # Summary operations must see the updated cells as well as the values
    # returned by ordinary indexing.
    replace_first <- function(x, wide) {
        for (i in 1L:1L) {
            if (wide) x[i] <- -0.5 else x[i] <- 20L
        }
        list(x, sum(x), min(x), max(x))
    }
    g <- accelerate(replace_first)
    for (x in list(1:10, 10:1, matrix(1:10, 2L))) {
        original <- sum(x)
        for (wide in c(TRUE, FALSE, TRUE)) {
            stopifnot(same(g(x, wide), replace_first(x, wide)), identical(sum(x), original))
        }
    }
    stopifnot(stats(g)["runs"] == 9, stats(g)["retries"] == 0)
    native(function(x) {
        for (i in 1L:1L) x[i] <- 0.5
        sum(x)
    }, list(1:10, 10:1))

    # A scalar or an entire mapped result takes the selected arm's type.
    native(function(x) {
        x <- x / 2
        x
    }, list(1L, 2L, 3, TRUE))
    native(function(x) {
        if (x > 0L) x / 2 else 0L
    }, list(2L, 0L, -1L, 3L))
    choose <- function(x, yes) if (yes) x / 2 else x
    g <- accelerate(choose)
    for (x in list(1:7, matrix(1:6, 2L), c(TRUE, FALSE))) {
        for (yes in c(FALSE, TRUE, FALSE)) stopifnot(same(g(x, yes), choose(x, yes)))
    }
    stopifnot(stats(g)["runs"] == 9, stats(g)["retries"] == 0)
    step <- accelerate(function(x, v) if (v > 1L) x / 2 else v)
    native(function(x) {
        s <- 1L
        for (i in seq_along(x)) s <- step(s, x[i])
        s
    }, paths)

    # Check the integer operation before division. An earlier promotion of
    # the same value makes the addition valid in a later call.
    observe <- function(f, ...) {
        warnings <- character()
        value <- withCallingHandlers(f(...), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value, warnings)
    }
    # Equal endpoints select an endpoint's own type, even with a double
    # stride. An integer item must still trigger overflow before promotion.
    for (op in c("seq", "seq.int")) {
        range <- call(op, quote(s), quote(t), by = 2)
        singleton <- eval(bquote(function(a, b, wide, add) {
            s <- a
            t <- b
            for (i in 1L:2L) {
                if (wide) s <- s + 0
                if (wide) t <- t + 0
                for (j in .(range)) v <- j + add
            }
            list(j, v)
        }))
        g <- accelerate(singleton)
        for (wide in c(FALSE, TRUE, FALSE)) {
            for (ends in list(list(1L, 1), list(1, 1L), list(-0, 0L), list(0L, -0))) {
                a <- ends[[1L]]
                b <- ends[[2L]]
                stopifnot(same(g(a, b, wide, 1L), singleton(a, b, wide, 1L)))
            }
        }
        stopifnot(stats(g)["runs"] == 12, stats(g)["retries"] == 0)
        limit <- .Machine$integer.max
        stopifnot(same(observe(g, 1L, 1L, FALSE, limit),
                       observe(singleton, 1L, 1L, FALSE, limit)),
                  stats(g)["retries"] == 1)
    }

    # Direct iteration can end with an NA in a buffer whose physical width
    # differs from its current R type. Check both narrow and promoted exits.
    last <- function(x, wide) {
        for (i in 1L:2L) {
            if (wide) x[1L] <- 1.5
            for (j in x) missing <- is.na(j)
        }
        list(j, missing, x)
    }
    g <- accelerate(last)
    for (x in list(c(1L, NA_integer_), c(TRUE, NA))) {
        for (wide in c(FALSE, TRUE, FALSE)) stopifnot(same(g(x, wide), last(x, wide)))
    }
    stopifnot(stats(g)["runs"] == 6, stats(g)["retries"] == 0)

    native(function(x) {
        y <- c(1, NA_real_)
        for (i in 1L:2L) {
            for (v in y) a <- is.na(v)
            for (v in x) b <- is.na(v)
        }
        list(v, a, b)
    }, list(c(TRUE, NA), c(1L, NA_integer_)))

    overflow <- function(s, promote) {
        y <- integer(2L)
        for (i in 1L:2L) {
            y[i] <- i / 2
            if (promote) s <- s + 0
            s <- (s + 1L) / 2
        }
        list(s, y)
    }
    g <- accelerate(overflow)
    limit <- .Machine$integer.max
    for (promote in c(TRUE, FALSE, TRUE)) {
        stopifnot(same(observe(g, limit, promote), observe(overflow, limit, promote)))
    }
    stopifnot(stats(g)["runs"] == 2, stats(g)["retries"] == 1)

    # A later pass must finish after the earlier pass has checked every
    # integer cell. Inside one loop the first widening store takes effect
    # before the next iteration, including for reads from other cells.
    passes <- function(x) {
        for (i in seq_along(x)) x[i] <- x[i] + 1L
        for (i in seq_along(x)) x[i] <- x[i] / 2
        x
    }
    distinct <- function(x) {
        y <- integer(length(x))
        for (i in seq_along(x)) y[i] <- x[i] + 1L
        for (i in seq_along(x)) x[i] <- x[i] / 2
        list(x, y)
    }
    large <- c(1L, limit)
    small <- 1:4
    for (f in list(passes, distinct)) {
        g <- accelerate(f)
        stopifnot(same(g(small), f(small)), stats(g)["runs"] == 2,
                  same(observe(g, large), observe(f, large)),
                  same(g(small), f(small)))
    }
    native(function(x) {
        for (i in seq_along(x)) {
            x[i] <- x[i] + 1L
            x[i] <- x[i] / 2
        }
        x
    }, list(small, large))

    signs <- function(x) {
        for (i in seq_along(x)) x[i] <- -x[i]
        for (i in seq_along(x)) x[i] <- x[i] / 2
        x
    }
    g <- accelerate(signs)
    x <- c(1L, 0L)
    stopifnot(same(g(x), signs(x)), stats(g)["runs"] == 2)
    x <- c(1, 0)
    stopifnot(same(g(x), signs(x)), stats(g)["runs"] == 3, stats(g)["retries"] == 0)

    # Alias and rollback after a late failed store or a missing operand.
    indirect <- function(x, at) {
        for (i in seq_along(at)) x[at[i]] <- x[i] / 2
        x
    }
    g <- accelerate(indirect)
    x <- 1:4
    for (at in list(4:1, c(1L, 2L, 6L), 1:4)) {
        stopifnot(same(g(x, at), indirect(x, at)), identical(x, 1:4))
    }
    x <- c(1L, NA_integer_, 3L)
    at <- 1:3
    stopifnot(same(g(x, at), indirect(x, at)), stats(g)["runs"] == 2,
              stats(g)["retries"] == 2)
})
