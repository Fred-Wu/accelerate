library(accelerate)
local({
    old <- options(accelerate.numeric.mode = "strict", accelerate.threads = 2L)
    on.exit(options(old))
    counters <- function(g) Reduce("+", accelerate:::loop_stats(g))
    check <- function(f, g, ..., copied = 0, skipped) {
        args <- list(...)
        original <- serialize(args, NULL)
        expected <- do.call(f, args)
        before <- counters(g)
        actual <- do.call(g, args)
        d <- counters(g) - before
        stopifnot(identical(actual, expected, num.eq = FALSE),
                  identical(args, unserialize(original)), d["runs"] >= 1,
                  d["retries"] == 0, d["copied_bytes"] == copied,
                  d["skipped_bytes"] == skipped)
    }
    # The same zero-filled local is reused with and without a read slot.
    for (rhs in list(quote(i + 0), quote(x[i] + i))) {
        local_zero <- eval(bquote(function(n) {
            x <- numeric(n)
            for (i in seq_len(n)) x[i] <- .(rhs)
            x
        }))
        check(local_zero, accelerate(local_zero), 10L, skipped = 80)
    }
    axpy <- function(x, y, a) {
        for (i in seq_along(x)) y[i] <- y[i] + a*x[i]
        list(x,y,i)
    }
    g <- accelerate(axpy)
    x <- as.double(1:101)
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode = mode)
        check(axpy, g, x, x, 2, skipped = 808)
        check(axpy, g, x[1:57], x, -2, copied = 352, skipped = 456)
        check(axpy, g, numeric(), x, 0, copied = 808, skipped = 0)
        check(axpy, g, x, x, -1, skipped = 808)
    }
    options(accelerate.numeric.mode = "strict")
    # The earlier store supplies subsequent reads even if the result is
    # also returned through another output.
    pair <- function(x, y) {
        for (i in seq_along(x)) {
            x[i] <- x[i]+1L
            y[i] <- x[i]-y[i]
        }
        list(x,y,i)
    }
    check(pair, accelerate(pair), 1:37, 1:37, skipped = 296)
    invert <- function(x) {
        for (i in seq_along(x)) x[i] <- !x[i]
        x
    }
    check(invert, accelerate(invert), rep(c(TRUE,FALSE), 21L), skipped = 168)
    rev <- function(y, low, high) {
        for (i in seq.int(high,low,by=-1L)) y[i] <- 2/y[i]
        list(y,i)
    }
    check(rev, accelerate(rev), x, 7L, 90L, copied = 136, skipped = 672)
    rect <- function(a, from, to) {
        for (j in from:to)
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] * 2
        list(a,i,j)
    }
    a <- matrix(as.double(1:391), 17L)
    g <- accelerate(rect)
    check(rect, g, a, 23L, 1L, skipped = 3128)
    check(rect, g, a, 2L, 21L, copied = 408, skipped = 2720)
    partial <- function(a,low,high) {
        for (i in high:low)
            for (j in 3L:20L) a[i,j] <- 2*a[i,j]
        list(a,i,j)
    }
    check(partial, accelerate(partial), a, 2L, 15L, copied = 1112, skipped = 2016)
    rows <- function(a) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a)))
                if (a[i,j] < 4) a[i,j] <- 0 else a[i,j] <- 1/a[i,j]
        list(a,i,j)
    }
    check(rows, accelerate(rows), a, skipped = 3128)
    # The inner computation supplies the outer store. A reduction can
    # use the original destination before its first assignment.
    for (seed in list(quote(0),quote(y[i]))) {
        reduce <- eval(bquote(function(y, x) {
            for (i in seq_along(y)) {
                s <- .(seed)
                for (j in seq_len(ncol(x))) s <- s+x[i,j]
                y[i] <- s
            }
            list(y,i,j,s)
        }))
        check(reduce, accelerate(reduce), x[1:17], a, skipped = 136)
    }
    # A packed reduction reads the borrowed cell only on its first
    # depth panel. It can still use the original cell after the fold.
    product <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- a[i,j]
            for (k in seq_len(ncol(x))) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s-a[i,j]/2
        }
        list(a,i,j,k,s)
    }
    p <- accelerate(product)
    big <- matrix(as.double(1:1600),40L)
    check(product,p,big,matrix(1,40L,517L),matrix(2,517L,40L),skipped=12800)
    if (R.version$arch %in% c("aarch64","arm64","x86_64"))
        stopifnot(counters(p)["packed_panels"] > 1)
    # Carries, conditional stores, skipped indices and opposing axes retain
    # the previous contents. The source must survive an R retry.
    carry <- function(x) {
        for (i in 2L:length(x)) x[i] <- x[i-1L]+x[i]
        x
    }
    check(carry, accelerate(carry), x, copied = 808, skipped = 0)
    some <- function(x) {
        for (i in seq_along(x)) if (x[i] > 50) x[i] <- 1
        x
    }
    check(some, accelerate(some), x, copied = 808, skipped = 0)
    cross <- function(x) {
        for (i in seq_len(nrow(x)))
            for (j in seq_len(ncol(x))) x[i,j] <- x[j,i]
        x
    }
    check(cross, accelerate(cross), a[,1:17], copied = 2312, skipped = 0)
    y <- x[1:90]
    original <- serialize(y,NULL)
    g <- accelerate(axpy)
    stopifnot(identical(g(x,y,2),axpy(x,y,2)),identical(y,unserialize(original)),
              counters(g)["retries"] > 0)
    check(axpy, g, x, x, 2, skipped = 808)
    z <- x
    accelerate(for (i in seq_along(z)) z[i] <- z[i]+1)
    stopifnot(identical(x,as.double(1:101)),identical(z,x+1))
})
