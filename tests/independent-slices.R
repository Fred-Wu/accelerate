library(accelerate)
local({
    old <- options(accelerate.numeric.mode="relaxed", accelerate.threads=2L)
    on.exit(options(old))
    stats <- function(g) Reduce("+",accelerate:::loop_stats(g))
    n <- 1048576L
    scale <- accelerate(function(x) {
        for (i in seq_along(x)) x[i] <- x[i]*2
        x
    })
    run <- function(n) {
        x <- rep(1,n)
        before <- stats(scale)
        stopifnot(identical(scale(x), rep(2,n)))
        (stats(scale) - before)[["workers"]] > 0
    }
    parallel <- run(n+2L)
    stopifnot(!run(n-1L), run(n)==parallel, run(n+1L)==parallel)
    dot <- accelerate(function(x,y) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]*y[i]
        list(s,i)
    })
    x <- rep(1,n)
    stopifnot(identical(dot(x,x), list(as.double(n), n)), (stats(dot)["workers"]>0)==parallel)

    # Recheck the input buffers on each call. A cheap reduction over
    # distinct streams needs more work than one reading the same buffer.
    reduce <- function(g,a,b,expected,workers) {
        force(a)
        force(b)
        before <- stats(g)
        value <- g(a,b)
        d <- stats(g)-before
        stopifnot(identical(value,expected), d["runs"] == 1, d["retries"] == 0,
                  (d["workers"] > 0) == workers)
    }
    y <- rep(2,n)
    reduce(dot,x,y,list(2*n,n),FALSE)
    reduce(dot,x,x,list(as.double(n),n),parallel)
    for (len in c(2L*n-1L,2L*n,2L*n+1L))
        reduce(dot,rep(1,len),rep(2,len),list(2*len,len),parallel && len >= 2L*n)
    stopifnot(stats(dot)["kernels"] == 1)
    difference <- accelerate(function(a,b) {
        s <- 3
        for (i in nrow(a):1L) s <- s - (a[i,1L] - b[i])
        list(s,i)
    })
    reduce(difference,matrix(2,n,1L),rep(1L,n),list(3-n,1L),FALSE)
    divide <- accelerate(function(a,b) {
        s <- 0
        for (i in seq_along(a)) s <- s + a[i]/b[i]
        s
    })
    reduce(divide,x,y,n/2,parallel)
    y[n] <- NA_real_
    stopifnot(is.na(dot(x,y)[[1L]]),stats(dot)["retries"] == 1)
    y[n] <- 2
    reduce(dot,x,y,list(2*n,n),FALSE)

    # Changing the placement of the same partial sums cannot change the
    # result, even when cancellation makes their grouping observable.
    cancel <- accelerate(function(x,y) {
        s <- 0
        for (i in seq_along(x)) s <- s + (x[i] + y[i])
        s
    })
    v <- numeric(n)
    v[c(1L,n%/%2L+1L,n%/%2L+9L)] <- c(1e16,-1e16,1)
    copy <- v + 0
    stopifnot(identical(v,copy))
    expected <- cancel(v,v)
    reduce(cancel,v,copy,expected,FALSE)
    reduce(cancel,v,v,expected,parallel)
    options(accelerate.numeric.mode="strict")
    stopifnot(identical(cancel(v,v),2),identical(cancel(v,copy),2))
    options(accelerate.numeric.mode="relaxed")

    check <- function(f,g,...,workers=parallel) {
        args <- list(...)
        expected <- do.call(f,args)
        before <- stats(g)
        actual <- do.call(g,args)
        d <- stats(g) - before
        stopifnot(identical(expected,actual,num.eq=FALSE), d["runs"] >= 1,
                  d["retries"] == 0, (d["workers"] > 0) == workers)
    }
    # A dependence inside each column is legal. The last job skips all
    # assignments to v and the inner counter, preserving the earlier job.
    columns <- function(a,b,stop) {
        v <- -2
        for (j in seq_len(ncol(a))) {
            if (j <= stop) {
                v <- b[j]
                for (i in 2L:nrow(a)) a[i,j] <- a[i-1L,j]+v
            }
        }
        list(a,i,j,v)
    }
    g <- accelerate(columns)
    a <- matrix(1,1024L,640L)
    b <- as.double(seq_len(ncol(a)))
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode=mode,accelerate.threads=1L)
        check(columns,g,a,b,130L,workers=FALSE)
        options(accelerate.threads=2L)
        check(columns,g,a,b,130L)
        check(columns,g,a,b,640L)
        check(columns,g,a[1:7,],b,6L,workers=FALSE)
    }
    # Reverse sequences and independent rows with a private accumulator.
    rows <- function(a) {
        for (i in nrow(a):1L) {
            s <- 0
            for (j in seq_len(ncol(a))) {
                s <- s+a[i,j]
                a[i,j] <- s
            }
        }
        list(a,i,j,s)
    }
    check(rows,accelerate(rows),t(a))
    # A conditional read of another column, or a scalar carried between
    # columns, invalidates the partition even if most updates are local.
    overlap <- function(x) {
        for (j in 2L:ncol(x))
            for (i in seq_len(nrow(x))) x[i,j] <- x[i,j-1L]+1
        x
    }
    check(overlap,accelerate(overlap),a,workers=FALSE)
    carry <- function(x) {
        t <- 0
        for (j in seq_len(ncol(x))) {
            if (j < 2L) t <- j+0
            for (i in seq_len(nrow(x))) {
                t <- t+x[i,j]
                x[i,j] <- t
            }
        }
        list(x,t)
    }
    check(carry,accelerate(carry),a,workers=FALSE)
    # A destination selector that calls R must remain on its thread.
    selector <- function(a,n,v) {
        for (j in seq_len(ncol(a)))
            for (i in seq_len(n)) a[1L+is.nan(v),j] <- i+0
        a
    }
    small <- matrix(1,2L,256L)
    check(selector,accelerate(selector),small,2300L,2,workers=FALSE)
    # Price signed bounds from the current definition of m.
    for (limit in list(quote(+m),quote(-(-m)))) {
        signed <- eval(bquote(function(a,n) {
            m <- 1L
            for (j in seq_len(ncol(a))) {
                m <- n
                for (i in seq_len(.(limit))) a[1L,j] <- i+0
            }
            list(a,i,j,m)
        }))
        run_signed <- accelerate(signed)
        check(signed,run_signed,small,5L,workers=FALSE)
        check(signed,run_signed,small,2300L)
    }
    # A wide envelope can represent only two visits per slice. Short
    # sequences stay local even at a large stride or a moving origin.
    for (span in list(quote(seq.int(1L,4000001L,by=4000000L)),
                      quote(seq.int(4000001L,1L,by=-4000000L)),
                      quote(j:(j+1L)),quote((j+1L):j))) {
        short <- eval(bquote(function(x) {
            for (j in seq_along(x))
                for (i in .(span)) x[j] <- x[j]+1
            list(x,i,j)
        }))
        check(short,accelerate(short),numeric(4096L),workers=FALSE)
    }
    # Unreachable work does not justify a worker. A data-dependent
    # branch can still use at most one helper across all batches.
    skipped <- function(x,n,stop) {
        for (j in seq_along(x))
            if (j <= stop)
                for (i in seq_len(n)) x[j] <- (x[j]+1)/2
        x
    }
    few <- accelerate(skipped)
    check(skipped,few,numeric(4000),3000000L,0L,workers=FALSE)
    check(skipped,few,numeric(12),100000L,12L)
    stopifnot(stats(few)["workers"] <= 1)
    # Sparse work at both ends exercises the switch back to one caller.
    # Preserve earlier assignments through the idle middle of the range.
    sparse <- function(x,n) {
        for (j in seq_along(x)) {
            if (j==1L | j==length(x))
                for (i in seq_len(n)) x[j] <- (x[j]+1)/2
            if (j==1L) first <- j
        }
        list(x,i,j,first)
    }
    check(sparse,accelerate(sparse),numeric(10000L),500000L)
    # Empty inner loops still bind their counters. Unreachable work in
    # deeper loops must not generate thousands of batches on the caller.
    empty <- function(x,m,n) {
        k <- 2L
        for (j in seq_along(x)) for (i in seq_len(m))
            for (k in seq_len(n)) x[j] <- x[j]+1
        list(x,i,j,k)
    }
    check(empty,accelerate(empty),numeric(50000L),0L,3000000L,workers=FALSE)
    # A bad subscript on one worker discards all private changes. A
    # subsequent valid invocation of the same cached kernel still works.
    bad <- b[1:633]
    before <- stats(g)
    stopifnot(identical(g(a,bad,640L),columns(a,bad,640L)),
              stats(g)["retries"] == before["retries"]+1,all(a==1))
    check(columns,g,a,b,640L)
})

# Interrupt many independent jobs. No batch may publish state before the
# entire invocation succeeds, including on cached calls with a new size.
local({
    old <- options(accelerate.numeric.mode="strict",accelerate.threads=2L)
    on.exit({setTimeLimit(transient=TRUE);options(old)})
    f <- function(x,n) {
        for (j in seq_along(x))
            for (k in seq_len(n)) x[j] <- (x[j]+1)/2
        list(x,j,k)
    }
    g <- accelerate(f)
    x <- numeric(2000L)
    expected <- f(x,3L)
    stopifnot(identical(g(x,3L),expected))
    before <- accelerate:::loop_stats(g)
    setTimeLimit(elapsed=0.05,transient=TRUE)
    err <- tryCatch(g(x,200000L),error=identity)
    setTimeLimit(transient=TRUE)
    stopifnot(inherits(err,"error"),
              conditionMessage(err)==gettext("reached elapsed time limit",domain="R"),
              identical(before,accelerate:::loop_stats(g)),all(x==0),
              identical(g(x,3L),expected))
})
