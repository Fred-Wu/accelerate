library(accelerate)
local({
    old <- options(accelerate.numeric.mode = "strict", accelerate.threads = 2L)
    on.exit(options(old))
    paired <- R.version$arch %in% c("aarch64", "arm64", "x86_64")
    stats <- function(g) Reduce("+", accelerate:::loop_stats(g))
    check <- function(f, g, ..., pack = TRUE) {
        args <- list(...)
        expected <- do.call(f, args)
        before <- stats(g)
        result <- do.call(g, args)
        d <- stats(g) - before
        if (getOption("accelerate.numeric.mode") == "strict") {
            stopifnot(identical(result, expected, num.eq = FALSE, single.NA = FALSE))
        } else stopifnot(isTRUE(all.equal(result, expected, tolerance = 1e-11)))
        stopifnot(d["runs"] >= 1, d["retries"] == 0, (d["packed_panels"] > 0) == (pack && paired))
        invisible(d)
    }
    # Select operands before checking spans. The unused layout would
    # require more columns than the narrow coefficient matrix contains.
    update <- function(a, x, y, scale, beta, flip, side) {
        m <- nrow(a)
        v <- 33
        for (j in seq_len(ncol(a))) {
            lo <- 1L
            hi <- m
            if (side < 0L) lo <- j
            if (side > 0L) hi <- j
            if (beta == 0) {
                for (i in lo:hi) a[i, j] <- 0
            } else if (beta != 1) {
                for (i in lo:hi) a[i, j] <- beta * a[i, j]
            }
            if (scale != 0) {
                for (k in seq_len(ncol(x))) {
                    if (flip) v <- y[j, k] / scale else v <- y[k, j] / scale
                    for (i in lo:hi) a[i, j] <- a[i, j] - v * x[i, k]
                }
            }
        }
        list(a, i, j, lo, hi, v)
    }
    g <- accelerate(update)
    n <- 53L
    a <- matrix(cos(seq_len(n*n)), n)
    x <- matrix(seq_len(n*19L) %% 9L, n)
    y <- matrix(sin(seq_len(n*19L)), 19L)
    for (mode in c("strict", "ordered", "relaxed")) {
        options(accelerate.numeric.mode = mode)
        for (side in -1:1) for (flip in c(FALSE, TRUE)) for (beta in c(0, 1, -0.5)) {
            check(update, g, a, x, if (flip) t(y) else y, 2.3, beta, flip, side)
        }
        check(update, g, a, x, matrix(NA_real_, 2, 1), 0, 0, FALSE, 0L, pack = FALSE)
        check(update, g, a, x[, 0], y, 2, 0, FALSE, 0L, pack = FALSE)
        check(update, g, a, x, y, 2, -0.5, FALSE, 0L)
    }
    options(accelerate.numeric.mode = "strict")
    # Reusing a cached shape must preserve the temporary, unselected
    # cells and initialization exactly once across depth panels.
    deep <- matrix(TRUE, 17L, 521L)
    check(update, g, a[1:17, ], deep, matrix(2, 521L, n), 2, -2, FALSE, 0L)
    bad <- y
    bad[16, n] <- NA_real_
    before <- stats(g)
    stopifnot(identical(g(a,x,bad,2,0,FALSE,0L),update(a,x,bad,2,0,FALSE,0L)),
              stats(g)["retries"] == before["retries"] + 1)
    check(update, g, a, x, y, 2, -1, FALSE, 0L)

    # Branch-selected dot product with a scalar result stored after the fold.
    dot <- function(a, x, y, flip, beta) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(nrow(a))) {
                s <- 0
                if (flip) {
                    for (k in seq_len(nrow(x))) s <- s + x[k, i] * y[j, k]
                } else {
                    for (k in seq_len(nrow(x))) s <- s + x[k, i] * y[k, j]
                }
                if (beta == 0) a[i, j] <- 2 * s
                else a[i, j] <- 2 * s + beta * a[i, j]
            }
        }
        list(a, s, k, i, j)
    }
    g <- accelerate(dot)
    for (flip in c(FALSE, TRUE)) for (beta in c(0, 2))
        check(dot, g, a, t(x), if (flip) t(y) else y, flip, beta)

    # The same guard before the store or after a saved factor can be
    # checked per pass. A skipped pass still publishes the saved value.
    inside <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(x)))
                if (y[k,j]!=0) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        list(a,i,j,k)
    }
    shifted <- function(a,x,y) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(nrow(x))) a[i+1L,j] <- 0
            for (k in seq_len(ncol(x))) {
                v <- y[k,j]
                if (v!=0) for (i in seq_len(nrow(x)))
                    a[i+1L,j] <- a[i+1L,j]+x[i,k]*v
            }
        }
        list(a,i,j,k,v)
    }
    for (f in list(inside,shifted)) {
        g <- accelerate(f)
        target <- if (identical(f,shifted)) rbind(7,a) else a
        check(f,g,target,x,y)
        omitted <- y
        omitted[nrow(y),ncol(y)] <- 0
        check(f,g,target,x,omitted,pack=FALSE)
        check(f,g,target,x,y)
    }
    # Preserve each assignment's rounding and the terminal bindings,
    # including factors saved inside a guarded scalar reduction.
    mapped_dot <- function(a,x,y,b,mask) {
        v <- -1
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) if (mask[i,j]!=0) {
                v <- b*y[k,j]
                s <- s+x[i,k]*v
            }
            a[i,j] <- s
        }
        list(a,i,j,k,s,v)
    }
    chain <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- -y[k,j]
            for (i in seq_len(nrow(x)))
                a[i,j] <- a[i,j]+(2/(abs(x[i,k])+1.5))*(b*v)
        }
        list(a,i,j,k,v)
    }
    mask <- matrix(1,n,n)
    skip <- mask
    skip[n,n] <- 0
    gd <- accelerate(mapped_dot)
    gc <- accelerate(chain)
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode=mode)
        check(mapped_dot,gd,a,x,y,1.7,mask)
        check(mapped_dot,gd,a,x,y,1.7,skip,pack=FALSE)
        check(chain,gc,a,x,y,-1.7)
        check(chain,gc,a,x,y,2.5)
    }
    options(accelerate.numeric.mode="strict")
    # A later conversion to double cannot bypass an integer overflow
    # check on either physical source of a symmetric product.
    mixed <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j]+((x[i,k]+1L)*1.0)*y[j,k]+((y[i,k]+1L)*1.0)*x[j,k]
        a
    }
    real <- matrix(1,n,19L)
    ints <- matrix(2L,n,19L)
    overflow <- matrix(.Machine$integer.max,n,19L)
    gi <- accelerate(mixed)
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode=mode)
        check(mixed,gi,a,real,ints,pack=FALSE)
        check(mixed,gi,a,ints,real,pack=FALSE)
        check(mixed,gi,a,real,real)
        warns <- 0L
        z <- withCallingHandlers(gi(a,real,overflow),warning=function(w) {
            warns <<- warns+1L
            invokeRestart("muffleWarning")
        })
        stopifnot(warns>0L,identical(z,suppressWarnings(mixed(a,real,overflow))))
        check(mixed,gi,a,real,ints,pack=FALSE)
    }
    options(accelerate.numeric.mode="strict")
    # Visit the axes read by the predicate, including the depth axis.
    # A skipped last term must still leave the correct saved bindings.
    masked_dot <- function(a,x,y,m) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) if (m[k]!=0) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s
        }
        list(a,i,j,k,s)
    }
    local_factor <- function(a,x,y,m) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            u <- y[k,j]
            for (i in seq_len(nrow(x))) {
                v <- 2*x[i,k]
                if (m[i,k]!=0) a[i,j] <- a[i,j]+v*u
            }
        }
        list(a,i,j,k,v,u)
    }
    for (f in list(masked_dot,local_factor)) {
        g <- accelerate(f)
        m <- if (identical(f,masked_dot)) rep(1,ncol(x)) else matrix(1,n,ncol(x))
        check(f,g,a,x,y,m)
        m[length(m)] <- 0
        check(f,g,a,x,y,m,pack=FALSE)
        m[length(m)] <- 1
        check(f,g,a,x,y,m)
    }
    # Rounded multiplication gives 1 here. Fusing the subtraction
    # across the saved assignment would make the test true.
    rounded <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- b*y[k,j]
            if (v-1<0) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    replay <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- 1/(b*y[k,j]-1)
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    saved_dot <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- b*y[k,j]
                if (v-1>=0) s <- s+x[i,k]*v
            }
            a[i,j] <- s
        }
        list(a,v,s)
    }
    xx <- matrix(1,n,19L)
    yy <- matrix(1-2^-27,19L,n)
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode=mode)
        check(rounded,accelerate(rounded),a,xx,yy,1+2^-27,pack=FALSE)
        check(replay,accelerate(replay),a,xx,yy,1+2^-27)
        gd <- accelerate(saved_dot)
        check(saved_dot,gd,a,xx,yy,1+2^-27)
        check(saved_dot,gd,a,xx,yy,0,pack=FALSE)
    }
    options(accelerate.numeric.mode="strict")
    # A pass guard may enclose both output axes. Forward only earlier
    # saved factors and publish the final values in source order.
    outer_mask <- function(a,x,y,m) {
        for (k in seq_len(ncol(x))) if (m[k]!=0)
            for (j in seq_len(ncol(a))) {
                v <- y[k,j]
                w <- 2*v
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*w
            }
        list(a,v,w,i,j,k)
    }
    saved_chain <- function(a,x,y,m) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- y[k,j]
                w <- 2*v
                if (m[k]!=0) s <- s+x[i,k]*w
            }
            a[i,j] <- s
        }
        list(a,v,w,i,j,k)
    }
    for (f in list(outer_mask,saved_chain)) {
        g <- accelerate(f)
        m <- rep(1,ncol(x))
        check(f,g,a,x,y,m)
        m[length(m)] <- 0
        check(f,g,a,x,y,m,pack=FALSE)
    }
    # A saved input can feed just a predicate. Preserve lazy operands
    # and validate the final binding on both the packed and skipped path.
    only_guard <- function(a,x,y,flag) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- y[k,j]
            if (v!=0 && flag)
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,v)
    }
    lazy_dot <- function(a,x,y,flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- y[k,j]
                if (v!=0 && (flag || v<0)) s <- s+x[i,k]*y[k,j]
            }
            a[i,j] <- s
        }
        list(a,v)
    }
    for (f in list(only_guard,lazy_dot)) {
        g <- accelerate(f)
        check(f,g,a,x,y,TRUE)
        check(f,g,a,x,y,FALSE,pack=FALSE)
        check(f,g,a,x,y,TRUE)
    }
    # A saved comparison can guard the same operation as an inline
    # predicate. Leave a mixed mask or invalid condition to the R loop.
    named_update <- function(a, x, y, flag) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- y[k,j]
            active <- vtest > 0
            if (condition) for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k]*v
        }
        list(a, active, v)
    }
    named_dot <- function(a, x, y, flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- y[k,j]
                active <- vtest > 0
                if (condition) s <- s + x[i,k]*v
            }
            a[i,j] <- s
        }
        list(a, active, v)
    }
    guards <- list(quote(active), quote(flag && active), quote(!(!flag || !active)))
    for (template in list(named_update, named_dot)) for (test in guards) {
        f <- template
        read <- if (identical(test, quote(active))) quote(y[k,j]) else quote(v)
        body(f) <- do.call(substitute, list(body(f), list(vtest=read, condition=test)))
        gt <- accelerate(f)
        mask_values <- abs(y)+1
        check(f, gt, a, x, mask_values, TRUE)
        if (!identical(test, quote(active))) check(f, gt, a, x, mask_values, FALSE, pack=FALSE)
        mask_values[length(mask_values)] <- -1
        check(f, gt, a, x, mask_values, TRUE, pack=FALSE)
        mask_values[length(mask_values)] <- NA_real_
        stopifnot(inherits(try(gt(a,x,mask_values,TRUE), silent=TRUE), "try-error"))
        check(f, gt, a, x, abs(y)+2, TRUE)
    }
    # Direct masks, comparisons and saved numeric conditions have the
    # same preflight. A skipped final row still publishes its flag.
    for (rhs in list(quote(m[i]), quote(m[i] == TRUE), quote(m[i]*2))) {
        f <- eval(bquote(function(a, x, y, m) {
            for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
                ok <- .(rhs)
                if (ok) {
                    s <- 0
                    for (k in seq_len(ncol(x))) s <- s + x[i,k]*y[k,j]
                    a[i,j] <- s
                }
            }
            list(a,ok)
        }))
        gm <- accelerate(f)
        for (m in list(rep(TRUE,n),rep(1L,n),rep(1,n))) {
            check(f,gm,a,x,y,m)
            m[n] <- 0L
            check(f,gm,a,x,y,m,pack=FALSE)
            m[n] <- 1L
            check(f,gm,a,x,y,m)
        }
    }
    # A refinement reuses the comparison in the same binding. Its
    # last value must reflect the last visited position on every call.
    refine_dot <- function(a,x,y,m,flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            ok <- m[i] > 0
            ok <- ok && flag
            if (ok) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + x[i,k]*y[k,j]
                a[i,j] <- s
            }
        }
        list(a,ok)
    }
    refine_update <- function(a,x,y,m,flag) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            ok <- m[k] > 0
            ok <- ok && flag
            if (ok) for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,ok)
    }
    for (f in list(refine_dot,refine_update)) {
        gm <- accelerate(f)
        m <- rep(1,if (identical(f, refine_dot)) nrow(a) else ncol(x))
        check(f,gm,a,x,y,m,TRUE)
        check(f,gm,a,x,y,m,FALSE,pack=FALSE)
        check(f,gm,a,x,y,replace(m,length(m),0),TRUE,pack=FALSE)
        check(f,gm,a,x,y,m,TRUE)
    }
    # The second definition of b depends on the first through ok.
    # Both flags remain observable when a cached call changes branch.
    for (dot in c(FALSE,TRUE)) {
        contraction <- if (dot) quote({
            s <- 0
            for (k in seq_len(ncol(x))) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s
        }) else quote(for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*y[k,j])
        f <- eval(bquote(function(a,x,y,m,flag) {
            for (j in seq_len(ncol(a))) for (p in seq_len(.(if (dot) quote(nrow(a)) else quote(ncol(x))))) {
                b <- m[p] > 0
                ok <- b
                b <- ok && flag
                if (b) .(contraction)
            }
            list(a,ok,b)
        }))
        body(f) <- do.call(substitute, list(body(f), list(p=if (dot) quote(i) else quote(k))))
        gm <- accelerate(f)
        m <- rep(1,if (dot) nrow(a) else ncol(x))
        check(f,gm,a,x,y,m,TRUE)
        check(f,gm,a,x,y,m,FALSE,pack=FALSE)
        check(f,gm,a,x,y,replace(m,length(m),0),TRUE,pack=FALSE)
        check(f,gm,a,x,y,m,TRUE)
    }
    # A true left operand can skip the comparison in a disjunction,
    # but the original saved assignment still has to check every read.
    skipped <- function(a,x,y,z,flag) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            active <- z[k,j] > 0
            if (flag || active) for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,active)
    }
    stopifnot(inherits(try(accelerate(skipped)(a,x,y,y[,1:2],TRUE), silent=TRUE), "try-error"))
    # A selected scalar may precede the reduction seed and supply a
    # coefficient to the product. Reuse the same compiled function.
    selected <- function(a, x, y, scale, flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            if (flag) b <- scale else b <- 1
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i,k]*(b*y[k,j])
            a[i,j] <- s
        }
        list(a, b, s)
    }
    for (coefficient in list(quote(scale), quote(scale[1L]), quote(2*scale[1L]))) {
        f <- selected
        body(f) <- do.call(substitute, list(body(f), list(scale=coefficient)))
        gs <- accelerate(f)
        for (flag in c(TRUE, FALSE, TRUE)) check(f, gs, a, x, y, -2, flag)
        check(f, gs, a, x, y, 0.5, TRUE)
    }
    # A later scalar definition cannot hide an earlier failing read.
    overwritten <- function(a, x, y, z) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            b <- z[i,j]
            b <- 1
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i,k]*(b*y[k,j])
            a[i,j] <- s
        }
        list(a, b)
    }
    stopifnot(inherits(try(accelerate(overwritten)(a,x,y,a[,1:2]), silent=TRUE), "try-error"))
    # A saved recurrence input is the penultimate value of the final
    # destination, which cannot be reconstructed by loading the result.
    previous <- function(a,x) {
        v <- 0
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a))) {
                v <- a[i,j]
                a[i,j] <- v+x[i,k]*x[k,j]
            }
        list(a,v)
    }
    m <- matrix(1,64L,64L)
    gp <- accelerate(previous)
    for (mode in c("strict","ordered","relaxed")) {
        options(accelerate.numeric.mode=mode)
        check(previous,gp,m,m,pack=FALSE)
    }
    options(accelerate.numeric.mode="strict")
    # Nested tests may enclose different assignments. A failed test
    # skips the later input, leaving its previous temporary intact.
    both <- function(a,x,y) {
        u <- -3
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- x[i,k]
                if (v!=0) {
                    u <- y[k,j]
                    if (u>0) s <- s+v*u
                }
            }
            a[i,j] <- s
        }
        list(a,v,u,s)
    }
    multiple <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            if (y[k,j]!=0) for (i in seq_len(nrow(a)))
                if (y[k,j]>0) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        a
    }
    for (f in list(both,multiple)) {
        g <- accelerate(f)
        check(f,g,a,xx,yy)
        check(f,g,a,xx,-yy,pack=FALSE)
        check(f,g,a,xx,yy)
    }
    check(both,accelerate(both),a,0*xx,yy[-19L,],pack=FALSE)
    # The most recent assignment controls the predicate on each call.
    reassigned <- function(a,x,y,hint) {
        for (j in seq_len(ncol(a))) {
            h <- 1L
            h <- hint
            if (h==1L) for (k in seq_len(ncol(x))) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,h)
    }
    gr <- accelerate(reassigned)
    check(reassigned,gr,a,x,y,2L,pack=FALSE)
    check(reassigned,gr,a,x,y,1L)
    check(reassigned,gr,a,x,y,2L,pack=FALSE)
    # An invariant indexed flag can choose either source layout.
    layout <- function(a,x,y,flags) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            if (flags[1L]) v <- 2*y[k,j] else v <- 2*y[j,k]
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    gl <- accelerate(layout)
    check(layout,gl,a,x,y,c(TRUE,FALSE))
    check(layout,gl,a,x,t(y),c(FALSE,TRUE))
    check(layout,gl,a,x,y,c(TRUE,FALSE))
    # A guard spanning all three counters can have lower-dimensional
    # components. The bound is defined alongside a saved factor.
    separable <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- y[k,j]
            limit <- nrow(a)
            for (i in seq_len(limit))
                if (x[i,k]>0 && y[k,j]>0) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,limit,v,i,j,k)
    }
    gs <- accelerate(separable)
    check(separable,gs,a,xx,yy)
    check(separable,gs,a,-xx,yy,pack=FALSE)
    check(separable,gs,a,xx,-yy,pack=FALSE)
    check(separable,gs,a,xx,yy)
    local_size <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            n <- ncol(x)
            s <- 0
            for (k in seq_len(n)) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s
        }
        list(a,n,s)
    }
    check(local_size,accelerate(local_size),a,x,y)
    # Both uniform outcomes are packable. Mixed outcomes preserve
    # the original traversal and only read the selected coefficient.
    alternatives <- function(a,x,y,weights) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a))) {
                if (x[i,k]>0) a[i,j] <- a[i,j]+(x[i,k]*weights[1L])*y[k,j]
                else a[i,j] <- a[i,j]-(weights[2L]*x[i,k])*y[k,j]
            }
        a
    }
    ga <- accelerate(alternatives)
    check(alternatives,ga,a,xx,yy,c(2,NA_real_))
    check(alternatives,ga,a,-xx,yy,c(NA_real_,3))
    check(alternatives,ga,a,x,yy,c(2,3),pack=FALSE)
    check(alternatives,ga,a,xx,yy,c(-1,3))
    # A factor can be overwritten by a transformation of its own value
    # within the same iteration. A skipped bound need not be integral.
    in_place <- function(a,x,y,b,limit) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- y[k,j]
            v <- b*v
            if (v>0) for (i in seq_len(limit)) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    inplace_dot <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                v <- y[k,j]
                v <- b*v
                if (v>0) s <- s+x[i,k]*v
            }
            a[i,j] <- s
        }
        list(a,v,s)
    }
    gi <- accelerate(in_place)
    check(in_place,gi,a,xx,yy,2,as.double(n))
    check(in_place,gi,a,xx,-yy,2,n+0.5,pack=FALSE)
    check(in_place,gi,a,xx,yy,2,as.double(n))
    check(inplace_dot,accelerate(inplace_dot),a,xx,yy,2)
    # A guard consuming an earlier definition cannot discard a later
    # assignment that needs its own integer overflow check.
    overflow_after <- function(a,z) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(z))) {
                v <- z[k,j]
                if (v>0L) {
                    v <- v+1L
                    s <- s+z[i,k]*1.0*z[k,j]
                }
            }
            a[i,j] <- s
        }
        list(a,v)
    }
    zi <- matrix(1L,n,n)
    zi[1L] <- .Machine$integer.max
    with_warnings <- function(f) {
        warnings <- character()
        value <- withCallingHandlers(f(a,zi),warning=function(w) {
            warnings <<- c(warnings,conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        list(value,warnings)
    }
    # Referencing the old v through another name cannot consume the
    # second definition of v. Both the values and warnings are observable.
    overflow_alias <- function(a,z) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(z))) {
                v <- z[k,j]
                w <- v
                v <- v+1L
                s <- s+z[i,k]*1.0*w
            }
            a[i,j] <- s
        }
        list(a,v,w)
    }
    for (f in list(overflow_after, overflow_alias)) {
        expected <- with_warnings(f)
        stopifnot(length(expected[[2L]])==n,identical(with_warnings(accelerate(f)),expected))
    }
    # Indexed invariant seeds are loaded once, including on cached calls.
    element_seed <- function(a,x,y,z) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(nrow(a))) a[i,j] <- z[1L,1L]
            for (k in seq_len(ncol(x))) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        a
    }
    dot_seed <- function(a,x,y,z) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- z[1L,1L]
            for (k in seq_len(ncol(x))) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s
        }
        list(a,s)
    }
    for (f in list(element_seed,dot_seed)) {
        g <- accelerate(f)
        check(f,g,a,x,y,matrix(1,1L,1L))
        check(f,g,a,x,y,matrix(-3,1L,1L))
    }
    # A pass can select the factor for a shared update. A false
    # disjunction is the conjunction of the two negative checks.
    chosen <- function(a,x,y,m) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            if (m[k]>0) v <- 2*y[k,j] else v <- 3*y[j,k]
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    choice <- accelerate(chosen)
    check(chosen,choice,a,xx,yy,rep(1,ncol(xx)))
    check(chosen,choice,a,xx,t(yy),rep(-1,ncol(xx)))
    check(chosen,choice,a,xx,a,rep_len(c(1,-1),ncol(xx)),pack=FALSE)
    either <- function(a,x,y) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a))) {
                if (x[i,k]<=0 || y[k,j]<=0) a[i,j] <- a[i,j]-x[i,k]*y[k,j]
                else a[i,j] <- a[i,j]+x[i,k]*y[k,j]
            }
        a
    }
    ge <- accelerate(either)
    check(either,ge,a,xx,yy)
    check(either,ge,a,x,yy,pack=FALSE)
    # A false condition can leave an earlier factor in place for the
    # shared update even when the source has no explicit else arm.
    optional_scale <- function(a,x,y,m) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
            v <- y[k,j]
            if (m[k]>0) v <- 2*v
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v)
    }
    optional <- accelerate(optional_scale)
    check(optional_scale,optional,a,x,y,numeric(ncol(x)))
    check(optional_scale,optional,a,x,y,rep(1,ncol(x)))
    check(optional_scale,optional,a,x,y,rep_len(c(1,0),ncol(x)),pack=FALSE)
    # A saved broadcast in a pass-major loop is shared across both
    # output axes. Its last assignment is visible even on a skipped pass.
    saved_broadcast <- function(a,x,y) {
        for (k in seq_along(y)) {
            v <- 2*y[k]
            if (v>0) for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j]+x[i,k]*v
        }
        list(a,v,i,j,k)
    }
    gb <- accelerate(saved_broadcast)
    check(saved_broadcast,gb,a,x,rep(2,ncol(x)))
    check(saved_broadcast,gb,a,x,c(rep(2,ncol(x)-1L),-1),pack=FALSE)
    # Stable aliases can feed the coefficient at every loop depth.
    aliases <- function(a,x,y,scale) {
        for (j in seq_len(ncol(a))) {
            b <- scale
            for (k in seq_len(ncol(x))) if (y[k,j]!=0) {
                d <- b
                for (i in seq_len(nrow(a))) {
                    e <- d
                    a[i,j] <- a[i,j]+x[i,k]*(e*y[k,j])
                }
            }
        }
        list(a,b,d,e)
    }
    coefficient <- accelerate(aliases)
    check(aliases,coefficient,a,x,y,2)
    check(aliases,coefficient,a,x,y,-0.5)
    # Substitute a literal negative zero. Both signs have the same
    # printed form but can select different rows and coefficient cells.
    signed_bound <- eval(substitute(function(a, x, y, flag) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(nrow(a)-(1/z < 0))) a[i,j] <- 2
            if (flag) for (k in seq_len(ncol(x)))
                for (i in seq_len(nrow(a)-(1/0 < 0))) a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,i,j,k)
    }, list(z=-0)))
    signed_coeff <- eval(substitute(function(a, x, y, flag) {
        b <- c(2,3)
        for (j in seq_len(ncol(a))) if (flag)
            for (k in seq_len(ncol(x))) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j] + x[i,k]*(b[1L+(1/z < 0)]*y[j,k]) +
                    y[i,k]*(b[1L+(1/0 < 0)]*x[j,k])
        a
    }, list(z=-0)))
    unit <- matrix(1,48L,48L)
    for (f in list(signed_bound,signed_coeff)) {
        gi <- accelerate(f)
        for (mode in c("strict","ordered","relaxed")) {
            options(accelerate.numeric.mode=mode)
            check(f,gi,unit*0,unit,unit,TRUE,pack=FALSE)
        }
    }
    # The rounded product is exactly one. Fusing the subtraction would
    # make v nonzero, changing both the guard and the saved coefficient.
    pass_value <- function(a, x, y, b, d, flag) {
        for (j in seq_len(ncol(a))) {
            v <- b*d-1
            if (v == 0 && flag)
                for (k in seq_len(ncol(x))) for (i in seq_len(nrow(a)))
                    a[i,j] <- a[i,j]+x[i,k]*y[k,j]
        }
        list(a,v)
    }
    cell_value <- function(a, x, y, b, d, flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            if (flag) v <- b*d-1 else v <- b
            s <- v
            for (k in seq_len(ncol(x))) s <- s+x[i,k]*(v*y[k,j])
            a[i,j] <- s + v
        }
        list(a,v,s)
    }
    inner_value <- function(a, x, y, b, d, flag) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- 0
            for (k in seq_len(ncol(x))) {
                if (flag) v <- b*d-1 else v <- 2*b
                s <- s+x[i,k]*(v*y[k,j])
            }
            a[i,j] <- s
        }
        list(a,v,s)
    }
    for (f in list(pass_value,cell_value,inner_value)) {
        gi <- accelerate(f)
        for (mode in c("strict","ordered","relaxed")) {
            options(accelerate.numeric.mode=mode)
            args <- list(a*0,x,matrix(1,nrow(y),ncol(y)),1+2^-27,1-2^-27,TRUE)
            do.call(check,c(list(f,gi),args))
            stopifnot(identical(do.call(gi,args),do.call(f,args)))
            if (!identical(f,pass_value)) check(f,gi,a,x,y,2,1,FALSE)
        }
    }
    options(accelerate.numeric.mode="strict")
    # The saved product uses the coefficient before its reassignment.
    saved_scale <- function(a, x, y, scale) {
        for (k in seq_along(y)) {
            b <- scale
            v <- b * y[k]
            b <- 3
            for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j] + x[i,k] * v
        }
        list(a, v, b)
    }
    gs <- accelerate(saved_scale)
    check(saved_scale, gs, a, x, rep(1, ncol(x)), 2)
    check(saved_scale, gs, a, x, rep(1, ncol(x)), -0.5)
    # A skipped pass may preserve the previous temporary. The guard must
    # run before any initialisation, and observes changing values on reuse.
    rank <- function(a, x, y, alpha) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(j)) a[i,j] <- 2 * a[i,j]
            for (k in seq_len(ncol(x))) {
                if (x[j,k] != 0 || y[j,k] != 0) {
                    u <- alpha * y[j,k]
                    v <- alpha * x[j,k]
                    for (i in seq_len(j)) a[i,j] <- a[i,j] + x[i,k] * u + y[i,k] * v
                }
            }
        }
        list(a, u, v, i, j, k)
    }
    g <- accelerate(rank)
    check(rank,g,a,x,t(y),1.25)
    x0 <- x
    y0 <- t(y)
    x0[n,19] <- y0[n,19] <- 0
    check(rank,g,a,x0,y0,1.25,pack=FALSE)
    check(rank,g,a,x,t(y),-0.25)
    # Resolve broadcasts after assigning operands to physical factors.
    # Use the same vector in opposite positions of a noncommutative term.
    for (reverse in c(FALSE, TRUE)) {
        term <- if (reverse) quote(v / x[i,k]) else quote(x[i,k] / v)
        broadcast <- eval(bquote(function(a,x,y,offset) {
            for (j in seq_len(ncol(a)))
                for (k in seq_along(y)) {
                    v <- offset - y[k]
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + .(term)
                }
            list(a, i, j, k, v)
        }))
        g <- accelerate(broadcast)
        check(broadcast, g, a, x + 1L, seq_len(ncol(x)), 20.5)
        check(broadcast, g, a, x + 1, rep(TRUE, ncol(x)), 1.5)
    }
    sideways <- function(a, x, y, scale) {
        for (i in seq_len(nrow(a)))
            for (k in seq_len(ncol(x))) {
                u <- scale * y[i,k]
                v <- scale * x[i,k]
                for (j in seq_len(ncol(a))) a[i,j] <- a[i,j] + x[j,k] * u + y[j,k] * v
            }
        list(a, u, v, i, j, k)
    }
    check(sideways, accelerate(sideways), a, x, t(y), -1.25)

    # Unswitch the stable branch inside the moving guard. The zero pass
    # must preserve the temporary from the previous iteration.
    nested <- function(a, x, y, flip) {
        for (j in seq_len(ncol(a)))
            for (k in seq_len(ncol(x)))
                if (x[j,k] != 0) {
                    if (flip) v <- 2*y[j,k] else v <- 2*y[k,j]
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k]*v
                }
        list(a, i, j, k, v)
    }
    g <- accelerate(nested)
    for (flip in c(TRUE, FALSE)) {
        right <- if (flip) t(y) else y
        check(nested, g, a, x + 1L, right, flip)
        skipped <- x + 1L
        skipped[n, ncol(x)] <- 0L
        check(nested, g, a, skipped, right, flip, pack = FALSE)
    }
    # Both physical operands can carry arithmetic in the expression
    # itself. The same storage and integer overflow rules apply.
    for (op in c("+", "-", "*", "/")) {
        left <- call(op, quote(scale), quote(x[i,k]))
        right <- call(op, quote(y[k,j]), quote(scale))
        inline <- eval(bquote(function(a,x,y,scale) {
            for (j in seq_len(ncol(a)))
                for (k in seq_len(ncol(x)))
                    for (i in seq_len(nrow(a)))
                        a[i,j] <- a[i,j] - .(right) * .(left)
            list(a,i,j,k)
        }))
        g <- accelerate(inline)
        check(inline, g, a, x + 1L, y, -2.25)
        check(inline, g, a, x + 1L, y, 2L, pack = op == "/")
    }
    inline_dot <- function(a,x,y,c) {
        for (i in seq_len(nrow(a)))
            for (j in seq_len(ncol(a))) {
                s <- 0
                for (k in seq_len(ncol(x))) s <- s + (x[i,k] - c) * (y[k,j] / c)
                a[i,j] <- s
            }
        list(a,i,j,k,s)
    }
    check(inline_dot, accelerate(inline_dot), a, x, y, 3.5)

    # An inactive pass needs no storage for either factor or the output.
    guarded <- function(a, x, y, active) {
        for (j in seq_len(ncol(a)))
            for (k in seq_len(ncol(x)))
                if (active[k] != 0)
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k]*y[k,j]
        a
    }
    g <- accelerate(guarded)
    check(guarded, g, a, x, y, rep(1,19L))
    check(guarded, g, a, x, y[-19L,], c(rep(1,18L),0), pack = FALSE)
    check(guarded, g, a, x, y, rep(1,19L))
    for (term in list(quote(scale*y[k,j]), quote(x[i,k]-scale),
                      quote(scale/y[k,j]), quote(scale+x[i,k]))) {
        one <- eval(bquote(function(a,x,y,scale) {
            for (j in seq_len(ncol(a)))
                for (k in seq_len(ncol(x)))
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + .(term)
            list(a,i,j,k)
        }))
        check(one, accelerate(one), a, x, y, 2.5)
    }

    # Invariant arithmetic, signs and predicates apply to both saved
    # and directly indexed factors. Publish v before its inline scaling.
    for (predicate in list(quote(is.finite(s)),quote(s > -1),quote(abs(s + 1) > 0))) {
        signed <- eval(bquote(function(a,x,y,s) {
            for (j in seq_len(ncol(a)))
                for (k in seq_len(ncol(x))) {
                    if (.(predicate)) v <- y[k,j] else v <- y[j,k]
                    for (i in seq_len(nrow(a)))
                        a[i,j] <- a[i,j] + (-2*x[i,k]) * ((s - 1) * v)
                }
            list(a,v,i,j,k)
        }))
        check(signed, accelerate(signed), a, x, y, 2.25)
    }
    signed_saved <- function(a,x,y) {
        for (j in seq_len(ncol(a)))
            for (k in seq_len(ncol(x))) {
                v <- -2*y[k,j]
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k]*v
            }
        list(a,v)
    }
    check(signed_saved,accelerate(signed_saved),a,x,y)

    # A pass-major predicate follows the actual enclosing counters.
    pass_major <- function(a,x,y) {
        for (k in seq_len(ncol(x))) for (j in seq_len(ncol(a)))
            if (y[k,j] != 0) {
                v <- -y[k,j]
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+abs(x[i,k])*v
            }
        list(a,i,j,k,v)
    }
    g <- accelerate(pass_major)
    check(pass_major,g,a,x+0,y)
    skipped <- y
    skipped[nrow(y),ncol(y)] <- 0
    check(pass_major,g,a,x+0,skipped,pack=FALSE)
    # Capture the seed at every call, before the first depth panel.
    seeded <- function(a,x,y,base) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(nrow(a))) a[i,j] <- base
            for (k in seq_len(ncol(x)))
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+(-x[i,k])*y[k,j]
        }
        list(a,i,j,k)
    }
    g <- accelerate(seeded)
    for (base in list(2,-0,-3.25,2L))
        check(seeded,g,a,x+0,y,base)
    check(seeded,g,a,matrix(0,n,519L),matrix(1,519L,n),-0)

    # An invalid speculative test is unreachable when every pass skips.
    inactive <- function(a,x,y,s) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            if (x[j,k] != 0) {
                if (s/s > 0) v <- y[k,j] else v <- y[j,k]
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+x[i,k]*v
            }
        a
    }
    check(inactive,accelerate(inactive),a,0*x,y,0,pack=FALSE)
    # Widening a unary integer result preserves the type of a saved
    # temporary and the positive zero produced by integer negation.
    for (term in list(quote(abs(x[i,k])),quote(-x[i,k]),quote(+x[i,k]))) {
        unary <- eval(bquote(function(a,x,y) {
            for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x))) {
                v <- -y[k,j]
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j]+.(term)*v
            }
            list(a,v)
        }))
        g <- accelerate(unary)
        check(unary,g,a,x,y)
        check(unary,g,a,x>0,y)
        check(unary,g,a,x+0,y>0)
        check(unary,g,a,x,y>0,pack=FALSE)
        check(unary,g,matrix(-0,n,n),matrix(0L,n,19L),matrix(-1,19L,n))
    }

    # A symmetric term alternates the physical source. Integer zero
    # stays positive after negation and double zero changes sign.
    for (term in list(quote(a[i,j]+(-x[i,k])*y[j,k]+(-y[i,k])*x[j,k]),
                      quote(a[i,j]+x[i,k]*(-y[j,k])+y[i,k]*(-x[j,k])))) {
        mixed <- eval(bquote(function(a,x,y) {
            for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
                if (x[j,k] != 0 || y[j,k] != 0)
                    for (i in seq_len(nrow(a))) a[i,j] <- .(term)
            a
        }))
        g <- accelerate(mixed)
        check(mixed,g,matrix(-0,n,n),matrix(1L,n,19L),matrix(0,n,19L))
        check(mixed,g,matrix(-0,n,n),matrix(0,n,19L),matrix(TRUE,n,19L))
    }
    transformed <- function(a,x,y,b) {
        for (j in seq_len(ncol(a))) for (i in seq_len(nrow(a))) {
            s <- b*a[i,j]
            for (k in seq_len(ncol(x))) s <- s+x[i,k]*y[k,j]
            a[i,j] <- s
        }
        list(a,s,i,j,k)
    }
    check(transformed,accelerate(transformed),a,matrix(1,n,519L),matrix(1,519L,n),-2.25)

    # A moving guard and a different initialisation range retain R order.
    dependent <- function(a, x, y) {
        for (j in seq_len(ncol(a))) {
            for (i in seq_len(j)) a[i,j] <- 0
            for (k in seq_len(ncol(x))) {
                if (a[k,j] != 0)
                    for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k] * y[k,j]
            }
        }
        a
    }
    check(dependent,accelerate(dependent),a,x,y,pack=FALSE)
})

local({
    # Failed preflight must not commit speculative argument reads. The
    # closure observes the changed binding when the promise is first used.
    a <- x <- matrix(0,40L,40L)
    lazy <- function(a,x,flag,limit) {
        for (j in seq_len(ncol(a)))
            for (k in seq_len(ncol(x)))
                if (x[j,k] != 0) {
                    if (flag) v <- x[j,k] else v <- x[k,j]
                    for (i in seq_len(limit)) a[i,j] <- a[i,j]+x[i,k]*v
                }
        function() list(flag,limit)
    }
    g <- accelerate(lazy)
    b <- TRUE
    bound <- 40L
    h <- g(a,x,b,bound)
    b <- FALSE
    bound <- 3L
    stopifnot(identical(h(),list(FALSE,3L)))
    simple <- function(a,x,limit) {
        for (j in seq_len(ncol(a))) for (k in seq_len(ncol(x)))
            if (x[j,k] != 0)
                for (i in seq_len(limit)) a[i,j] <- a[i,j]+x[i,k]*x[k,j]
        function() limit
    }
    g <- accelerate(simple)
    bound <- 40L
    h <- g(a,x,bound)
    bound <- 3L
    stopifnot(identical(h(),3L))
    # Clipping the predicate scan matters even when the product succeeds.
    for (upper in c(FALSE,TRUE)) for (rows in c(FALSE,TRUE)) {
        row <- if (rows) quote(j) else quote(i)
        col <- if (rows) quote(i) else quote(j)
        range <- if (upper) quote(seq_len(j)) else quote(j:nrow(a))
        test <- if (upper) quote(i<=j) else quote(i>=j)
        triangular <- eval(bquote(function(a,x,flag) {
            for (j in seq_len(ncol(a))) for (i in .(range))
                if (.(test) || flag) {
                    s <- 0
                    for (k in seq_len(ncol(x))) s <- s+x[i,k]*x[j,k]
                    a[.(row),.(col)] <- s
                }
            function() flag
        }))
        g <- accelerate(triangular)
        b <- TRUE
        h <- g(a,x,b)
        b <- FALSE
        d <- Reduce("+",accelerate:::loop_stats(g))
        paired <- R.version$arch %in% c("aarch64","arm64","x86_64")
        stopifnot(identical(h(),FALSE),d["runs"]==1,d["retries"]==0,
                  (d["packed_panels"] > 0) == paired)
    }
})
