library(accelerate)

# Compare the draws, scalar result type, saved state and next draw.
run <- function(f, x) {
    set.seed(812L)
    warnings <- character()
    result <- withCallingHandlers(f(x), warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    list(result, .Random.seed, runif(2), warnings)
}
check <- function(expr, x = 1:13, retry = FALSE) {
    f <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            last <- DRAW
            y[i] <- last
        }
        list(y, last)
    }
    body(f) <- do.call(substitute, list(body(f), list(DRAW = expr)))
    # Compare the post-draw arithmetic exactly as well as the RNG state.
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    g <- accelerate(f)
    stopifnot(identical(run(f, x), run(g, x)))
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(!"iterations" %in% names(counts), counts["kernels"] == 1,
              counts["runs"] == !retry, counts["retries"] == retry)
}
for (expr in alist(rnorm(1), runif(1), rlnorm(1), rlogis(1), rcauchy(1),
                   rweibull(1, 1.5), rexp(1, rate = 2), rgamma(1, 2, rate = 3),
                   rgamma(1, 3, scale = 2), rbeta(1, 2, 3), rchisq(1, 4),
                   rf(1, 4, 7), rt(1, 5), rpois(1, 2), rbinom(1, 6, 0.4),
                   rnbinom(1, 3, 0.6), rnbinom(1, 3, mu = 0.6), rgeom(1, 0.3),
                   rhyper(1, 6, 8, 5), rwilcox(1, 3, 4), rsignrank(1, 4),
                   rbeta(1, 2, 3, ncp = 0.5), rchisq(1, 3, ncp = 0.5),
                   rf(1, 4, 7, ncp = 0.5), rt(1, 5, ncp = 0.5),
                   rf(1, 5, 3 + runif(1), ncp = 1),
                   stats::rt(df = 3 + runif(1), ncp = runif(1), n = 1),
                   rbeta(1, 2 + runif(1), 3 + runif(1), ncp = 0),
                   rf(1, 2 + runif(1), 3 + abs(rt(1, 5 + runif(1), 2)), runif(1)),
                   stats::rnorm(n = 1L, sd = x[i]), rnorm(1) + runif(1) * rt(1, 5))) {
    check(expr)
}
check(quote(rnorm(1) + x[i]), c(1, 2, NA_real_, 4), retry = TRUE)
check(quote(rbeta(1, 2, x[i] + runif(1), ncp = 1)), c(1, NA_real_), retry = TRUE)
check(quote(rpois(1, x[i])), c(2, 3, -1, 2), retry = TRUE)
check(quote(runif(1) + dpois(x[i], 2)), c(1, 0.5, 3), retry = TRUE)

# The binomial algorithm and the sampling algorithm occupy different
# digits of the seed. Both binomial algorithms support native retries.
if ("binom.kind" %in% names(formals(RNGkind))) {
    local({
        previous <- RNGkind()
        on.exit(do.call(RNGkind, as.list(previous)))
        for (kind in c("BTPE", "Buggy BTPE")) {
            suppressWarnings(RNGkind(binom.kind = kind))
            check(quote(rbinom(1, 120, 0.4)))
            check(quote(rbinom(1, 120, 0.4) + x[i]), c(1, NA_real_), retry = TRUE)
        }
    })
}

# Primitives evaluate expressions in source order, even when exact names
# move the values to other slots. Closures force their own arguments.
for (expr in alist(round(digits = runif(1) * 3, x = runif(1)),
                   base::signif(digits = 1 + runif(1) * 3, runif(1)),
                   log(base = 2 + runif(1), x = runif(1)),
                   logb(base = 2 + runif(1), x = runif(1)),
                   pnorm(mean = runif(1), q = runif(1)))) {
    check(expr)
}

# seq dispatches on the first argument. Only seq.default can leave 'by'
# unevaluated when both endpoints are zero. Check the next draw as well.
for (expr in alist(seq(x, 0, by = runif(1)),
                   seq(by = runif(1), to = x, from = 0),
                   seq(to = runif(1) + 1, by = runif(1) + 2, from = runif(1)),
                   seq.int(0, 0, by = runif(1)),
                   seq.int(to = runif(1) + 1, by = runif(1) + 2, from = runif(1)),
                   seq.int(to = floor(runif(1) * 5), from = floor(runif(1) * 5)))) {
    f <- function(x) {
        total <- 0
        for (i in SEQUENCE) total <- total + i
        list(i, total)
    }
    body(f) <- do.call(substitute, list(body(f), list(SEQUENCE = expr)))
    g <- accelerate(f)
    stopifnot(identical(run(f, 0), run(g, 0)),
              accelerate:::loop_stats(g)[[1L]]["runs"] == 1)
}

branch <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        if (x[i] < 0) next
        if (x[i] > 4) break
        y[i] <- rnorm(1)
    }
    y
}
g <- accelerate(branch)
for (x in list(c(-1, 2, -1, 3, 5, 0), -1:-5, numeric()))
    stopifnot(identical(run(branch, x), run(g, x)))

set.seed(731L)
expected <- vapply(1:6, function(i) rnorm(1, i), numeric(1))
seed <- .Random.seed
set.seed(731L)
out <- numeric(6)
accelerate(for (i in seq_along(out)) out[i] <- rnorm(1, i))
stopifnot(identical(out, expected), identical(seed, .Random.seed))

# A generator with state outside .Random.seed must stay with R.
local({
    previous <- RNGkind(normal.kind = "Box-Muller")
    on.exit(do.call(RNGkind, as.list(previous)))
    x <- c(1, 2, 3)
    stopifnot(identical(run(branch, x), run(accelerate(branch), x)))
})
