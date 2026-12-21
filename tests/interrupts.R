library(accelerate)

# R checks time limits at the same points as user interrupts. Use bounded
# inputs so a missing check fails the test without hanging the R process.
limited <- function(f, n) {
    on.exit(setTimeLimit(transient = TRUE))
    setTimeLimit(elapsed = 0.05, transient = TRUE)
    tryCatch(f(n), error = identity)
}

check <- function(f, n) {
    g <- accelerate(f)
    set.seed(42)
    expected <- f(10L)
    set.seed(42)
    stopifnot(identical(g(10L), expected))
    before <- accelerate:::loop_stats(g)[[1L]]
    seed <- .Random.seed
    result <- limited(g, n)
    stopifnot(inherits(result, "error"),
              conditionMessage(result) == gettext("reached elapsed time limit", domain = "R"),
              before["runs"] == 1,
              identical(accelerate:::loop_stats(g)[[1L]], before),
              identical(.Random.seed, seed))
    set.seed(42)
    stopifnot(identical(g(10L), expected),
              accelerate:::loop_stats(g)[[1L]]["runs"] == 2)
}

check(function(n) {
    s <- 0
    for (i in seq_len(n)) s <- s + i
    s
}, 1000000000L)

check(function(n) {
    s <- 0
    repeat {
        s <- s + 1
        if (s < n) next
        break
    }
    s
}, 1000000000L)

# The outer Rmath handler must propagate the timeout without retrying in R.
check(function(n) {
    s <- 0
    for (i in seq_len(n)) s <- s + runif(1)
    s
}, 100000000L)
