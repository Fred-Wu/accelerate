# Rscript --vanilla tools/benchmark-jit.R
# Compare the cost of compiling one standalone loop with a reusable function.
library(accelerate)

# These checks compare numerical results with R bit for bit.
old_mode <- options(accelerate.numeric.mode = "strict")

measure <- function(label, expr, n) {
    x <- seq_len(n) / n
    y <- numeric(n)
    total <- 0
    f <- function(x, y, total) NULL
    body(f) <- substitute({ LOOP; list(y, total) }, list(LOOP = expr))
    expected <- f(x, y, total)
    clock <- function() as.numeric(Sys.time())
    trial <- function(x) {
        y <- numeric(n)
        total <- 0
        force(x)
        probe <- function() NULL
        start <- clock()
        body(probe) <- accelerate:::prepare_loop(expr, NULL, environment())
        eval(body(probe))
        elapsed <- clock() - start
        stopifnot(identical(list(y, total), expected, num.eq = FALSE))
        s <- accelerate:::loop_stats(probe)[[1L]]
        stopifnot(s["runs"] == 1, s["retries"] == 0)
        c(elapsed, s[["compile_seconds"]], s[["simd_elements"]])
    }
    once <- apply(replicate(7L, trial(x)), 1L, median)
    start <- clock()
    g <- accelerate(f)
    value <- g(x, y, total)
    first <- clock() - start
    stopifnot(identical(value, expected, num.eq = FALSE))
    cached <- replicate(9L, {
        start <- clock()
        value <- g(x, y, total)
        elapsed <- clock() - start
        stopifnot(identical(value, expected, num.eq = FALSE))
        elapsed
    })
    s <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(s["runs"] == 10, s["retries"] == 0)
    data.frame(case = label, n, once_ms = once[1L] * 1000, once_jit_ms = once[2L] * 1000,
               once_simd = once[3L], first_ms = first * 1000, jit_ms = s[["compile_seconds"]] * 1000,
               cached_ms = median(cached) * 1000, simd = s[["simd_elements"]] / s[["runs"]])
}

cases <- list(
    linear = quote(for (i in seq_along(x)) y[i] <- x[i] * 2 + 1),
    repeated = quote(for (j in 1L:4L) for (i in seq_along(x)) y[i] <- y[i] + x[i]),
    arithmetic = quote(for (i in seq_along(x)) y[i] <- x[i] / (1 + x[i] * x[i]) + x[i]^2),
    sum = quote(for (i in seq_along(x)) total <- total + x[i])
)
for (label in names(cases)) {
    sizes <- c(8L, 2048L, 2049L, 8192L, 32768L, 32770L, 65536L, 1048576L)
    print(do.call(rbind, lapply(sizes, function(n) measure(label, cases[[label]], n))),
          row.names = FALSE, digits = 4L)
}

# Compare the same scalar kernel with each form of function lookup.
local({
    twice <- accelerate(function(z) 2 * z)
    direct <- accelerate(function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- twice(x[i])
        y
    })
    map <- accelerate(function(x, fn = twice) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- fn(x[i])
        y
    })
    forward <- function(x, ...) map(x, ..1)
    x <- seq_len(100000L) / 100000
    expected <- 2 * x
    time <- function(f, run) {
        stopifnot(identical(run(), expected))
        counts <- function() accelerate:::loop_stats(f)[[1L]]
        before <- counts()
        ms <- replicate(9L, {
            start <- as.numeric(Sys.time())
            result <- run()
            elapsed <- as.numeric(Sys.time()) - start
            stopifnot(identical(result, expected))
            elapsed * 1000
        })
        delta <- counts() - before
        stopifnot(delta["runs"] == length(ms), delta["retries"] == 0,
                  delta["inlined"] == length(x) * length(ms))
        median(ms)
    }
    print(c(direct_ms = time(direct, function() direct(x)),
            explicit_ms = time(map, function() map(x, twice)),
            default_ms = time(map, function() map(x)),
            forwarded_ms = time(map, function() forward(x, twice))))
})

# Compare a named function call with the same arithmetic written in place.
local({
    square <- function(x) x * x
    original <- function(x) square(x) + 1
    d <- accelerate(square)
    named <- accelerate(function(x) d(x) + 1)
    direct <- accelerate(function(x) x * x + 1)
    compare <- function(x, n) {
        expected <- original(x)
        time <- function(f) {
            stopifnot(identical(f(x), expected, num.eq = FALSE))
            median(replicate(7L, {
                start <- as.numeric(Sys.time())
                for (i in seq_len(n)) value <- f(x)
                elapsed <- as.numeric(Sys.time()) - start
                stopifnot(identical(value, expected, num.eq = FALSE))
                elapsed * 1e6 / n
            }))
        }
        runs <- function(f) accelerate:::loop_stats(f)[[1L]][["runs"]]
        before <- c(runs(named), runs(direct))
        result <- c(r_us = time(original), named_us = time(named), direct_us = time(direct))
        stopifnot(all(c(runs(named), runs(direct)) - before == 1 + 7 * n),
                  runs(d) == 0)
        result
    }
    x <- seq_len(1048576L) / 1048576
    print(rbind(scalar = compare(3, 2000L), vector = compare(x, 5L),
                matrix = compare(matrix(x, 1024), 5L)))
})

# Compare repeated uses of a probability with one evaluation per element.
local({
    square <- accelerate(function(x) x * x)
    probability <- accelerate(function(x) {
        p <- pnorm(x)
        p * p
    })
    argument <- accelerate(function(x) square(pnorm(x)) + 1)
    assigned <- accelerate(function(x) probability(x) + 1)
    nested <- accelerate(function(x) square(square(pnorm(x))) + 1)
    broadcast <- accelerate(function(x) x + square(qgamma(0.9, shape = 2)))
    compare <- function(x) {
        p <- pnorm(x)
        p2 <- p * p
        q <- qgamma(0.9, shape = 2)
        time <- function(f, expected) {
            runs <- function() accelerate:::loop_stats(f)[[1L]][["runs"]]
            stopifnot(identical(f(x), expected))
            before <- runs()
            elapsed <- replicate(9L, {
                start <- as.numeric(Sys.time())
                value <- f(x)
                ms <- (as.numeric(Sys.time()) - start) * 1000
                stopifnot(identical(value, expected))
                ms
            })
            stopifnot(runs() - before == length(elapsed))
            median(elapsed)
        }
        c(argument_ms = time(argument, p2 + 1), local_ms = time(assigned, p2 + 1),
          nested_ms = time(nested, p2 * p2 + 1), broadcast_ms = time(broadcast, x + q * q))
    }
    x <- seq(-3, 3, length.out = 262144L)
    print(rbind(vector = compare(x), matrix = compare(matrix(x, 512))))
})

# Compare R retries with the same unmodified loops in ordinary R.
local({
    roots <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- sqrt(x[i])
        y
    }
    add <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- x[i] + 1
        y
    }
    total <- function(x) {
        s <- 0
        for (i in seq_along(x)) s <- s + x[i]
        s
    }
    compare <- function(f, x) {
        expected <- suppressWarnings(f(x))
        time <- function(fn) {
            stopifnot(identical(suppressWarnings(fn(x)), expected))
            median(replicate(9L, {
                start <- as.numeric(Sys.time())
                result <- suppressWarnings(fn(x))
                elapsed <- as.numeric(Sys.time()) - start
                stopifnot(identical(result, expected))
                elapsed * 1000
            }))
        }
        g <- accelerate(f)
        c(r_ms = time(f), retry_ms = time(g))
    }
    x <- as.double(seq_len(10000L))
    named <- setNames(x, as.character(x))
    x[5000L] <- -1
    print(rbind(negative_sqrt = compare(roots, x), named_add = compare(add, named),
                named_sum = compare(total, named)))
})

options(old_mode)
