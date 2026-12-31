library(accelerate)

counts <- function(f) accelerate:::loop_stats(f)[[1L]]
step <- function(s, demand) {
    s <- s - demand
    if (s <= 10) s <- s + 50
    s
}
step_fast <- accelerate(step)
stopifnot(identical(formals(step_fast), formals(step)),
          identical(environment(step_fast), environment(step)),
          counts(step_fast)["kernels"] == 0,
          identical(step_fast(12, 3), 59),
          identical(step_fast(demand = 5, s = 40), 35),
          counts(step_fast)["kernels"] == 1, counts(step_fast)["runs"] == 2)

# Independent scalar signatures preserve R's result types and branching.
difference <- accelerate(function(x, y) x - y)
stopifnot(identical(difference(9L, 3L), 6L), identical(difference(9, 3), 6),
          counts(difference)["kernels"] == 2, counts(difference)["runs"] == 2)
higher <- accelerate(function(x, y = 2) x > y)
stopifnot(identical(higher(3), TRUE), identical(higher(1, 1), FALSE),
          counts(higher)["runs"] == 2)
absolute <- accelerate(function(x) if (x < 0) return(-x) else x)
stopifnot(identical(absolute(-3), 3), identical(absolute(2), 2),
          counts(absolute)["runs"] == 2)

# The loop compiles the helper body with private scalar locals. Neither
# the R closure nor the standalone scalar dispatcher runs per iteration.
inventory <- function(x, fun) {
    s <- 60
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        s <- fun(s, x[i])
        y[i] <- s
    }
    y
}
x <- c(2, 15, 33, 7, 45)
fast <- accelerate(inventory)
increase <- function(s, demand) s + demand
increase_fast <- accelerate(increase)
stopifnot(identical(fast(x, step_fast), inventory(x, step)),
          identical(fast(x, increase_fast), inventory(x, increase)),
          identical(fast(x, step_fast), inventory(x, step)),
          counts(fast)["kernels"] == 2, counts(fast)["inlined"] == 3 * length(x),
          counts(fast)["retries"] == 0,
          counts(step_fast)["runs"] == 2, counts(increase_fast)["runs"] == 0,
          identical(fast(x, step), inventory(x, step)),
          counts(fast)["inlined"] == 3 * length(x),
          identical(fast(numeric(), stop("unused")), numeric()))

local({
    # A helper with overlapping argument and local names cannot change
    # the loop's own bindings. Reassignment must change the selected code.
    update <- accelerate(function(x, i) {
        y <- x + i
        x <- y * 2
        return(x)
    })
    scan <- function(x) {
        s <- 0
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            s <- update(s, x[i])
            y[i] <- s
        }
        list(y, i, x)
    }
    g <- accelerate(scan)
    stopifnot(identical(g(x), scan(x)), counts(g)["inlined"] == length(x))
    update <- step_fast
    stopifnot(identical(g(x), scan(x)), counts(g)["kernels"] == 2,
              counts(g)["inlined"] == 2 * length(x))

    out <- numeric(length(x))
    s <- 60
    accelerate(for (i in seq_along(x)) {
        s <- step_fast(s, x[i])
        out[i] <- s
    })
    stopifnot(identical(out, inventory(x, step)), identical(i, length(x)))
})

# A vector expression uses its own compiled traversal. Missing and named
# arguments retain R's behavior even after compiling the same numeric type.
stopifnot(identical(difference(c(7, 8), 2), c(5, 6)),
          identical(difference(NA_real_, 2), NA_real_),
          identical(difference(c(a = 5), 2), c(a = 3)),
          counts(difference)["runs"] == 3)
root <- accelerate(function(x) sqrt(x))
warnings <- character()
answer <- withCallingHandlers(root(-1), warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
})
stopifnot(is.nan(answer), length(warnings) == 1, counts(root)["retries"] == 1)

# Unused promises, nonlocal state and masked operators keep R semantics.
first <- accelerate(function(x, y) x)
stopifnot(identical(first(3, stop("unused")), 3))
local({
    total <- 0
    change <- function(x) {
        total <<- total + x
        total
    }
    f <- accelerate(change)
    stopifnot(identical(f, change), identical(total, 0))
    adjust <- accelerate(function(s, x) s + x)
    stopifnot(identical(fast(x, adjust), inventory(x, increase)))
    `+` <- function(a, b) a - b
    stopifnot(identical(adjust(5, 3), 2),
              identical(fast(x, adjust), inventory(x, function(s, x) s - x)))
})
copy <- unserialize(serialize(step_fast, NULL))
stopifnot(identical(copy(12, 3), 59), identical(fast(x, copy), inventory(x, step)))

# The same accelerated helper is eligible in the numerical loop forms.
local({
    step <- accelerate(function(s, x) s + x)
    each <- function(x) {
        s <- 0
        for (v in x) s <- step(s, v)
        s
    }
    reverse <- function(x) {
        s <- 0
        for (i in length(x):1) s <- step(s, x[i])
        s
    }
    scan <- function(x) {
        i <- 0L
        s <- 0
        while (i < length(x)) {
            i <- i + 1L
            s <- step(s, x[i])
        }
        s
    }
    until <- function(x) {
        i <- 0L
        s <- 0
        repeat {
            i <- i + 1L
            s <- step(s, x[i])
            if (i == length(x)) break
        }
        s
    }
    for (f in list(each, reverse, scan, until)) {
        g <- accelerate(f)
        stopifnot(identical(g(x), sum(x)), counts(g)["inlined"] == length(x),
                  counts(g)["iterations"] == length(x))
    }
    positive <- accelerate(function(x) {
        s <- 0
        for (i in seq_along(x)) if (x[i] > 0) s <- step(s, x[i])
        s
    })
    stopifnot(identical(positive(c(2, -3, 4)), 6), counts(positive)["inlined"] == 2,
              counts(positive)["iterations"] == 3)
    # Forcing the sequence input must retain the original sequence operator.
    stopifnot(identical(positive({
        seq_along <- function(x) 1L
        c(2, -3, 4)
    }), 6))
    # The next call sees the masked selector and must skip the cached loop.
    stopifnot(identical(positive(c(2, -3, 4)), 2), counts(positive)["runs"] == 1)
})

# Only an explicitly accelerated R function can be inlined into its caller.
local({
    square <- function(x) x * x
    d <- square
    f <- function(x) d(x) + 1
    stopifnot(identical(accelerate(f), f))
    d <- accelerate(d)
    g <- accelerate(f)
    for (x in list(3, TRUE, 1:9, matrix(seq(-1, 1, length.out = 12), 3), numeric())) {
        before <- counts(g)["runs"]
        stopifnot(identical(g(x), square(x) + 1), counts(g)["runs"] == before + 1,
                  counts(d)["runs"] == 0)
    }
    # Restoring the ordinary function must also stop a cached native call.
    saved <- d
    d <- square
    stopifnot(identical(g(3), 10), counts(g)["runs"] == 5)
    d <- saved
    n <- counts(g)["kernels"]
    stopifnot(identical(g(3), 10), counts(g)["runs"] == 6,
              counts(g)["kernels"] == n)
})

# Nested calls bind arguments by position or exact name. Local assignments
# belong to the called function even when the caller uses the same names.
local({
    scale <- accelerate(function(x, factor = 2) {
        tmp <- x * factor
        tmp + 1
    })
    transform <- accelerate(function(z) sqrt(scale(z)))
    f <- function(x, tmp) transform(x) + scale(factor = tmp, x = x)
    g <- accelerate(f)
    x <- matrix(1:12, 4)
    tmp <- c(2, 3)
    default_call <- accelerate(function(x) scale(x, factor = ) + 1)
    stopifnot(identical(default_call(5), 12), counts(default_call)["runs"] == 1)
    digits <- accelerate(function(a = 1, b = 2) a + b * 10)
    mixed <- accelerate(function(x) digits(a = , x) + digits(x, a = ))
    stopifnot(identical(mixed(3), 46), counts(mixed)["runs"] == 1)
    stopifnot(identical(g(x, tmp), f(x, tmp)), counts(g)["runs"] == 1,
              identical(g(3, 2), f(3, 2)), counts(g)["runs"] == 2)
    scale <- function(x, factor = 2) x - factor
    stopifnot(identical(g(3, 2), f(3, 2)), counts(g)["runs"] == 2)
})

# Statement-level compilation preserves the original call on a retry.
local({
    square <- function(x) (x * x)
    f <- function(x) {
        v <- square(x) + 1
        list(v)
    }
    stopifnot(identical(accelerate(f), f))
    square <- accelerate(square)
    g <- accelerate(f)
    missing <- c(NA_real_, 2)
    stopifnot(identical(g(3), list(10)), counts(g)["runs"] == 1,
              identical(g(missing), list(c(NA_real_, 5))),
              counts(g)["retries"] == 1)
    state <- environment()
    square <- function(x) {
        state$calls <- calls + 1L
        x + 1
    }
    calls <- 0L
    stopifnot(identical(g(3), list(5)), calls == 1L, counts(g)["runs"] == 1)
})

# A promise can rebind a later call to an R function that inspects syntax.
local({
    h <- saved <- accelerate(function(z) z * z)
    direct <- accelerate(function(x, y) x + h(y))
    nested <- accelerate(function(x, y) x + h(y + 1))
    inspect <- function(z) {
        stopifnot(identical(match.call()[[1L]], quote(h)))
        if (identical(substitute(z), quote(y))) 10 else 20
    }
    stopifnot(identical(direct({ h <- inspect; 1 }, 2), 11))
    h <- saved
    stopifnot(identical(nested({ h <- inspect; 1 }, 2), 21))
    h <- saved
    message <- tryCatch(nested(identity(1), data.frame(a = 2)), error = conditionMessage)
    stopifnot(startsWith(message, "Unsupported numerical input: data.frame"))

    root <- accelerate(function(x, y) x + sqrt(y))
    override <- function(v) {
        stopifnot(identical(substitute(v), quote(y)))
        100
    }
    stopifnot(identical(root({ sqrt <- override; 1 }, 2), 101))
    rm(sqrt)
    stopifnot(identical(root({ sqrt <- function(v) v$a; 1 }, data.frame(a = 3)), 4))

    branch <- accelerate(function(x, use, y) {
        a <- x + 1
        if (use && h(y) > 0) a else a + 1
    })
    loop <- accelerate(function(x, y) {
        for (i in 1:2) a <- x + h(y)
        a
    })
    stopifnot(identical(branch(1:2, { h <- override; TRUE }, 2), 1:2 + 1))
    h <- saved
    stopifnot(identical(loop({ h <- override; 1 }, 2), 101))
})

local({
    # The helper's name also exists in base. Validate the original matrix
    # before an indexed argument could dispatch a table's subset method.
    scale <- accelerate(function(x) x * 2)
    g <- accelerate(function(x) {
        for (i in 1:2) a <- scale(x[i, 1])
        a
    })
    x <- matrix(1:2, 2)
    stopifnot(identical(g(x), 4), counts(g)["runs"] == 1,
              startsWith(tryCatch(g(data.frame(a = 1:2)), error = conditionMessage),
                         "Unsupported numerical input: data.frame"))
})

# A short circuit or earlier operand can also replace a base operator.
local({
    branch <- accelerate(function(x, use, y) {
        a <- x + 1
        if (use && y > 0) a else a + 1
    })
    loop <- accelerate(function(x, y) {
        for (i in 1:2) z <- x + y * 2
        z
    })
    qualified <- accelerate(function(x, y) x + base::sqrt(y))
    inspect <- function(x, y) identical(substitute(x), quote(y))
    x <- 1:3
    stopifnot(identical(branch(x, { `>` <- inspect; TRUE }, 2), x + 1),
              identical(loop({ `*` <- inspect; 3 }, 2), 4),
              identical(qualified({ `::` <- function(pkg, name) inspect; 3 }, 2), 4))
})

# A warning handler can rebind the function after its call has begun.
local({
    square <- accelerate(function(x) x * x)
    g <- accelerate(function(x) square(x) + 1)
    stopifnot(identical(g(3), 10))
    value <- withCallingHandlers(g(matrix(1:3, 2, 2)), warning = function(w) {
        square <<- function(x) x
        invokeRestart("muffleWarning")
    })
    stopifnot(identical(value, matrix(c(2, 5, 10, 2), 2)),
              identical(g(3), 4), counts(g)["runs"] == 1)
})

# A local calculation can read an earlier promise before the final
# expression reads its first operand. Keep this order through nested calls.
local({
    combine <- accelerate(function(a, b) {
        tmp <- a + 1
        b + tmp
    })
    outer <- accelerate(function(x, y) combine(x, y))
    g <- accelerate(function(x, y) outer(x, y) + 1)
    stopifnot(identical(g(2, 3), 7), counts(g)["runs"] == 1)
    result <- g({
        c <- function(...) 100
        2
    }, c(1, 2))
    stopifnot(identical(result, 104), counts(g)["runs"] == 1)
})

# A product used across a call, assignment or return rounds before the
# next operation, including on machines with fused multiply-add.
local({
    old <- options(accelerate.numeric.mode = "ordered")
    on.exit(options(old))
    multiply <- accelerate(function(x, y) x * y)
    offset <- accelerate(function(x) x - 1)
    calculate <- accelerate(function(x, y) {
        product <- x * y
        product - 1
    })
    for (f in list(function(x, y) multiply(x, y) - 1,
                   function(x, y) offset(x * y),
                   function(x, y) calculate(x, y))) {
        g <- accelerate(f)
        for (n in c(1L, 17L)) {
            x <- rep(1 + 2^-27, n)
            y <- rep(1 - 2^-27, n)
            stopifnot(identical(g(x, y), numeric(n)))
        }
        stopifnot(counts(g)["runs"] == 2)
    }
})
