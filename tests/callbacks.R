library(accelerate)

# The user's ordinary function is called from the generated loop for
# every input. Require positive execution counters as well as equality.
each <- function(x, fun) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- fun(x[i])
    y
}
each_fast <- accelerate(each)
twice <- function(z) 2 * z + 1
original <- body(twice)
values <- c(3, -2, 0, NA_real_, NaN, Inf, -Inf)
stopifnot(identical(each_fast(values, twice), each(values, twice)),
          identical(body(twice), original))
counts <- accelerate:::loop_stats(each_fast)[[1L]]
stopifnot(counts["kernels"] == 1, counts["runs"] == 1, counts["retries"] == 0,
          counts["iterations"] == length(values), counts["direct"] == length(values))

# Named functions and function arguments use the current binding. A
# replacement that observes promises must leave the native loop entirely.
direct_call <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- twice(x[i])
    list(y, i)
}
direct_fast <- accelerate(direct_call)
stopifnot(identical(direct_fast(values), direct_call(values)),
          accelerate:::loop_stats(direct_fast)[[1L]]["direct"] == length(values))
seen <- integer()
twice <- function(z) {
    seen <<- c(seen, parent.frame()$i)
    stopifnot(identical(substitute(z), quote(x[i])))
    z - 1
}
stopifnot(identical(direct_fast(c(2, 3)), list(c(1, 2), 2L)),
          identical(seen, 1:2))
counts <- accelerate:::loop_stats(direct_fast)[[1L]]
stopifnot(counts["runs"] == 1, counts["iterations"] == length(values),
          counts["direct"] == length(values))
stopifnot(identical(direct_fast(numeric()), list(numeric(), NULL)),
          identical(unserialize(serialize(each_fast, NULL))(values, identity), values))

local({
    helper <- function(z) z + 1
    check <- accelerate(function(x, fn) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- fn(x[i])
        helper <<- function(z) 0
        list(y, fn(5))
    })
    stopifnot(identical(check(c(1, 2), helper), list(c(2, 3), 6)))
})

# Re-entering the same plan cannot borrow or overwrite the outer call.
reenter <- function(z) each_fast(c(z, z + 1), identity)[2L]
stopifnot(identical(each_fast(c(1, 2), reenter), c(2, 3)))
stopifnot(identical(each_fast(values, stats::pnorm), each(values, stats::pnorm)))

# Calls stay in the loop's frame with ordinary R promises and lookup.
map <- function(x, fun, ...) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- fun(x[i], ...)
    y
}
mapped <- accelerate(map)
stopifnot(identical(formals(mapped), formals(map)),
          identical(environment(mapped), environment(map)),
          identical(mapped(numeric(), stop("unused")), numeric()))

events <- list()
record <- function(value, extra) {
    frame <- parent.frame()
    stopifnot(identical(substitute(value), quote(x[i])))
    events[[length(events) + 1L]] <<- list(frame$i, value, frame$y)
    if (is.na(value)) return(0)
    value * 2
}
input <- c(3, NA, 6)
expected <- map(input, record, stop("unused argument"))
expected_events <- events
events <- list()
stopifnot(identical(mapped(input, record, stop("unused argument")), expected),
          identical(events, expected_events), length(events) == 3L)
stopifnot(is.null(accelerate:::loop_stats(mapped)), identical(body(mapped), body(map)))

# A callback can change the function binding and the next input.
replace <- function(value) {
    force(value)
    frame <- parent.frame()
    frame$fun <- function(value) value * 3
    frame$x[2] <- 10
    value
}
stopifnot(identical(mapped(c(2, 4, 5), replace), c(2, 30, 15)))
qualified <- function(x) {
    y <- numeric(length(x))
    for (i in seq_along(x)) y[i] <- stats::median(x[i], na.rm = FALSE)
    y
}
qualified_fast <- accelerate(qualified)
stopifnot(identical(qualified(input), qualified_fast(input)),
          is.null(accelerate:::loop_stats(qualified_fast)),
          identical(body(qualified_fast), body(qualified)))

# Capturing a promise can delay the actual read until after the loop.
capture <- function(x, fun) {
    result <- vector("list", length(x))
    for (i in seq_along(x)) result[[i]] <- fun(x[i])
    result
}
delay <- function(z) function() z
read_back <- function(fs) vapply(fs, function(f) f(), numeric(1))
stopifnot(identical(read_back(accelerate(capture)(input, delay)),
                    read_back(capture(input, delay))))

# Warnings, errors, on.exit and side effects must never be repeated.
events <- character()
fail <- function(v) {
    events <<- c(events, as.character(v))
    on.exit(events <<- c(events, "exit"))
    if (v == 1) warning("first")
    if (v == 2) stop("second")
    v
}
error <- tryCatch(withCallingHandlers(mapped(1:4, fail), warning = function(w) {
    events <<- c(events, conditionMessage(w))
    invokeRestart("muffleWarning")
}), error = conditionMessage)
stopifnot(identical(error, "second"),
          identical(events, c("1", "first", "exit", "2", "exit")),
          identical(mapped(1:3, function(x) x + 1), c(2, 3, 4)))

# Branches, local helpers, early return, and state shared across callbacks.
scan <- function(x, step) {
    i <- 0L
    s <- 0
    while (i < length(x)) {
        i <- i + 1L
        if (x[i] < 0) next
        s <- step(s, x[i])
        if (s > 10) return(list(i, s))
    }
    list(i, s)
}
step <- function(s, x) s * 2 + x
stopifnot(identical(accelerate(scan)(c(-1, 2, 3, 4, 5), step), list(4L, 18)))

repeat_loop <- function(x) {
    i <- 0L
    get_next <- function() x[i]
    repeat {
        i <- i + 1L
        if (get_next() == 0) break
    }
    i
}
stopifnot(identical(accelerate(repeat_loop)(c(1, 2, 0)), 3L))

# R can call different functions in each iteration. The numeric loop in
# the same body should compile once and pick up new data on each entry.
by_column <- function(x, functions) {
    result <- numeric(ncol(x))
    for (j in seq_len(ncol(x))) {
        s <- 0
        for (i in seq_len(nrow(x))) s <- s + x[i, j]
        result[j] <- functions[[j]](s)
    }
    result
}
cols <- accelerate(by_column)
fns <- list(function(z) z + 1, function(z) z / 2, function(z) z)
x <- matrix(1:12, 4)
stopifnot(identical(cols(x, fns), by_column(x, fns)))
counts <- accelerate:::loop_stats(cols)[[1L]]
stopifnot(counts["kernels"] == 1, counts["runs"] == 3, counts["retries"] == 0)

# A numeric guard can fail after an R effect. Only that inner loop can retry.
hits <- 0L
before <- function() hits <<- hits + 1L
retry <- accelerate(function(x) {
    y <- numeric(ncol(x))
    for (j in seq_len(ncol(x))) {
        before()
        s <- 0
        for (i in seq_len(nrow(x))) s <- s + x[i, j]
        y[j] <- s
    }
    y
})
stopifnot(identical(retry(matrix(c(1, 2, 3, NA), 2)), c(3, NA_real_)),
          hits == 2L, accelerate:::loop_stats(retry)[[1L]]["retries"] == 1)

# Native searches stop at each matching index. Callback changes to the
# next input must be visible, even when execution switches back to R.
selected <- function(x, fun) {
    y <- numeric(length(x))
    for (i in seq_along(x)) {
        if (x[i] > 0) y[i] <- fun(x[i])
    }
    list(y, i)
}
select_fast <- accelerate(selected)
x <- numeric(3000L)
x[c(500L, 1600L, 2900L)] <- c(5, 16, 29)
events <- integer()
change <- function(z) {
    frame <- parent.frame()
    events <<- c(events, frame$i)
    if (frame$i == 500L) {
        frame$x[1600L] <- 0
        frame$x[1900L] <- 19
    }
    if (frame$i == 1900L) frame$x[1901L] <- 20
    z * 2
}
expected <- selected(x, change)
events <- integer()
stopifnot(identical(select_fast(x, change), expected),
          identical(events, c(500L, 1900L, 1901L, 2900L)),
          accelerate:::loop_stats(select_fast)[[1L]]["runs"] == 3)
stopifnot(identical(select_fast(numeric(), stop("unused")), list(numeric(), NULL)),
          identical(select_fast(numeric(1000), stop("unused")), list(numeric(1000), 1000L)),
          identical(select_fast(1:5, identity), selected(1:5, identity)))

# A scan must keep the caller's bindings intact on every control path.
local({
    inspect <- function(x) {
        for (i in seq_along(x)) if (x[i] > 0) return(ls(all.names = TRUE))
        NULL
    }
    fast <- accelerate(inspect)
    for (at in c(1L, 2L, 600L, 1000L)) {
        values <- numeric(1000)
        values[at] <- 1
        stopifnot(identical(fast(values), inspect(values)))
    }
    stopifnot(accelerate:::loop_stats(fast)[[1L]]["runs"] > 0)
    observe <- function() sys.frame(-1L)$i
    first <- function(x) {
        for (i in seq_along(x)) if (x[i] > 0) return(observe())
    }
    found <- accelerate(first)
    stopifnot(identical(found(1), first(1)), identical(found(x), first(x)))
    capture <- function(x, fun) {
        for (i in seq_along(x)) if (x[i] > 0) {
            on.exit(fun())
            break
        }
        ls(all.names = TRUE)
    }
    seen <- NULL
    record <- function() seen <<- ls(parent.frame(), all.names = TRUE)
    expected <- capture(x, record)
    expected_exit <- seen
    seen <- NULL
    stopifnot(identical(accelerate(capture)(x, record), expected),
              identical(seen, expected_exit))
})

# A later bad condition must not run an earlier callback a second time.
x[1500L] <- NA_real_
events <- integer()
failure <- tryCatch({ select_fast(x, change); FALSE }, error = function(e) TRUE)
stopifnot(failure, identical(events, 500L),
          accelerate:::loop_stats(select_fast)[[1L]]["retries"] == 1)
x[1500L] <- 0

# A callback may throw or make a nested invocation of the same function.
events <- integer()
failure <- tryCatch(select_fast(x, function(z) {
    events <<- c(events, parent.frame()$i)
    if (z > 5) stop("failed")
    z
}), error = conditionMessage)
stopifnot(identical(failure, "failed"), identical(events, c(500L, 1600L)))
nested_call <- function(z) select_fast(c(1, 0), identity)[[1L]][1L] + z
stopifnot(identical(select_fast(x, nested_call), selected(x, nested_call)))

# A leading next, break, a changed index and a callback that resizes the
# sequence must all keep the original sequence and R control flow.
skip <- function(x, fun) {
    seen <- integer()
    for (i in seq_along(x)) {
        if (x[i] <= 0) next
        seen <- c(seen, i)
        if (fun(i)) break
        i <- -1L
    }
    list(seen, i)
}
skip_fast <- accelerate(skip)
resize <- function(index) {
    frame <- parent.frame()
    frame$x <- c(frame$x, 1)
    FALSE
}
stopifnot(identical(skip_fast(x, function(i) i == 1600L), list(c(500L, 1600L), 1600L)),
          identical(skip_fast(x, resize), skip(x, resize)))

# Ordinary function lookup applies to masked selectors and predicates.
masked <- local({
    seq_along <- function(x) rev(base::seq_along(x))
    function(x, fun) {
        out <- numeric()
        for (i in seq_along(x)) if (x[i] > 0) out <- c(out, fun(i))
        out
    }
})
stopifnot(identical(accelerate(masked)(x, identity), masked(x, identity)))
shadow <- selected
environment(shadow) <- list2env(list(`repeat` = function(...) stop("masked repeat")),
                               parent = environment(selected))
stopifnot(identical(accelerate(shadow)(x, identity), selected(x, identity)))
local({
    # Falling back to an unbraced loop must not introduce a call to `{`.
    `{` <- function(...) stop("masked brace")
    first <- function(x) for (i in seq_along(x)) if (x[i] > 0) return(i)
    fast <- accelerate(first)
    stopifnot(identical(fast(c(-1, 2)), 2L))
})
cutoff <- accelerate(function(x, threshold, fun) {
    for (i in seq_along(x)) if (x[i] > threshold) return(fun(i))
    NULL
})
stopifnot(identical(cutoff(x, 10, identity), 1600L),
          accelerate:::loop_stats(cutoff)[[1L]]["runs"] == 1,
          identical(cutoff(numeric(), stop("unused"), stop("unused")), NULL))

# One ordinary R call per iteration with state and two indexed arguments.
# Changing a closure must not reuse a stale function or result type.
local({
    run <- function(x, z, fn) {
        s <- 0
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            s <- fn(s, x[i], z[i])
            y[i] <- s
        }
        list(y, s, i)
    }
    update <- function(s, x, z) {
        next_s <- s + x
        if (next_s > z) s <- max(0, next_s - z) else s <- next_s
        s
    }
    add <- function(s, x, z) s + x + z
    fast <- accelerate(run)
    x <- c(2, 3, -1, 5)
    z <- c(3, 4, 3, 6)
    counts <- function() accelerate:::loop_stats(fast)[[1L]]
    stopifnot(identical(fast(x, z, update), run(x, z, update)),
              identical(fast(x, z, add), run(x, z, add)),
              counts()["runs"] == 2, counts()["direct"] == 2 * length(x),
              counts()["kernels"] == 1, counts()["retries"] == 0)

    # The helper's lexical bindings and the caller's promises are observable.
    seen <- integer()
    masked <- update
    environment(masked) <- list2env(list(max = function(a, b) {
        seen <<- c(seen, 1L)
        b + 1
    }), parent = environment(update))
    expected <- run(x, z, masked)
    times <- length(seen)
    seen <- integer()
    stopifnot(identical(fast(x, z, masked), expected), times > 0L,
              length(seen) == times, counts()["runs"] == 2)
    observe_step <- function(s, x, z) {
        stopifnot(identical(substitute(x), quote(x[i])),
                  identical(substitute(z), quote(z[i])))
        seen <<- c(seen, parent.frame()$i)
        s + x
    }
    seen <- integer()
    stopifnot(identical(fast(x, z, observe_step)[[1L]], cumsum(x)),
              identical(seen, seq_along(x)), counts()["runs"] == 2)
    stopifnot(identical(fast(numeric(), stop("unused"), stop("unused")),
                        list(numeric(), 0, NULL)))
})

# A direct helper can return a logical test, use a stats call, or be
# skipped by a branch. Count actual direct calls separately from iterations.
local({
    predicate <- function(x, cutoff) dnorm(x) >= cutoff
    filter <- function(x, cutoff) {
        out <- logical(length(x))
        for (i in seq_along(x)) {
            if (predicate(x[i], cutoff)) out[i] <- TRUE
        }
        out
    }
    x <- c(-1, 0, 2, 10)
    fast <- accelerate(filter)
    stopifnot(identical(fast(x, 0.24), filter(x, 0.24)),
              accelerate:::loop_stats(fast)[[1L]]["direct"] == length(x))
    transform <- function(x) x * 2
    subset <- function(x) {
        y <- numeric(length(x))
        for (i in seq_along(x)) {
            y[i] <- x[i]
            if (x[i] > 0) y[i] <- transform(x[i])
        }
        y
    }
    g <- accelerate(subset)
    stopifnot(identical(g(x), subset(x)))
    counts <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(counts["iterations"] == length(x), counts["direct"] == sum(x > 0))

    # A standalone loop resolves the same closure and leaves the index in R.
    y <- numeric(length(x))
    accelerate(for (i in seq_along(x)) y[i] <- transform(x[i]))
    stopifnot(identical(y, 2 * x), identical(i, length(x)))
})

# Precomputing an ignored, conditional or overwritten argument could force a
# promise before the enclosing function changes its source binding.
local({
    input <- 1
    run <- function(x, z, fn) {
        y <- numeric(length(x))
        for (i in seq_along(x)) y[i] <- fn(x[i], z)
        input <<- 5
        list(y, z)
    }
    fast <- accelerate(run)
    unused <- function(x, z) x
    conditional <- function(x, z) {
        if (x < 0) x <- z
        x
    }
    overwrite <- function(x, z) {
        z <- 1
        x + z
    }
    for (f in list(unused, conditional, overwrite)) {
        input <- 1
        expected <- run(c(1, 2), input, f)
        input <- 1
        stopifnot(identical(fast(c(1, 2), input, f), expected), expected[[2L]] == 5)
    }
    stopifnot(accelerate:::loop_stats(fast)[[1L]]["runs"] == 0)
})
