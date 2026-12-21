library(accelerate)

# A console call executes once in the caller, including writes to new names.
x <- c(2, 4, -1, 6)
y <- numeric(length(x))
old <- y
result <- withVisible(accelerate(for (i in seq_along(x)) {
    tmp <- x[i] * 2
    y[i] <- tmp + 1
}))
stopifnot(identical(result, list(value = NULL, visible = FALSE)),
          identical(old, numeric(4)), identical(y, 2 * x + 1),
          identical(i, 4L), identical(tmp, 12))

# Inspect the plan used by the same standalone evaluation path.
s <- 0
code <- accelerate:::prepare_loop(quote(for (v in x) s <- s + v), NULL, environment())
stopifnot(identical(code[[1L]], accelerate:::dispatch_loop))
eval(code, envir = environment())
stopifnot(identical(s, sum(x)), identical(v, 6),
          identical(accelerate:::stats(code[[2L]])[1:3], c(1, 1, 0)))

# Setup, multiple loops, control transfers and the block value follow R rules.
block <- withVisible(accelerate({
    total <- 0
    for (j in seq_along(x)) {
        if (x[j] < 0) next
        if (x[j] > 5) break
        total <- total + x[j]
    }
    for (k in 3:1) total <- total + k
    total
}))
stopifnot(identical(block, list(value = 12, visible = TRUE)),
          identical(total, 12), identical(j, 4L), identical(k, 1L))
accelerate({
    if (TRUE) for (k in seq_along(x)) y[k] <- x[k]
})
stopifnot(identical(y, x))

# A standalone block shares the calling function's return target.
early <- function(hide) {
    accelerate(for (i in 1:3) {
        if (i == 2L) {
            if (hide) return(invisible(i))
            return(i)
        }
    })
    99L
}
guarded <- function(x) {
    accelerate({
        for (i in seq_along(x)) if (x[i] > 0) return(i)
    })
    99L
}
stopifnot(identical(withVisible(early(FALSE)), withVisible(2L)),
          identical(withVisible(early(TRUE)), withVisible(invisible(2L))),
          identical(guarded(c(0, 0, 1)), 3L), identical(guarded(c(0, 0)), 99L))

local({
    counts <- 0:4
    p <- numeric(length(counts))
    accelerate(for (i in seq_along(counts)) {
        p[i] <- stats::dpois(counts[i], 2) * choose(4, counts[i])
    })
    stopifnot(identical(p, dpois(counts, 2) * choose(4, counts)), identical(i, 5L))
})

empty <- numeric()
accelerate(for (i in seq_along(empty)) stop("unreachable"))
stopifnot(is.null(i))

# R fallback sees the original data after a native retry.
bad <- c(2, NA_real_, 3)
out <- c(1, 2, 3)
accelerate(for (i in seq_along(bad)) out[i] <- out[i] + bad[i])
stopifnot(identical(out, c(3, NA_real_, 6)), identical(i, 3L))

# Evaluate a sequence only once and keep a callback's writes on error.
calls <- 0L
sequence <- function() {
    calls <<- calls + 1L
    2:4
}
accelerate(for (i in sequence()) calls <- calls + i)
stopifnot(identical(calls, 10L))
seen <- integer()
record <- function(i) {
    seen <<- c(seen, i)
    if (i == 2L) stop("second item")
}
err <- tryCatch(accelerate(for (i in seq_along(x)) record(i)), error = conditionMessage)
stopifnot(identical(err, "second item"), identical(i, 2L), identical(seen, 1:2))

# A guarded callback must leave only the user's bindings behind on error.
seen <- integer()
err <- tryCatch(accelerate(for (i in seq_along(x)) {
    if (x[i] > 0) record(i)
}), error = conditionMessage)
stopifnot(identical(err, "second item"), identical(i, 2L), identical(seen, 1:2),
          !exists(".accelerate_cursor", inherits = FALSE))

hits <- numeric(1000)
hits[c(500, 995)] <- 1
seen <- integer()
accelerate(for (i in seq_along(hits)) if (hits[i] > 0) record(i))
stopifnot(identical(seen, c(500L, 995L)), identical(i, 1000L),
          !exists(".accelerate_cursor", inherits = FALSE))

# A local execution must not accidentally update the global workspace.
local({
    x <- c(1, 3)
    y <- numeric(2)
    accelerate(for (i in seq_along(x)) y[i] <- x[i] * 3)
    stopifnot(identical(y, c(3, 9)), identical(i, 2L))
})
stopifnot(identical(y, x))

# A function-producing expression still returns an accelerated function.
factory <- function() function(x) {
    ans <- 0
    for (v in x) ans <- ans + v
    ans
}
g <- accelerate({ factory() })
stopifnot(identical(g(x), sum(x)), accelerate:::loop_stats(g)[[1L]]["runs"] == 1)
