library(accelerate)

# Inspect the returned function before providing arguments or compiling a kernel.
report <- function(f, expected) {
    before <- accelerate:::loop_stats(f)
    info <- summary(f)
    out <- capture.output(printed <- withVisible(print(info)))
    label <- switch(expected, full = "Fully accelerated", partial = "Partially accelerated",
                    fallback = "R fallback")
    stopifnot(identical(info$coverage, expected),
              identical(out[1L], paste("Planned coverage:", label)),
              !any(grepl("<pointer:|scalar_result|needs_r|checked_fallback", out)),
              !printed$visible, identical(printed$value, info),
              identical(before, accelerate:::loop_stats(f)))
    info$parts
}

square <- accelerate(function(x) x * x)
parts <- report(square, "full")
stopifnot(identical(parts$plan, "Native"), identical(parts$code, "x * x"),
          accelerate:::loop_stats(square)[[1L]]["kernels"] == 0,
          identical(square(3), 9), identical(square(c(a = 3)), c(a = 9)),
          identical(report(square, "full"), parts))
# A whole-body plan includes its assignments. Its statement alternatives
# should never appear alongside it.
whole <- accelerate(function(x) {
    y <- square(x)
    y + 1
})
stopifnot(identical(report(whole, "full")$plan, "Native"))
mixed <- accelerate(function(x) {
    y <- rev(x)
    y * 2
})
parts <- report(mixed, "partial")
stopifnot(identical(parts$plan, c("R", "Native")),
          identical(parts$code, c("y <- rev(x)", "y * 2")),
          identical(mixed(1:3), c(6, 4, 2)))

# Right-align the labels. A change of evaluator within a statement keeps
# the same code column, including inside a branch.
shown <- accelerate(function(x) {
    z <- x^2
    print(z)
})
lines <- capture.output(print(summary(shown)))
stopifnot(identical(lines[3:5], c("     R  z <-", "Native  x^2", "     R  print(z)")))
branch <- accelerate(function(x) {
    if (length(x)) {
        z <- x^2
        print(z)
        return(x * 2)
    }
})
lines <- capture.output(print(summary(branch)))
stopifnot(identical(lines[3:8], c("     R  if (length(x))",
                                 "     R    z <-",
                                 "Native    x^2",
                                 "     R    print(z)",
                                 "     R    return",
                                 "Native    x * 2")))

# The placement of length(y) changes which value of y it reads.
outside <- accelerate(function(x) {
    y <- x
    y <- {
        z <- rev(x)
        sum(z)
    }
    length(y)
})
inside <- accelerate(function(x) {
    y <- x
    y <- {
        z <- rev(x)
        sum(z)
        length(y)
    }
})
lines <- capture.output(print(summary(outside)))
stopifnot(identical(lines[3:8], c("     R  y <- x",
                                 "     R  y <- {",
                                 "     R    z <- rev(x)",
                                 "     R    sum(z)",
                                 "        }",
                                 "     R  length(y)")),
          identical(report(outside, "fallback")$depth, c(0L, 0L, 1L, 1L, 0L, 0L)),
          identical(report(inside, "fallback")$depth, c(0L, 0L, 1L, 1L, 1L, 0L)),
          identical(outside(1:3), 1L), identical(inside(1:3), 3L))
blocks <- accelerate(function(x) {
    return({
        y <- {
            z <- rev(x)
            z * 2
        }
        sum(y)
    })
})
parts <- report(blocks, "partial")
stopifnot(identical(parts$plan, c("R", "R", "R", "Native", "", "R", "")),
          identical(parts$code, c("return({", "y <- {", "z <- rev(x)", "z * 2", "}", "sum(y)", "})")),
          identical(parts$depth, c(0L, 1L, 2L, 2L, 1L, 1L, 0L)),
          identical(blocks(1:3), 12))

plain <- function(x = stop("unused")) sum(x)
attr(plain, "label") <- "total"
total <- accelerate(plain)
stopifnot(is.function(total), identical(asS3(total), plain), !is.object(plain),
          identical(report(total, "fallback")$code, "sum(x)"),
          identical(total(1:3), 6L), length(capture.output(print(total))) == 2L)
captured <- accelerate(function(x) quote(x + 1))
stopifnot(identical(report(captured, "fallback")$code, "quote(x + 1)"))
# Generated code can embed a callable object directly, including as an argument.
direct <- accelerate(eval(bquote(function(x) .(square)(x))))
mapped <- accelerate(eval(bquote(function(x) lapply(x, .(square)))))
functions <- I(list(square))
embedded <- accelerate(eval(bquote(function(x) lapply(.(functions), function(f) f(x)))))
stopifnot(grepl("<accelerated function>", report(direct, "fallback")$code),
          grepl("<accelerated function>", report(mapped, "fallback")$code),
          grepl("<accelerated function>", report(embedded, "fallback")$code),
          identical(embedded(3), list(9)), identical(functions, I(list(square))),
          identical(direct(3), 9), identical(mapped(1:2), list(1L, 4L)))
operation <- methods::setClass("SummaryOperation", slots = c(f = "function"))
op <- operation(f = square)
slotted <- accelerate(eval(bquote(function(x) lapply(x, .(op)@f))))
stopifnot(grepl("<S4 object>", report(slotted, "fallback")$code),
          identical(slotted(3), list(9)))
generated <- function(x) NULL
body(generated) <- structure(quote(sum(x)), class = "custom_call")
wrapped <- accelerate(generated)
`[[.custom_call` <- function(...) stop("inspection called a user method")
stopifnot(identical(summary(wrapped)$parts$code, "sum(x)"),
          identical(body(wrapped), body(generated)))
rm(`[[.custom_call`)
tagged <- function(x) {
    y <- x * 2
    sum(y)
}
names(body(tagged)) <- c("", "stringsAsFactors", "make.row.names")
parts <- report(accelerate(tagged), "partial")
stopifnot(identical(parts$plan, c("R", "Native", "R")),
          identical(parts$code, c("y <-", "x * 2", "sum(y)")))
local({
    `for` <- `while` <- identity
    `repeat` <- sum
    `if` <- sum
    first <- accelerate(function(x) `for`(x))
    second <- accelerate(function(x) `while`(x))
    last <- accelerate(function(x) `repeat`(x, 2))
    many <- accelerate(function(x) `if`(x, 1, 2, x * 2))
    negation <- accelerate(function(x) `!`(x, 2))
    definition <- accelerate(function(x) `function`(x, 2))
    `!` <- `function` <- sum
    inputs <- report(many, "partial")
    stopifnot(identical(report(first, "fallback")$code, "(`for`)(x)"),
              identical(report(second, "fallback")$code, "(`while`)(x)"),
              identical(report(last, "fallback")$code, "(`repeat`)(x, 2)"),
              identical(report(negation, "fallback")$code, "(`!`)(x, 2)"),
              identical(report(definition, "fallback")$code, "(`function`)(x, 2)"),
              identical(negation(3), 5), identical(definition(3), 5),
              identical(inputs$code[inputs$plan == "Native"], "x * 2"), identical(many(3), 12),
              identical(first(5), 5), identical(second(5), 5), identical(last(5), 7))
})
saved <- unserialize(serialize(square, NULL))
stopifnot(identical(report(saved, "fallback")$code, "x * x"), identical(saved(3), 9))

# Check the plan boundaries of the same sampler with and without progress
# reporting. Inspection must leave both random draws and messages untouched.
sampler <- function(x, n, step = 0.2) {
    draws <- numeric(n)
    mu <- mean(x)
    accepted <- 0L
    for (i in seq_len(n)) {
        proposal <- rnorm(1, mu, step)
        log_ratio <- 0
        for (j in seq_along(x)) {
            log_ratio <- log_ratio + (x[j] - mu)^2 - (x[j] - proposal)^2
        }
        if (log(runif(1)) < log_ratio / 2) {
            mu <- proposal
            accepted <- accepted + 1L
        }
        draws[i] <- mu
    }
    list(draws = draws, acceptance = accepted / n)
}
set.seed(42)
seed <- .Random.seed
fast <- accelerate(sampler)
parts <- report(fast, "partial")
stopifnot(identical(parts$plan, c("R", "R", "R", "Native", "R")),
          startsWith(parts$code[4L], "for (i in seq_len(n))"),
          grepl("rnorm(1, mu, step)", parts$code[4L], fixed = TRUE))
body(sampler)[[5L]][[4L]][[7L]] <- quote(if (i %% 1000L == 0L) message("Iteration ", i))
progress <- accelerate(sampler)
parts <- report(progress, "partial")
stopifnot(identical(.Random.seed, seed),
          identical(parts$plan[parts$code == "for (i in seq_len(n))"], "R"),
          identical(parts$plan[grepl("rnorm", parts$code)], "R"),
          identical(parts$plan[grepl("message", parts$code)], "R"),
          sum(parts$plan == "Native") == 1L,
          identical(parts$depth[parts$plan == "Native"], 1L),
          startsWith(parts$code[parts$plan == "Native"], "for (j in seq_along(x))"),
          accelerate:::loop_stats(progress)[[1L]]["kernels"] == 0)

# Both fused passes belong to the primary plan. Each appears exactly once.
passes <- accelerate(function(x) {
    for (i in seq_along(x)) x[i] <- x[i] + 1
    for (i in seq_along(x)) x[i] <- x[i] * 2
})
parts <- report(passes, "full")
stopifnot(identical(parts$plan, c("Native", "Native")), all(startsWith(parts$code, "for")))
conditional <- accelerate(function(x) {
    if (x + 1 > 0) return(x * 2)
    sum(x)
})
parts <- report(conditional, "partial")
stopifnot(identical(parts$code[parts$plan == "Native"], c("x + 1 > 0", "x * 2")),
          identical(parts$depth, c(0L, 0L, 1L, 1L, 0L)))
for (f in list(function(x) x + NA_real_, function(x) x + NaN,
               function(x) for (i in seq_along(x)) x[i] <- NA_real_)) {
    parts <- report(accelerate(f), "fallback")
    stopifnot(all(parts$plan == "R"))
}
missing_value <- accelerate(function(x) {
    y <- x + NA_real_
    y * 2
})
parts <- report(missing_value, "partial")
stopifnot(identical(parts$plan, c("R", "Native")),
          identical(parts$code, c("y <- x + NA_real_", "y * 2")))

# No native export, helper or user-provided default is evaluated for display.
nested <- accelerate(function(x) .Call(unbound_symbol, x) + 1)
parts <- report(nested, "partial")
stopifnot(identical(parts$plan, c("Native", "R")),
          identical(parts$code[2L], ".Call(unbound_symbol, x)"))
guard <- accelerate(function(x) {
    if (.Call(unbound_symbol, x) > 0) x * 2 else x * 3
})
parts <- report(guard, "partial")
stopifnot(identical(parts$plan, c("R", "Native", "R", "Native", "R", "Native")),
          identical(parts$depth, c(0L, 0L, 0L, 1L, 0L, 1L)))
callback <- accelerate(function(x, fun = stop("unused")) {
    for (i in seq_along(x)) x[i] <- fun(x[i])
})
stopifnot(grepl("compatible", report(callback, "full")$note))
