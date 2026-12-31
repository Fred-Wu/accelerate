library(accelerate)

counts <- function(g) accelerate:::loop_stats(g)[[1L]]
native <- function(f, ...) {
    g <- accelerate(f)
    inputs <- list(...)
    actual <- do.call(g, inputs)
    stopifnot(identical(actual, do.call(f, inputs), num.eq = FALSE),
              counts(g)["runs"] == 1, counts(g)["retries"] == 0)
    invisible(g)
}

# The same function accepts scalars, vectors and matrices of different sizes.
affine <- function(x, scale, shift = 0.5) {
    scaled <- x * scale
    scaled + shift
}
g <- accelerate(affine)
x <- as.double(1:6)
m <- matrix(x, 2, 3)
# Arithmetic can inherit attributes on the dimension vector itself.
# Leave this case to R and reuse the native plan for ordinary matrices.
annotated <- structure(x, dim = c(rows = 2L, columns = 3L))
shift <- accelerate(function(x) x + 1)
stopifnot(identical(shift(annotated), annotated + 1), counts(shift)["runs"] == 0,
          identical(shift(m), m + 1), counts(shift)["runs"] == 1)
dimensions <- function(z) {
    for (i in seq_along(z)) {
        rows <- nrow(z)
        cols <- ncol(z)
        z[i] <- z[i] * 2
    }
    list(z, rows, cols)
}
read_dims <- accelerate(dimensions)
stopifnot(identical(read_dims(m), dimensions(m)), counts(read_dims)["runs"] == 1,
          identical(read_dims(annotated), dimensions(annotated)), counts(read_dims)["runs"] == 1)
native(function(x, z) {
    for (i in seq_along(z)) z[i] <- x[i] + ncol(x)
    z
}, m, annotated)
before <- serialize(m, NULL)
for (input in list(2, x, m, matrix(x, 3, 2), matrix(1, 1, 1), numeric(),
                   matrix(numeric(), 0, 3), matrix(numeric(), 2, 0), x[1:3])) {
    stopifnot(identical(g(input, 2), affine(input, 2)))
}
stopifnot(identical(before, serialize(m, NULL)))

# R has read the first operand and resolved the outer operator when the
# second argument signals. A handler may change both bindings.
warning_case <- function(fast, mask) {
    add <- function(a, b) a + b
    if (fast) add <- accelerate(add)
    x <- 10
    withCallingHandlers(add(x, matrix(1:3, 2, 2)), warning = function(w) {
        x <<- 100
        if (mask) assign("+", function(a, b) 42, envir = environment(add))
        invokeRestart("muffleWarning")
    })
}
for (mask in c(FALSE, TRUE))
    stopifnot(identical(warning_case(FALSE, mask), warning_case(TRUE, mask)))

# Vector recycling and lazy argument evaluation in a conditional return.
local({
    f <- function(x, y, use) {
        if (use) {
            x = x + 1
            return(x * y)
        } else {
            y
        }
    }
    g <- accelerate(f)
    short <- c(1, 2)
    stopifnot(identical(g(short, m, TRUE), f(short, m, TRUE)),
              identical(g(stop("unused"), m, FALSE), m))
})

# Masked syntax must see the original right-hand side.
local({
    g <- accelerate(function(x) { a <- x + 1; a * 2 })
    captured <- NULL
    `<-` <- function(name, rhs) {
        captured <<- substitute(rhs)
        assign(as.character(substitute(name)), rhs, envir = parent.frame())
    }
    stopifnot(identical(g(x), (x + 1) * 2), identical(captured, quote(x + 1)))
})

# Scalars broadcast in either position. Vectors recycle down matrix columns.
combine <- function(x, y) x + y * 2
g <- accelerate(combine)
for (y in list(2, c(10, 20), c(10, 20, 30), x, m)) {
    stopifnot(identical(g(m, y), combine(m, y)),
              identical(g(y, m), combine(y, m)))
}
# m and m share a load. Independent inputs use the normal linear kernel.
stopifnot(counts(g)["runs"] == 10, counts(g)["kernels"] == 6)
native(function(x, y, z) (x + y) * z, 1:2, 1:4, 1:8)
native(function(x) x / length(x), m)
native(function(x) x * nrow(x) + ncol(x), m)
native(function(x) nrow(x) * ncol(x), m)
native(function(x) length(x), numeric())
native(function(x) length(x), 2)
native(function(x) { x <- x + 1L; x * x }, matrix(1:6, 3))
native(function(x, y) { y <- y + 1; y * x }, m, 3)
native(function(x, flip) if (flip) -x else x, m, TRUE)
native(function(x) if (length(x) > 1L) x + 1 else x - 1, m)

# Scalar promotion and R's storage mode apply to every output element.
native(function(x) x * 2L + 1L, matrix(1:6, 2))
native(function(x) +x, c(TRUE, FALSE))
native(function(x) x / 2L, 1:6)
native(function(x) !x, matrix(c(TRUE, FALSE), 1))
native(function(x) x > 1 & x <= 5, m)
native(function(x) xor(x > 2, x < 4), m)
native(function(x) abs(x) %% 3L, -6:6)
native(function(x) x %/% 2L, -6:6)
native(function(x) sqrt(x ^ 2 + 1), m)
native(function(x) stats::pnorm(x, mean = 2, sd = 0.5), m)
native(function(x) is.na(x) | is.infinite(x), matrix(c(NA, NaN, Inf, -Inf, 2, 0), 2))
native(function(x) is.finite(x), c(1L, NA_integer_, 3L))
native(function(x) -x, c(0, -0, Inf, -Inf))

# R retains its conditions, attributes and reduction / short-circuit semantics.
observe <- function(f, inputs) {
    warnings <- character()
    result <- withCallingHandlers(
        tryCatch(do.call(f, inputs), error = function(e) list(error = conditionMessage(e))),
        warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
    list(result, warnings)
}
fallback <- function(f, ...) {
    inputs <- list(...)
    g <- accelerate(f)
    stopifnot(identical(observe(g, inputs), observe(f, inputs), num.eq = FALSE),
              counts(g)["runs"] == 0)
}
fallback(combine, m, matrix(x, 3, 2))
fallback(combine, m, 1:4)
fallback(combine, 1:2, 1:3)
fallback(combine, matrix(1), x)
fallback(function(a, b, c) (a + b) * c, 1:2, 1:3, 1:6)
fallback(function(x) x + 1, setNames(x, letters[1:6]))
fallback(function(x) x + 1, matrix(x, 2, dimnames = list(c("a", "b"), NULL)))
fallback(function(x) x + 1L, c(1L, .Machine$integer.max))
native(function(x) x + 1, c(1, 2, NA, NaN))
fallback(function(x) x + 1L, c(1L, NA_integer_))
fallback(function(x) sqrt(x), matrix(c(1, 4, 9, -1), 2))
fallback(function(x) x + sqrt(-1), numeric())
fallback(function(x) if (x > 0) x else -x, x)
fallback(function(x) x > 1 && x < 5, x)
fallback(function(x) max(x, 0), m)
fallback(function(x) min(x, 0), m)
fallback(function(x) nrow(x), x)
for (measure in list(function(x) { y <- nrow(x); y + 1 },
                     function(x) { y <- ncol(x); y + 1 })) {
    f <- accelerate(measure)
    for (value in list(1L, 1:3, setNames(1:2, c("a", "b")), m))
        stopifnot(identical(f(value), measure(value)))
}
fallback(function(x, tail) pnorm(x, lower.tail = tail), x, c(TRUE, FALSE))
fallback(function(x, y) if (y) x else 0, m, FALSE)

# Reject unsupported numerical inputs before S3 dispatch. Keep ordinary
# arguments lazy and reuse the compiled code after a rejected call.
local({
    Ops.table_input <- function(...) stop("unexpected Ops dispatch")
    table <- data.frame(a = 1:3)
    custom <- structure(table, class = c("table_input", "data.frame"))
    square <- accelerate(function(x) x * x)
    f <- accelerate(function(x, y) square(x) + y)
    for (a in list(2L, 2.5, TRUE, 1:4, matrix(1:4, 2), matrix(1:4 / 3, 2))) {
        for (b in list(2L, 0.5, TRUE)) {
            before <- counts(f)["runs"]
            stopifnot(identical(f(a, b), a * a + b), counts(f)["runs"] == before + 1)
        }
    }
    before <- counts(f)
    reject <- function(expr) {
        message <- tryCatch({ force(expr); "" }, error = conditionMessage)
        stopifnot(startsWith(message, "Unsupported numerical input: "))
    }
    for (bad in list(table, custom, list(1), "a", factor("a"), as.Date("2020-01-01"),
                     array(1:6, c(1, 2, 3)), 1i, raw(1), NULL)) {
        reject(f(bad, 1))
        reject(f(2, bad))
    }
    reject(f(data.frame(x = 1), 2))
    add <- accelerate(function(x, y) x + y)
    later <- 1
    reject(add({ later <- custom; 2 }, later))
    # A numerical retry can run a warning handler before a later read.
    later <- 2
    warned <- accelerate(function(x, y) sqrt(x) + y)
    stopifnot(identical(warned(4, 2), 4))
    reject(withCallingHandlers(warned(-1, later), warning = function(w) {
        later <<- custom
        invokeRestart("muffleWarning")
    }))
    stopifnot(counts(warned)["retries"] == 1)
    stopifnot(identical(counts(f), before), identical(f(1:4, 0.5), (1:4)^2 + 0.5),
              counts(f)["kernels"] == before["kernels"])
    choose <- accelerate(function(use, x) if (use) x + 1 else 0)
    stopifnot(identical(choose(FALSE, table), 0), identical(choose(FALSE, stop("unused")), 0))
    reject(choose(TRUE, table))

    # Array assignments can run as separate statements. Their simple
    # branch tests still consume numerical inputs from the whole program.
    branch <- accelerate(function(x, y) {
        a <- x + 1
        if (y > 0) a else a + 1
    })
    for (x in list(2L, 1:3, matrix(1:4, 2L))) {
        reject(branch(x, data.frame(a = 2)))
        stopifnot(identical(branch(x, 0.5), x + 1))
    }
    skip <- accelerate(function(x, y, use) {
        a <- x + 1
        if (use && y > 0) a else a + 1
    })
    stopifnot(identical(skip(1:3, table, FALSE), 1:3 + 2))
    reject(skip(1:3, data.frame(a = 2), TRUE))

    # Checking a late argument must preserve the call in R's warning.
    root <- accelerate(function(x) sqrt(x))
    combined <- accelerate(function(x, y) sqrt(square(x) + y))
    stopifnot(identical(tryCatch(root(identity(-1)), warning = conditionCall), quote(sqrt(x))),
              identical(tryCatch(combined(1, identity(-3)), warning = conditionCall),
                        quote(sqrt(square(x) + y))))
})

# Failing in a later element cannot publish any partially filled result.
root <- accelerate(function(x) sqrt(x))
bad <- matrix(c(4, 9, 16, -1), 2)
copy <- serialize(bad, NULL)
stopifnot(identical(root(m), sqrt(m)),
          identical(observe(root, list(bad)), observe(sqrt, list(bad))),
          identical(copy, serialize(bad, NULL)),
          identical(root(x), sqrt(x)), counts(root)["runs"] == 2,
          counts(root)["kernels"] == 1, counts(root)["retries"] == 1)
fallback(function(x, digits) round(x, digits), numeric(), numeric())

# Inline constructors run once, in the same order as in the original call.
add <- accelerate(function(x, y) x + y)
stopifnot(identical(add(matrix(1:6, 2), c(1, 2)), matrix(1:6, 2) + c(1, 2)),
          counts(add)["runs"] == 1)
local({
    log <- character()
    value <- function(label) {
        log <<- c(log, label)
        1:3
    }
    stopifnot(identical(add(y = value("y"), x = value("x")), c(2L, 4L, 6L)),
              identical(log, c("x", "y")))
    x <- c(2, 3)
    change <- function() {
        x <<- c(8, 9)
        c(1, 1)
    }
    stopifnot(identical(add(x, change()), c(3, 4)), identical(x, c(8, 9)))
})
first <- accelerate(function(x, y) x * 2)
skip <- accelerate(function(x, y) if (x) 1 else y)
stopifnot(identical(first(1:2, stop("unused")), c(2, 4)),
          identical(skip(TRUE, stop("unused")), 1))
local({
    f <- accelerate(function(x, y) x + y)
    `+` <- function(x, y) x
    stopifnot(identical(f(m, stop("unused")), m), counts(f)["runs"] == 0)
})

# R resolves an operator before evaluating its arguments. Argument code can
# alter the binding for subsequent calls without affecting the current one.
local({
    f <- accelerate(function(x) x + 1)
    result <- f({ `+` <- function(a, b) a - b; c(1, 2) })
    stopifnot(identical(result, c(2, 3)), identical(f(c(1, 2)), c(0, 1)))
})
local({
    f <- accelerate(function(x) {
        y <- unbound_local + x
        unbound_local <- 2
        y
    })
    warned <- FALSE
    result <- withCallingHandlers(try(f(matrix(1:5, 2)), silent = TRUE),
        warning = function(w) {
            warned <<- TRUE
            invokeRestart("muffleWarning")
        })
    stopifnot(inherits(result, "try-error"), !warned)
})

# SIMD handles empty inputs, pairs and odd tails across changing dimensions.
local({
    packed <- R.version$arch %in% c("x86_64", "aarch64", "arm64")
    f <- function(x, y, scale) -(y - x)^2 / scale + 0.125
    g <- accelerate(f)
    elements <- 0
    inputs <- list(numeric(), matrix(numeric(), 0L, 4L), matrix(2, 1L, 1L),
                   c(1, 2), c(1, 2, 3), matrix(seq(0, 1, length.out = 15L), 3L),
                   matrix(as.double(1:20), 5L), as.double(1:1025))
    for (input in inputs) {
        y <- input + 0.75
        before <- serialize(input, NULL)
        stopifnot(identical(g(input, y, 3), f(input, y, 3), num.eq = FALSE),
                  identical(serialize(input, NULL), before))
        if (packed) elements <- elements + length(input) - length(input) %% 2
        stopifnot(counts(g)["simd_elements"] == elements)
    }
    stopifnot(counts(g)["runs"] == length(inputs), counts(g)["kernels"] == 1,
              counts(g)["unrolled_by_2"] == as.integer(packed),
              counts(g)["unrolled_by_4"] == 0)

    # Keep signs of zeros, infinities, tiny values and rounding at each
    # arithmetic operation, including a scalar on the left of a vector.
    h <- function(x, a) (a - x) / (-x)
    fast <- accelerate(h)
    values <- c(0, -0, .Machine$double.xmin, -.Machine$double.xmin, 0.5)
    stopifnot(identical(fast(values, 2), h(values, 2), num.eq = FALSE),
              counts(fast)["simd_elements"] == if (packed) 4 else 0)
    old_mode <- options(accelerate.numeric.mode = "strict")
    on.exit(options(old_mode))
    h <- function(x, a) x * a - 1
    fast <- accelerate(h)
    values <- rep(c(1 + 2^-27, 1 - 2^-27), length.out = 15L)
    scale <- 1 - 2^-27
    stopifnot(identical(fast(values, scale), h(values, scale), num.eq = FALSE),
              counts(fast)["unrolled_by_4"] == as.integer(packed),
              counts(fast)["unrolled_by_2"] == 0)

    # A missing value in either lane, in an earlier pair or in the scalar
    # tail invalidates the complete private result. A valid retry reuses code.
    ratio <- function(x, y) x / y
    fast <- accelerate(ratio)
    for (i in seq_len(7L)) {
        x <- y <- rep(1, 7L)
        if (i == 1L) x[i] <- NA_real_
        else if (i == 2L) x[i] <- NaN
        else x[i] <- y[i] <- 0
        stopifnot(identical(fast(x, y), ratio(x, y), num.eq = FALSE),
                  counts(fast)["simd_elements"] == 0, counts(fast)["retries"] == i)
    }
    x <- c(Inf, -Inf, 0, -0, 4, 1, 3)
    y <- rep(1, 7L)
    stopifnot(identical(fast(x, y), ratio(x, y), num.eq = FALSE),
              counts(fast)["kernels"] == 1, counts(fast)["runs"] == 1,
              counts(fast)["simd_elements"] == if (packed) 6 else 0)

    # Paired arithmetic keeps integer and logical results in R storage.
    x <- as.double(1:8)
    for (fn in list(function(x) x * 2 + 1, function(x) x > 2)) {
        fast <- accelerate(fn)
        stopifnot(identical(fast(x), fn(x)), counts(fast)["runs"] == 1,
                  counts(fast)["simd_elements"] == if (packed) 8 else 0)
    }
    for (fn in list(function(x) sqrt(x + 1),
                    function(x) if (length(x) > 3L) x + 1 else x - 1)) {
        fast <- accelerate(fn)
        stopifnot(identical(fast(x), fn(x)), counts(fast)["runs"] == 1,
                  counts(fast)["simd_elements"] == 0)
    }
    fast <- accelerate(function(x, y) x + y)
    y <- c(1, 2)
    stopifnot(identical(fast(x, y), x + y), identical(fast(1:8, 2L), 1:8 + 2L),
              counts(fast)["runs"] == 2, counts(fast)["simd_elements"] == if (packed) 16 else 0)
})

# Reassigning x must leave y intact even when both arguments share storage.
local({
    f <- function(x, y) {
        x <- x + 1
        x * y + y
    }
    g <- accelerate(f)
    a <- as.double(1:7)
    b <- a + 0
    stopifnot(identical(g(a, a), f(a, a)), identical(g(a, b), f(a, b)))
    b[1L] <- 37
    m <- matrix(as.double(1:15), 5, 3)
    stopifnot(identical(g(a, b), f(a, b)), identical(g(m, m), f(m, m)),
              identical(g(b, b), f(b, b)), identical(a, as.double(1:7)))

    # An aliased, recycled integer input shares its owner's cursor even
    # when the common length changes. NA must still cause a clean retry.
    h <- function(x, a, b) x + a - b
    fast <- accelerate(h)
    x <- matrix(1:12, 3L, 4L)
    for (v in list(1:3, 1:4, 1:6)) {
        stopifnot(identical(fast(x, v, v), h(x, v, v)))
    }
    stopifnot(counts(fast)["kernels"] == 1, counts(fast)["runs"] == 3)
    v <- c(1L, NA_integer_, 2L)
    stopifnot(identical(fast(x, v, v), h(x, v, v)), counts(fast)["retries"] == 1)
    a <- 1:3
    b <- 4:6
    stopifnot(identical(fast(x, a, b), h(x, a, b)), counts(fast)["runs"] == 4)
})

# Input sharing patterns cannot crowd the general traversal out of the
# cache. The general kernel can read each input from its original slot.
local({
    f <- function(a, b, c, d) a + b * c - d
    g <- accelerate(f)
    inputs <- lapply(1:4, function(i) seq(1, 10, length.out = 13L) + i)
    patterns <- list(c(1,1,1,1), c(1,1,1,2), c(1,1,2,1), c(1,1,2,2),
                     c(1,1,2,3), c(1,2,1,1), c(1,2,1,2), c(1,2,1,3),
                     c(1,2,3,4), c(1,2,3,1), c(1,1,1,1))
    for (ids in patterns) {
        args <- inputs[ids]
        stopifnot(identical(do.call(g, args), do.call(f, args), num.eq = FALSE))
    }
    stopifnot(counts(g)["runs"] == length(patterns))
})
