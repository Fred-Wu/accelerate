# Run each installed version in a fresh session with R_LIBS set.
# Rscript --vanilla tools/benchmark-loop-versioning.R [results.csv]
library(accelerate)
options(accelerate.threads = 2L)
time <- function() as.numeric(Sys.time())
stats <- function(g) Reduce(`+`, accelerate:::loop_stats(g))
measure <- function(label, f, args) {
    expected <- do.call(f, args)
    start <- time()
    g <- accelerate(f)
    value <- do.call(g, args)
    first <- 1000 * (time() - start)
    mode <- getOption("accelerate.numeric.mode")
    if (mode == "strict") {
        stopifnot(identical(value, expected, num.eq = FALSE))
    } else {
        stopifnot(isTRUE(all.equal(value, expected, tolerance = 1e-10)))
    }
    before <- stats(g)
    start <- time()
    invisible(do.call(g, args))
    batch <- min(100L, ceiling(0.005 / max(time() - start, 1e-6)))
    counts <- stats(g) - before
    times <- replicate(9L, {
        start <- time()
        for (r in seq_len(batch)) invisible(do.call(g, args))
        1000 * (time() - start) / batch
    })
    stopifnot(counts["runs"] > 0, stats(g)["retries"] == 0)
    data.frame(mode, label, first_ms = first, compile_ms = 1000 * before[["compile_seconds"]],
               median_ms = median(times), simd = counts[["simd_elements"]],
               panels = counts[["packed_panels"]], tiles = counts[["reduction_tiles"]],
               workers = counts[["workers"]], runs = counts[["runs"]],
               shared = unname(counts["shared_panels"]))
}

grid <- function(update, combine) {
    step <- call(update, quote(s), call(combine, quote(x[i,k]), quote(y[k,j])))
    f <- eval(bquote(function(x, y, z) {
        for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
            s <- 1
            for (k in seq_len(nrow(y))) s <- .(step)
            z[i,j] <- s
        }
        z
    }))
    measure(paste("matrix", update, combine), f, list(x, t(y), z))
}

masked <- function(x, y, z, upper, scale) {
    for (j in seq_len(ncol(z))) {
        lo <- 1L
        hi <- nrow(z)
        if (upper) hi <- j else lo <- j
        for (k in seq_len(ncol(x))) if (y[j,k] != 0) {
            a <- scale * y[j,k]
            for (i in lo:hi) z[i,j] <- z[i,j] + x[i,k] * a
        }
    }
    z
}

split <- function(x, y, z, a, b) {
    for (j in seq_len(ncol(z))) {
        t <- a * y[j,j]
        for (i in seq_len(nrow(z))) z[i,j] <- b * z[i,j] + t * x[i,j]
        for (k in seq_len(j - 1L)) {
            t <- a * y[j,k]
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
        }
        if (j < ncol(z)) for (k in (j + 1L):ncol(z)) {
            t <- a * y[k,j]
            for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
        }
    }
    z
}

two <- function(x, y, z) {
    for (j in seq_len(ncol(z))) for (i in seq_len(j)) {
        s <- 0
        r <- 0
        for (k in seq_len(nrow(x))) {
            s <- s + x[k,i] * y[k,j]
            r <- r + y[k,i] * x[k,j]
        }
        z[i,j] <- s + r
    }
    z
}

sweep <- function(a, b, z, alpha) {
    for (j in seq_len(ncol(z))) for (k in seq_len(nrow(z))) {
        t <- alpha * b[k,j]
        s <- 0
        for (i in seq_len(k - 1L)) {
            z[i,j] <- z[i,j] + t * a[i,k]
            s <- s + b[i,j] * a[i,k]
        }
        z[k,j] <- t * a[k,k] + alpha * s
    }
    z
}

pivot <- function(a, b) {
    for (j in seq_len(ncol(b))) for (k in nrow(b):1L) if (b[k,j] != 0) {
        b[k,j] <- b[k,j] / a[k,k]
        for (i in seq_len(k - 1L)) b[i,j] <- b[i,j] - b[k,j] * a[i,k]
    }
    b
}

triangle <- function(x, y, z, step) {
    for (j in seq_len(ncol(z))) for (i in seq.int(1L, j, by = step)) {
        s <- 0
        for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[k,j]
        z[i,j] <- s
    }
    z
}

direct.triangle <- function(x, y, z) {
    for (i in seq_len(nrow(z))) for (j in seq_len(i)) for (k in seq_len(ncol(x)))
        z[i,j] <- z[i,j] + x[i,k] / y[k,j]
    z
}

layout.guard <- function(x, y, z) {
    for (i in seq_len(nrow(z))) for (j in seq_len(ncol(z))) {
        s <- 0
        for (k in seq_len(nrow(y))) {
            if (nrow(x) == nrow(z) & ncol(x) == nrow(y)) s <- s + x[i,k] / y[k,j]
            else s <- s + x[k,i] / y[k,j]
        }
        z[i,j] <- s
    }
    z
}

store.guard <- function(x, y, z, w, first) {
    for (j in seq_len(ncol(y))) for (i in seq_len(nrow(x))) for (k in seq_len(ncol(x)))
        if (first) z[i,j] <- z[i,j] + x[i,k] / y[k,j] else
            w[i,j] <- w[i,j] - x[i,k] / y[k,j]
    list(z, w)
}

scaled.window <- function(x, y, z, a) {
    for (j in seq_len(ncol(y))) for (i in seq_len(nrow(x))) {
        s <- z[i+1L,j+1L]
        for (k in seq_len(nrow(y))) s <- s + (a * x[i,k]) * y[k,j]
        z[i+1L,j+1L] <- s
    }
    z
}

column.edge <- function(a, z) {
    for (j in seq_len(ncol(z))) for (k in seq_len(j - 1L)) if (a[k,j] != 0)
        for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + a[k,j] * z[i,k]
    z
}

counted.triangle <- function(x, y, z) {
    for (j in seq_len(ncol(z))) {
        i <- j
        while (i <= nrow(z)) {
            s <- 0
            for (k in seq_len(ncol(x))) s <- s + x[i,k] / y[k,j]
            z[i,j] <- s
            i <- i + 1L
        }
    }
    z
}

seeded <- function(x, y, z, alpha) {
    for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
        s <- alpha * z[i,j]
        for (k in seq_len(ncol(x))) s <- s + x[i,k] * y[k,j]
        z[i,j] <- s
    }
    z
}

runtime.step <- function(x, y, z, step) {
    for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z)))
        for (k in seq.int(1L, ncol(x), by = step))
            z[i,j] <- z[i,j] + x[i,k] * y[k,j]
    z
}

guarded.panel <- function(x, y, z, enabled, limit) {
    if (!length(z)) return(z)
    if (!enabled) return(z)
    if (abs(x[1L, 1L]) <= limit) return(z)
    scale <- 1 / x[1L, 1L]
    for (j in seq_len(ncol(z))) for (k in seq_len(ncol(x))) {
        t <- scale * y[k,j]
        for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] - t * x[i,k]
    }
    z
}

panel <- function(x, y, z, alpha) {
    for (j in seq_len(ncol(z))) for (k in seq_len(ncol(x))) {
        t <- alpha * y[k,j]
        for (i in seq_len(nrow(z))) z[i,j] <- z[i,j] + t * x[i,k]
    }
    z
}

gather <- function(a, z, forward) {
    m <- nrow(z)
    first <- if (forward) 1L else m
    last <- if (forward) m else 1L
    for (j in seq_len(ncol(z))) for (k in first:last) {
        u <- z[k,j]
        if (forward) {
            for (i in seq_len(k-1L)) u <- u - a[i,k] * z[i,j]
        } else if (k < m) {
            for (i in (k + 1L):m) u <- u - a[i,k] * z[i,j]
        }
        z[k,j] <- u / a[k,k]
    }
    z
}

columns <- function(a, b) {
    for (j in seq_len(ncol(b))) {
        lo <- 1L
        hi <- j - 1L
        if (lo <= hi) for (k in lo:hi) if (a[k,j] != 0)
            for (i in seq_len(nrow(b))) b[i,j] <- b[i,j] - a[k,j] * b[i,k]
        t <- 1 / a[j,j]
        for (i in seq_len(nrow(b))) b[i,j] <- t * b[i,j]
    }
    b
}

narrow <- function(x, z, flip) {
    for (j in seq_len(ncol(z))) {
        if (flip) a <- x[1L,j] else a <- x[j,1L]
        for (i in seq_len(j)) z[i,j] <- z[i,j] + a * x[i,1L]
    }
    z
}

fold <- function(x, limit) {
    s <- 0
    for (i in seq_along(x)) {
        v <- abs(x[i])
        if (v < limit) s <- s + v * v
    }
    s
}

guarded <- function(x, y, z, flip) {
    j <- 1L
    while (j <= ncol(z)) {
        for (i in seq_len(nrow(z))) {
            s <- 1
            for (k in seq_len(nrow(y)))
                if (flip) s <- s + x[i+1L,k] / y[k,j] else s <- s - x[i+1L,k] / y[k,j]
            z[i,j] <- s
        }
        j <- j + 1L
    }
    list(z, i, j, k, s)
}

chain <- function(x, y) {
    a <- x + y
    a <- a * 2
    a <- a - y
    a + x
}

signed <- function(x) {
    s <- 1
    for (i in seq_along(x)) if (0 < x[i]) s <- s + x[i] else s <- s - x[i]
    s
}

series <- function(x, y, z, w) {
    for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
        s <- 0
        t <- 1
        u <- w[i,j]
        for (k in seq.int(ncol(x), 2L, by = -2L)) {
            s <- s + x[i,k] * y[j,k]
            t <- t - x[i,k] / y[j,k]
            u <- u + (x[i,k] + y[j,k])
        }
        z[i,j] <- s + t + u
        w[i,j] <- u - s
    }
    list(z, w, s, t, u, i, j, k)
}
steps <- function(x, y, z) {
    for (k in seq.int(2L, ncol(x), by = 2L)) for (i in seq.int(nrow(z), 1L, by = -2L))
        for (j in seq.int(2L, ncol(z), by = 2L)) z[i,j] <- z[i,j] + x[i,k] * y[j,k]
    list(z, i, j, k)
}
ints <- function(x, y, z) {
    for (j in seq_len(ncol(z))) for (i in seq_len(nrow(z))) {
        s <- 0L
        for (k in seq_len(ncol(x))) s <- s + x[i,k] * y[j,k]
        z[i,j] <- s
    }
    list(z, i, j, k, s)
}
mapped <- function(x, y, z) {
    for (i in seq_along(x)) y[i] <- x[i] + 1
    for (i in seq_along(x)) z[i] <- y[i] * 2
    for (i in seq_along(x)) x[i] <- z[i] + y[i]
    list(x, y, z, i)
}
three <- function(x, y, z) {
    for (j in seq_len(ncol(z))) for (k in seq_len(ncol(x)))
        for (i in seq_len(nrow(z)))
            z[i,j] <- z[i,j] + x[i,k] * y[j,k] - y[i,k] * x[j,k] + x[i,k] * x[j,k]
    list(z, i, j, k)
}

xi <- matrix(rep(-3L:3L, length.out = 113L^2), 113L)
zi <- matrix(0L, 113L, 113L)
n <- 113L
x <- matrix(1 + seq_len(n * n) %% 7 / 32, n)
y <- matrix(0.5 + seq_len(n * n) %% 5 / 32, n)
z <- matrix(1, n, n)
a <- x / n + diag(n)
sparse <- y
sparse[17L,23L] <- 0
rhs <- y[,1:64]
v <- sin(seq_len(1048576L))
tall <- matrix(sin(seq_len(397L * 64L)), 397L)
wide <- matrix(cos(seq_len(64L * 251L)), 64L)
panel.output <- matrix(-0, 397L, 251L)
coeff <- matrix(sin(seq_len(397L^2)) / 397, 397L) + diag(397L)
ops <- c("+", "-", "*", "/")
results <- do.call(rbind, lapply(c("strict", "ordered", "relaxed"), function(mode) {
    options(accelerate.numeric.mode = mode)
    cases <- expand.grid(ops, ops, stringsAsFactors = FALSE)
    rbind(do.call(rbind, Map(grid, cases[[1L]], cases[[2L]])),
          measure("dense", masked, list(x, y, z, TRUE, 0.7)),
          measure("masked", masked, list(x, sparse, z, TRUE, 0.7)),
          measure("split diagonal", split, list(x, y, z, 0.3, -0.7)),
          measure("two sums", two, list(x, y, z)),
          measure("mixed", sweep, list(a, x, z, 1.25)),
          measure("pivot", pivot, list(a, rhs)),
          measure("scaled seed", seeded, list(x, y, z, 0.5)),
          measure("runtime unit step", runtime.step, list(x, y, z, 1L)),
          measure("triangle stride", triangle, list(x, y, z, 1L)),
          measure("counted triangle", counted.triangle, list(x, y, z)),
          measure("direct triangle", direct.triangle, list(x, y, z)),
          measure("layout guard", layout.guard, list(x, y, z)),
          measure("store guard", store.guard, list(x, y, 0, z, FALSE)),
          measure("scaled window", scaled.window, list(x, y, matrix(1, n+2L, n+2L), -0.75)),
          measure("column edge", column.edge, list(a, z)),
          measure("small guarded panel", guarded.panel,
                  list(x[1:8,1:8], y[1:8,1:8], z[1:8,1:8], TRUE, 0)),
          measure("wide guarded panel", guarded.panel,
                  list(tall, cbind(wide, wide, wide), matrix(0, 397L, 753L), TRUE, 0)),
          measure("short depth", panel, list(tall, wide, panel.output, -0.7)),
          measure("long depth", panel, list(t(tall), tall, matrix(0,64L,64L), 0.5)),
          measure("long gather", gather, list(coeff, tall, TRUE)),
          measure("reverse gather", gather, list(coeff, tall, FALSE)),
          measure("long scatter", pivot, list(coeff, tall)),
          measure("shared rows", sweep, list(coeff, tall, tall, 1.25)),
          measure("columns", columns, list(a, t(rhs))),
          measure("narrow", narrow, list(x[,1L,drop = FALSE], z, FALSE)),
          measure("uniform", fold, list(v, 2)),
          measure("mixed values", fold, list(v, 0.7)),
          measure("three reductions", series, list(x, y, z, z)),
          measure("three terms", three, list(x, y, z)),
          measure("stepped axes", steps, list(x, y, z)),
          measure("integer product", ints, list(xi, xi, zi)),
          measure("counted offset", guarded, list(rbind(x, x[1L,]), y, z, TRUE)),
          measure("short passes", mapped, list(v[1:4096], v[1:4096], v[1:4096])),
          measure("two arms", signed, list(v)),
          measure("private local", chain, list(v, v)),
          measure("adjacent passes", mapped, list(v, v, v)))
}))
print(results, row.names = FALSE, digits = 4L)
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
