# Run each installed build separately with R_LIBS and Rscript --vanilla.
library(accelerate)
options(accelerate.numeric.mode = "relaxed", accelerate.threads = 2L)

update <- function(a, x, y, scale, beta, transpose, upper) {
    for (j in seq_len(ncol(a))) {
        last <- nrow(a)
        if (upper) last <- j
        if (beta == 0) {
            for (i in seq_len(last)) a[i,j] <- 0
        } else if (beta != 1) {
            for (i in seq_len(last)) a[i,j] <- beta * a[i,j]
        }
        if (scale != 0) {
            for (k in seq_len(ncol(x))) {
                if (transpose) v <- scale * y[j,k] else v <- scale * y[k,j]
                for (i in seq_len(last)) a[i,j] <- a[i,j] + v * x[i,k]
            }
        }
    }
    a
}

rank <- function(a, x, y, scale) {
    for (j in seq_len(ncol(a)))
        for (k in seq_len(ncol(x)))
            if (x[j,k] != 0 || y[j,k] != 0) {
                u <- y[j,k] / scale
                v <- x[j,k] / scale
                for (i in seq_len(j)) a[i,j] <- a[i,j] + x[i,k] * u + y[i,k] * v
            }
    a
}

measure <- function(label, f, args, expected) {
    g <- accelerate(f)
    stats <- function() Reduce("+", accelerate:::loop_stats(g))
    start <- as.numeric(Sys.time())
    value <- do.call(g, args)
    first <- 1000 * (as.numeric(Sys.time()) - start)
    stopifnot(isTRUE(all.equal(value, expected, tolerance = 1e-10)))
    before <- stats()
    times <- replicate(15L, {
        start <- as.numeric(Sys.time())
        do.call(g, args)
        1000 * (as.numeric(Sys.time()) - start)
    })
    delta <- (stats() - before) / length(times)
    stopifnot(delta["kernels"] == 0, delta["retries"] == 0, delta["runs"] > 0)
    data.frame(label, first_ms = first, median_ms = median(times),
               panels = delta[["packed_panels"]], workers = delta[["workers"]])
}

set.seed(43)
n <- 512L
a <- matrix(runif(n*n), n)
cases <- list()
for (k in c(64L, 512L)) {
    x <- matrix(runif(n*k), n)
    y <- matrix(runif(n*k), k)
    for (tr in c(FALSE, TRUE)) for (upper in c(FALSE, TRUE)) {
        z <- -0.5 * a + x %*% (1.25 * y)
        if (upper) z[lower.tri(z)] <- a[lower.tri(a)]
        cases[[length(cases)+1L]] <- measure(paste("update", k, tr, upper), update,
            list(a, x, if (tr) t(y) else y, 1.25, -0.5, tr, upper), z)
    }
    b <- t(y)
    z <- a + tcrossprod(x, b/1.25) + tcrossprod(b, x/1.25)
    z[lower.tri(z)] <- a[lower.tri(a)]
    cases[[length(cases)+1L]] <- measure(paste("rank", k), rank, list(a,x,b,1.25), z)
}
print(do.call(rbind, cases), row.names = FALSE)

broadcast <- function(a, x, y, scale) {
    for (j in seq_len(ncol(a)))
        for (k in seq_along(y)) {
            v <- scale * y[k]
            for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k] * v
        }
    a
}
row_rank <- function(a, x, y, scale) {
    for (i in seq_len(nrow(a)))
        for (k in seq_len(ncol(x))) {
            u <- y[i,k] / scale
            v <- x[i,k] / scale
            for (j in seq_len(ncol(a))) a[i,j] <- a[i,j] + x[j,k] * u + y[j,k] * v
        }
    a
}
v <- y[,1L]
print(rbind(measure("broadcast", broadcast, list(a,x,v,2), a + drop(x %*% (2*v))),
            measure("row rank", row_rank, list(a,x,b,1.25),
                    a + tcrossprod(b/1.25, x) + tcrossprod(x/1.25, b))),
      row.names = FALSE)

inline <- function(a, x, y, scale) {
    for (j in seq_len(ncol(a)))
        for (k in seq_len(ncol(x)))
            for (i in seq_len(nrow(a)))
                a[i,j] <- a[i,j] + (x[i,k] - scale) * (scale / y[k,j])
    a
}
nested <- function(a, x, y, scale, flip) {
    for (j in seq_len(ncol(a)))
        for (k in seq_len(ncol(x)))
            if (x[j,k] != 0) {
                if (flip) v <- scale * y[j,k] else v <- scale * y[k,j]
                for (i in seq_len(nrow(a))) a[i,j] <- a[i,j] + x[i,k] * v
            }
    a
}
print(rbind(measure("inline", inline, list(a,x,y+1,2), a + (x-2) %*% (2/(y+1))),
            measure("nested", nested, list(a,x,t(y),2,TRUE), a + x %*% (2*y))),
      row.names = FALSE)
