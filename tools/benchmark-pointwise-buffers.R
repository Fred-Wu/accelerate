# R_LIBS=/path/to/one/build Rscript --vanilla tools/benchmark-pointwise-buffers.R
library(accelerate)
options(accelerate.threads = 2L, accelerate.numeric.mode = "relaxed")
set.seed(63)
n <- 2^20
x <- runif(n)
y <- runif(n)
a <- matrix(x,1024L)
scale <- function(x,alpha) {
    for (i in seq_along(x)) x[i] <- alpha*x[i]
    x
}
combine <- function(x,y,alpha) {
    for (i in seq_along(x)) y[i] <- y[i]+alpha*x[i]
    y
}
matrix_scale <- function(x,alpha) {
    for (j in seq_len(ncol(x)))
        for (i in seq_len(nrow(x))) x[i,j] <- alpha*x[i,j]
    x
}
carry <- function(x) {
    for (i in 2L:length(x)) x[i] <- x[i]+x[i-1L]
    x
}
bench <- function(name, f, args, expected) {
    g <- accelerate(f)
    stats <- function() Reduce("+",accelerate:::loop_stats(g))
    first <- as.numeric(Sys.time())
    z <- do.call(g,args)
    first <- 1e3*(as.numeric(Sys.time())-first)
    stopifnot(isTRUE(all.equal(z,expected,tolerance=1e-10)))
    before <- stats()
    times <- replicate(45L,{
        t0 <- as.numeric(Sys.time())
        do.call(g,args)
        1000*(as.numeric(Sys.time())-t0)
    })
    d <- (stats()-before)/length(times)
    stopifnot(d["runs"] == 1, d["retries"] == 0, d["kernels"] == 0)
    data.frame(name,first_ms=first,warm_ms=median(times),
               copied_bytes=unname(d["copied_bytes"]), skipped_bytes=unname(d["skipped_bytes"]))
}
print(rbind(bench("scale",scale,list(x,2),2*x),
            bench("combine",combine,list(x,y,2),y+2*x),
            bench("prefix",combine,list(x[1:(n/2)],y,2),y+2*c(x[1:(n/2)],numeric(n/2))),
            bench("matrix",matrix_scale,list(a,2),2*a),
            bench("carry",carry,list(x),cumsum(x))),row.names=FALSE)
