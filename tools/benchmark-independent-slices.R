library(accelerate)
options(accelerate.numeric.mode="relaxed")
set.seed(55)
n <- 1024L
x <- matrix(runif(n*n),n)
weights <- runif(n)
stream <- function(x,a) {
    for (i in seq_along(x)) x[i] <- x[i]*a
    x
}
product <- function(x,y) {
    s <- 0
    for (i in seq_along(x)) s <- s + x[i]*y[i]
    s
}
difference <- function(x,y) {
    s <- 0
    for (i in length(x):1L) s <- s - (x[i]-y[i])
    s
}
columns <- function(x,weights) {
    for (j in seq_len(ncol(x))) {
        t <- weights[j]
        for (i in 2L:nrow(x)) x[i,j] <- x[i-1L,j]*t+x[i,j]
    }
    x
}
rows <- function(x,weights) {
    for (i in nrow(x):1L) {
        s <- 0
        for (j in seq_len(ncol(x))) {
            s <- s+x[i,j]*weights[j]
            x[i,j] <- s
        }
    }
    x
}
sparse <- function(x) {
    for (j in seq_along(x))
        if (j==1L) for (i in seq_len(2000000L)) x[j] <- (x[j]+1)/2
    x
}
ordered <- function(x) {
    for (j in 2L:ncol(x))
        for (i in seq_len(nrow(x))) x[i,j] <- x[i,j-1L]+x[i,j]
    x
}
time <- function(label,f,args) {
    expected <- do.call(f,args)
    g <- accelerate(f)
    stats <- function() Reduce("+",accelerate:::loop_stats(g))
    run <- function(threads) {
        options(accelerate.threads=threads)
        start <- as.numeric(Sys.time())
        value <- do.call(g,args)
        first <- 1000*(as.numeric(Sys.time())-start)
        stopifnot(isTRUE(all.equal(value,expected,tolerance=1e-10)))
        before <- stats()
        times <- replicate(31L,{
            start <- as.numeric(Sys.time())
            do.call(g,args)
            1000*(as.numeric(Sys.time())-start)
        })
        d <- (stats()-before)/length(times)
        stopifnot(d["kernels"]==0,d["runs"]==1,d["retries"]==0)
        data.frame(label,threads,first_ms=first,median_ms=median(times),workers=d[["workers"]])
    }
    rbind(run(1L),run(2L))
}
v <- as.vector(x)
w <- runif(length(v))
print(rbind(time("stream",stream,list(x,2)),
            time("shared",product,list(v,v)),
            time("distinct",product,list(v,w)),
            time("descending",difference,list(v,w)),
            time("large",product,list(c(v,v),c(w,w))),
            time("columns",columns,list(x,weights)),
            time("rows",rows,list(x,weights)),
            time("sparse",sparse,list(numeric(100000L))),
            time("ordered",ordered,list(x))),row.names=FALSE)
