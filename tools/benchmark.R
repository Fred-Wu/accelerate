# From the package root after installation: Rscript --vanilla tools/benchmark.R
library(accelerate)

threshold_scan <- function(x, threshold) {
    y <- numeric(length(x))
    s <- 0
    for (i in seq_along(x)) {
        if (x[i] > threshold) s <- s + x[i] else s <- 0
        y[i] <- s
    }
    y
}

vectorized <- function(x, threshold) {
    sums <- cumsum(x)
    resets <- cummax(seq_along(x) * (x <= threshold))
    sums - c(0, sums)[resets + 1L]
}

# Integer-valued doubles keep the cumulative differences exact in this workload.
set.seed(42)
x <- as.double(sample(-10:10, 1000000L, replace = TRUE))
expected <- threshold_scan(x, 0)
fast <- accelerate(threshold_scan)
start <- Sys.time()
first <- fast(x, 0)
first_ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
stats <- accelerate:::loop_stats(fast)[[1L]]
stopifnot(identical(first, expected), stats["runs"] == 1)
cat(sprintf("n = %d, R JIT level %d, accelerate compile %.3f ms, first call %.3f ms\n",
            length(x), compiler::enableJIT(-1L), stats["compile_seconds"] * 1000, first_ms))

methods <- list(base_R = threshold_scan, accelerate = fast, vectorized_R = vectorized)
if (requireNamespace("quickr", quietly = TRUE)) {
    methods$quickr <- quickr::quick(function(x, threshold) {
        declare(type(x = double(NA)), type(threshold = double(1)))
        y <- numeric(length(x))
        s <- 0
        for (i in seq_along(x)) {
            if (x[i] > threshold) s <- s + x[i] else s <- 0
            y[i] <- s
        }
        y
    })
}
if (nzchar(Sys.which("rustc"))) {
    lib <- tempfile(fileext = .Platform$dynlib.ext)
    stopifnot(system2("rustc", c("--edition=2024", "--crate-type=cdylib", "-O",
                                 "tools/reference.rs", "-o", shQuote(lib))) == 0)
    entry <- getNativeSymbolInfo("threshold_scan", dyn.load(lib))
    methods$rust_via_dot_C <- function(x, threshold) {
        .C(entry, x, threshold, length(x), y = numeric(length(x)))$y
    }
}

allocated <- function(f) {
    if (!capabilities("profmem")) return(NA_real_)
    path <- tempfile()
    Rprofmem(path)
    tryCatch(f(x, 0), finally = Rprofmem(NULL))
    sizes <- sub(" .*", "", readLines(path))
    unlink(path)
    sum(as.numeric(grep("^[0-9]+$", sizes, value = TRUE))) / 1024^2
}

time_one <- function(f) {
    start <- Sys.time()
    value <- f(x, 0)
    elapsed <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    stopifnot(identical(value, expected))
    elapsed
}
for (f in methods) stopifnot(identical(f(x, 0), expected))
timings <- replicate(11, vapply(methods, time_one, numeric(1)))
print(data.frame(median_ms = apply(timings, 1L, median),
                 R_allocated_MiB = vapply(methods, allocated, numeric(1))))
stopifnot(accelerate:::loop_stats(fast)[[1L]]["runs"] >= 13)
