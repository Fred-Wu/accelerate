# Run against each installed release with the same R and machine.
# Rscript --vanilla tools/benchmark-dependence.R [results.csv]
library(accelerate)

# Repeat inside the compiled loop to separate traversal costs from R calls.
# Return the updated arrays and final counters so every store is observable.
cases <- list(
    contiguous = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i] <- x[i] * 0.5 + y[i]
        list(y, k, i)
    },
    direct_elements = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (v in x) {
                y[1L] <- v * 2
                y[2L] <- y[1L] + v
            }
        list(y, k, v)
    },
    scalar_overwrite = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                v <- x[i] * 2
                s <- v + 1
            }
        list(s, k, i, v)
    },
    crossing_read = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                x[i + 1L] <- 2 * i
                x[i] <- 100 + i
                y[i] <- x[n]
            }
        list(x, y, k, i)
    },
    logical_offset = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(length(x) / 2)) y[i] <- x[i + n] * 2
        list(y, k, i)
    },
    neighbours = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in 2L:(n + 1L)) y[i] <- y[i] + (x[i + 1L] - x[i - 1L]) * 0.5
        list(y, k, i)
    },
    reverse = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in n:1L) y[i] <- y[i + 1L] * 0.25 + x[i]
        list(y, k, i)
    },
    distance_two = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in 3L:(n + 2L)) y[i] <- y[i - 2L] * 0.25 + x[i]
        list(y, k, i)
    },
    overlap = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i] <- y[i + 1L] * 0.25 + x[i]
        list(y, k, i)
    },
    split = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                y[i] <- y[i] + x[i] * 0.5
                y[i + n] <- y[i] - x[i + n]
            }
        list(y, k, i)
    },
    stride = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq.int(1L, 2L * n, by = 2L)) y[i] <- x[i] + y[i] * 0.5
        list(y, k, i)
    },
    integer_index = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                j <- 2L * i
                y[j] <- x[j] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    double_index = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in n:1L) {
                j <- 2 * i
                y[j] <- x[j] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    quotient = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq.int(2L, 2L * n, by = 2L)) {
                j <- i / 2
                y[j] <- x[i] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    floor_quotient = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq.int(2L, 2L * n, by = 2L)) {
                j <- i %/% 2L
                y[j] <- x[i] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    remainder = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                j <- (i - 1L) %% n + 1L
                y[j] <- x[i] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    fractional_counter = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq(0.5, n / 2, by = 0.5)) {
                j <- 2 * i
                y[j] <- x[j] + i
            }
        list(y, k, i, j)
    },
    exact_factor = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq.int(2L, 2L * n, by = 2L)) {
                j <- i * 0.5
                y[j] <- x[i] + y[j] * 0.5
            }
        list(y, k, i, j)
    },
    dynamic_step = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 1L
            while (i <= length(x)) {
                y[i] <- x[i] + y[i] * 0.5
                i <- i + n
            }
        }
        list(y, k, i)
    },
    forwarded = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                y[i, 1L] <- x[i] + y[i, 1L] * 0.5
                y[i, 2L] <- y[i] * 2
            }
        list(y, k, i)
    },
    panels = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            for (j in seq_len(ncol(y)))
                for (i in seq_len(length(x) - 1L)) y[i, j] <- y[i, j] + x[i]
            last <- j
        }
        list(y, k, i, j, last)
    },
    shared_panel = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            for (j in seq_len(ncol(y)))
                for (i in seq_len(nrow(y))) y[i, j] <- y[i, j] + x[i] + x[j]
            last <- j
        }
        list(y, k, i, j, last)
    },
    fixed_column = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (i in seq_len(nrow(x) - 1L)) s <- s + x[i, j] * x[i + nrow(x)]
                y[j] <- s
            }
        list(y, k, i, j, s)
    },
    groups = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (i in seq_len(nrow(x) - 1L)) s <- s + x[i, j]
                y[j] <- s
            }
        list(y, k, i, j, s)
    },
    tiles = function(x, y, n, passes) {
        for (p in seq_len(passes))
            for (j in seq_len(ncol(x)))
                for (k in seq_len(nrow(y) - 1L)) {
                    s <- 0
                    for (i in seq_len(nrow(x) - 1L)) s <- s + x[i, k] * x[i, j]
                    y[k, j] <- s
                }
        list(y, p, k, i, j, s)
    },
    triangular_limit = function(x, y, n, passes) {
        for (p in seq_len(passes))
            for (j in seq_len(ncol(x)))
                for (k in seq_len(j)) {
                    s <- 0
                    for (i in seq_len(y[8L, 1L])) s <- s + x[i, k] * x[i, j]
                    y[k, j] <- s
                }
        list(y, p, i, j, k, s)
    },
    residual_column = function(x, y, n, passes) {
        for (p in seq_len(passes))
            for (j in seq_len(ncol(x))) {
                for (k in seq_len(4L)) {
                    s <- 0
                    for (i in seq_len(nrow(x))) s <- s + x[i, k] * x[i, j]
                    y[k, j] <- s
                }
                t <- 0
                for (r in seq_len(2L)) t <- t + y[r, 5L]
                y[j, 6L] <- t
            }
        list(y, p, i, j, k, r, s, t)
    },
    linear_panel = function(x, y, n, passes) {
        for (p in seq_len(passes)) {
            for (j in seq_len(ncol(y)))
                for (i in seq_len(nrow(y)))
                    y[i, j] <- y[(j - 1L) * nrow(y) + i] + x[i]
            last <- j
        }
        list(y, p, i, j, last)
    },
    final_selector = function(x, y, n, passes) {
        for (p in seq_len(passes)) {
            y[1L, 8L] <- nrow(y)
            for (j in seq_len(ncol(y)))
                for (i in seq_len(y[1L, 8L])) y[i, j] <- y[i, j] + x[i]
            last <- j
        }
        list(y, p, i, j, last)
    },
    linear_setup = function(x, y, n, passes) {
        for (p in seq_len(passes)) {
            for (j in seq_len(8L)) {
                t <- y[n + (j - 1L) * nrow(y)]
                y[n + (j - 1L) * nrow(y)] <- t + 1
                for (i in seq_len(y[1L, 9L])) y[i, j] <- y[i, j] + x[i] + t
            }
            last <- j
        }
        list(y, p, i, j, t, last)
    },
    setup_row = function(x, y, n, passes) {
        for (p in seq_len(passes)) {
            for (j in seq_len(8L)) {
                t <- y[n, j]
                y[n, j] <- t + 1
                for (i in seq_len(y[1L, 9L])) y[i, j] <- y[i, j] + x[i] + t
            }
            last <- j
        }
        list(y, p, i, j, t, last)
    },
    columns = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) y[i, 2L] <- y[i, 1L] * 0.5 + x[i, 2L]
        list(y, k, i)
    },
    rows = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(n)) y[2L, j] <- y[1L, j] * 0.5 + x[2L, j]
        list(y, k, j)
    },
    translated_index = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(length(x) / 2L)) y[(i + n) - n] <- x[i] + 1
        list(y, i, k)
    },
    wide_counter = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- n + 1
            while (i <= n + length(x) / 2L) {
                y[i - n] <- x[i - n] + 1
                i <- i + 1
            }
        }
        list(y, i, k)
    },
    checked_outer = function(x, y, n, passes) {
        for (k in 0L:(passes - 1L)) {
            if (k > 0L) y[k] <- 0
            for (i in seq_len(n)) x[i] <- x[i + 1L] * 0.5
        }
        list(x, y, i, k)
    },
    interior_step = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 1L
            while (i <= n) {
                a <- x[i]
                i <- i + 1L
                y[i] <- x[i] + a
            }
        }
        list(y, k, i, a)
    },
    assigned_selector = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (i in seq_len(n)) {
                x[1L] <- 1
                y[i] <- x[i + x[1L]]
            }
        list(x, y, k, i)
    },
    runtime_pitch = function(x, y, n, passes) {
        for (k in seq_len(passes))
            for (j in seq_len(ncol(x))) {
                s <- 0
                for (i in seq_len(nrow(x) - 1L)) s <- s + x[i + j * n - n]
                y[j] <- s
            }
        list(y, k, i, j, s)
    },
    counted = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 2L
            while (i <= n) {
                y[i] <- x[i - 1L] + x[i + 1L]
                i <- i + 1L
            }
        }
        list(y, k, i)
    },
    computed_bound = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 2L
            while (i <= length(x) - n) {
                y[i] <- x[i - 1L] + x[i + 1L]
                i <- i + 1L
            }
        }
        list(y, k, i)
    },
    computed_repeat = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- 0L
            repeat {
                i <- i + 1L
                y[i] <- x[i] + x[i + 1L]
                if (i >= length(x) / 2) break
            }
        }
        list(y, k, i)
    },
    post_test = function(x, y, n, passes) {
        for (k in seq_len(passes)) {
            i <- n + 1L
            repeat {
                i <- i - 1L
                y[i] <- x[i] + x[i + 1L]
                if (i <= 1L) break
            }
        }
        list(y, k, i)
    }
)

measure <- function(name, n, trials = 9L, repeats = 5L) {
    passes <- as.integer(2^20 / n)
    x <- seq_len(2L * n) / 11
    y <- seq_len(2L * n) / 7
    if (name == "checked_outer") y <- numeric(passes)
    if (name == "direct_elements") {
        x <- x[seq_len(n)]
        y <- numeric(2)
    }
    if (name == "triangular_limit") {
        rows <- n %/% 32L
        x <- matrix(seq_len(rows * 8L) / 11, rows, 8L)
        y <- matrix(as.double(rows), 8L, 8L)
    }
    if (name == "residual_column") {
        rows <- n %/% 16L
        x <- matrix(seq_len(rows * 5L) / 11, rows, 5L)
        y <- matrix(1, 5L, 6L)
    }
    if (name %in% c("setup_row", "linear_setup")) {
        rows <- n %/% 8L
        y <- matrix(as.double(rows), rows + 1L, 9L)
        x <- x[seq_len(rows)]
    }
    if (name %in% c("columns", "rows")) {
        rows <- if (name == "columns") n else 2L
        dim(x) <- dim(y) <- c(rows, length(x) %/% rows)
    }
    if (name == "forwarded") dim(y) <- c(n, 2L)
    if (name %in% c("panels", "shared_panel", "linear_panel", "final_selector")) {
        y <- matrix(y[seq_len(n)], n %/% 8L, 8L)
        x <- x[seq_len(nrow(y) + 1L)]
    }
    if (name %in% c("groups", "fixed_column", "runtime_pitch", "tiles")) {
        # An odd group height distinguishes complete groups from paired rows.
        rows <- if (name == "tiles") n %/% 64L + 1L else n %/% 8L
        x <- matrix(seq_len(rows * 8L) / 11, rows, 8L)
        y <- if (name == "tiles") matrix(0, 9L, 8L) else numeric(8L)
    }
    parameter <- switch(name, dynamic_step = 2L, setup_row = , linear_setup = nrow(y), logical_offset = TRUE,
                        runtime_pitch = nrow(x), translated_index = , wide_counter = 2^31, n)
    f <- cases[[name]]
    expected <- f(x, y, parameter, passes)
    start <- Sys.time()
    g <- accelerate(f)
    first <- g(x, y, parameter, passes)
    first_ms <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000
    stopifnot(identical(first, expected, num.eq = FALSE))
    samples <- numeric(trials)
    for (trial in seq_len(trials)) {
        start <- Sys.time()
        for (i in seq_len(repeats)) result <- g(x, y, parameter, passes)
        samples[trial] <- as.numeric(difftime(Sys.time(), start, units = "secs")) * 1000 / repeats
        stopifnot(identical(result, expected, num.eq = FALSE))
    }
    s <- accelerate:::loop_stats(g)[[1L]]
    stopifnot(s["kernels"] == 1, s["runs"] == 1 + trials * repeats, s["retries"] == 0)
    data.frame(name, n, passes, paired = s[["simd_elements"]] / s[["runs"]],
               panels = unname(s["update_panels"]) / s[["runs"]],
               tiles = unname(s["reduction_tiles"]) / s[["runs"]],
               jit_ms = s[["compile_seconds"]] * 1000, first_ms,
               cached_ms = median(samples), iqr_ms = IQR(samples))
}

args <- commandArgs(trailingOnly = TRUE)
results <- do.call(rbind, lapply(c(64L, 32768L), function(n)
    do.call(rbind, lapply(names(cases), measure, n = n))))
if (length(args)) write.csv(results, args[[1L]], row.names = FALSE)
print(results, digits = 4L, row.names = FALSE)
