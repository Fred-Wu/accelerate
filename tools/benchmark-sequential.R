# From the package root, run Rscript --vanilla tools/benchmark-sequential.R [n] [case ...]
# Example: Rscript --vanilla tools/benchmark-sequential.R 10000000 cooldown
# The step functions implement illustrative rules for synthetic inputs.
# Run in a fresh session to isolate native registrations and random seeds.

local({
    args <- if (!interactive()) commandArgs(trailingOnly = TRUE) else character()
    n <- if (length(args)) as.numeric(args[1L]) else 1e6
    stopifnot(is.finite(n), n >= 1, n <= .Machine$integer.max, n == floor(n))
    n <- as.integer(n)

    if (file.exists("inst/include/accelerate.h")) {
        devtools::load_all(".", quiet = TRUE, export_all = FALSE)
        header <- normalizePath("inst/include/accelerate.h", winslash = "/")
    } else {
        library(accelerate)
        header <- system.file("include", "accelerate.h", package = "accelerate", mustWork = TRUE)
    }

    # Each registered function does one update. R defines every loop.
    setup <- system.time({
        Rcpp::sourceCpp(env = environment(), code = sprintf('
            #include <Rcpp.h>
            #include <algorithm>
            #include <cmath>
            #include "%s"

            // [[Rcpp::export]]
            double seq_cooldown(double time, double last, double gap) {
                return time - last >= gap;
            }

            // [[Rcpp::export]]
            double seq_balance(double b, double flow) {
                b = std::max(0.0, b + flow);
                return b + std::floor(std::min(b, 100000.0) / 10000)
                         + std::floor(std::max(0.0, std::min(b, 200000.0) - 100000) / 5000);
            }

            // [[Rcpp::export]]
            double seq_inventory(double stock, double demand) {
                stock -= demand;
                if (stock <= 10) stock += 50;
                return stock;
            }

            // [[Rcpp::export]]
            double seq_dose(double dose, double noise) {
                double response = dose + noise;
                if (response < 4) return std::min(dose + 1, 10.0);
                if (response > 6) return std::max(dose - 1, 0.0);
                return dose;
            }

            // [[Rcpp::export]]
            double seq_trade(double signal, double price, double cash, double held) {
                if (signal > 0 && cash >= price) return 1;
                if (signal < 0 && held > 0) return -1;
                return 0;
            }

            // [[Rcpp::export]]
            double seq_rejection(double x, double u) {
                return u <= R::dnorm(x, 0, 1, 0);
            }

            // [[Rcpp::export]]
            double seq_metropolis(double s, double increment, double logu) {
                double proposal = s + increment;
                return logu < 0.5 * (s * s - proposal * proposal) ? proposal : s;
            }

            // [[Rcpp::export]]
            double seq_logistic(double b, double x, double label) {
                // Round the product before addition, as in R.
                volatile double change = 0.05 * x * (label - R::plogis(b * x, 0, 1, 1, 0));
                return b + change;
            }

            // [[Rcpp::export]]
            Rcpp::List seq_providers() {
                return Rcpp::List::create(
                    Rcpp::_["seq_cooldown"]   = accelerate::scalar(&seq_cooldown),
                    Rcpp::_["seq_balance"]    = accelerate::scalar(&seq_balance),
                    Rcpp::_["seq_inventory"]  = accelerate::scalar(&seq_inventory),
                    Rcpp::_["seq_dose"]       = accelerate::scalar(&seq_dose),
                    Rcpp::_["seq_trade"]      = accelerate::scalar(&seq_trade),
                    Rcpp::_["seq_rejection"]  = accelerate::scalar(&seq_rejection),
                    Rcpp::_["seq_metropolis"] = accelerate::scalar(&seq_metropolis),
                    Rcpp::_["seq_logistic"]   = accelerate::scalar(&seq_logistic));
            }
        ', header))
        accelerate::native_register(seq_providers)
    })

    compare <- function(inputs, inline, with_step, step, cpp, vectorised = NULL) {
        # Force inputs, including random draws, before starting any timer.
        force(inputs)
        force(cpp)
        environment(with_step) <- list2env(list(step = step), parent = environment(with_step))
        # Byte-compile local R loops to avoid measuring an interpreted first
        # call. Both R and accelerate compilation are included in elapsed time.
        baseline <- system.time(expected <- do.call(compiler::cmpfun(inline), inputs))
        measure <- function(f, path, native = NULL) {
            force(f)
            accelerated <- path %in% c("native", "callback", "scalar")
            elapsed <- system.time({
                if (path == "loop") f <- compiler::cmpfun(f)
                if (path == "scalar") {
                    step_fast <- accelerate::accelerate(step)
                    environment(f) <- list2env(list(step = step_fast), parent = environment(f))
                }
                if (accelerated) f <- accelerate::accelerate(f, native = native)
                result <- do.call(f, inputs)
            })
            if (!identical(result, expected)) stop(path, " result differs from inline R")
            if (accelerated) {
                stats <- accelerate:::loop_stats(f)
                counts <- stats[[1L]]
                stopifnot(length(stats) == 1L, counts["runs"] == 1, counts["retries"] == 0,
                          ("iterations" %in% names(counts)) == (path != "native"))
                if (path == "scalar") {
                    stopifnot(counts["iterations"] == n, counts["inlined"] == n,
                              counts["direct"] == 0,
                              accelerate:::loop_stats(step_fast)[[1L]]["runs"] == 0)
                }
                if (path == "callback") {
                    stopifnot(counts["iterations"] == n, counts["direct"] == n)
                }
            }
            elapsed[["elapsed"]]
        }
        1000 * c(
            R_loop = baseline[["elapsed"]],
            R_helper = measure(with_step, "loop"),
            Vector_R = if (is.null(vectorised)) NA_real_ else measure(vectorised, "vector"),
            Fast_inline = measure(inline, "native"),
            Fast_R = measure(with_step, "callback"),
            Fast_scalar = measure(with_step, "scalar"),
            Fast_Rcpp = measure(with_step, "native", list(step = cpp))
        )
    }

    # Shared loops keep the state and full output history in R. Only the
    # binding of step changes between an R helper and a registered function.
    one_input <- function(x, initial) {
        y <- numeric(length(x))
        s <- initial
        for (i in seq_along(x)) {
            s <- step(s, x[i])
            y[i] <- s
        }
        y
    }
    two_inputs <- function(x, z, initial) {
        y <- numeric(length(x))
        s <- initial
        for (i in seq_along(x)) {
            s <- step(s, x[i], z[i])
            y[i] <- s
        }
        y
    }

    cooldown <- function(n) {
        set.seed(123)
        # Each event is compared with the last accepted time.
        inline <- function(time, gap) {
            keep <- logical(length(time))
            last <- -Inf
            for (i in seq_along(time)) {
                if (time[i] - last >= gap) {
                    keep[i] <- TRUE
                    last <- time[i]
                }
            }
            time[keep]
        }
        with_step <- function(time, gap) {
            keep <- logical(length(time))
            last <- -Inf
            for (i in seq_along(time)) {
                if (step(time[i], last, gap)) {
                    keep[i] <- TRUE
                    last <- time[i]
                }
            }
            time[keep]
        }
        step <- function(time, last, gap) time - last >= gap
        compare(list(cumsum(rexp(n)), 5), inline, with_step, step, seq_cooldown)
    }

    balance <- function(n) {
        set.seed(124)
        # Integer cents with two capped interest tiers and no overdraft.
        inline <- function(x, initial) {
            y <- numeric(length(x))
            b <- initial
            for (i in seq_along(x)) {
                b <- max(0, b + x[i])
                b <- b + floor(min(b, 100000) / 10000) +
                    floor(max(0, min(b, 200000) - 100000) / 5000)
                y[i] <- b
            }
            y
        }
        step <- function(b, flow) {
            b <- max(0, b + flow)
            b + floor(min(b, 100000) / 10000) +
                floor(max(0, min(b, 200000) - 100000) / 5000)
        }
        compare(list(round(rnorm(n, -35, 3000)), 100000), inline, one_input, step, seq_balance)
    }

    inventory <- function(n) {
        set.seed(125)
        # Demand never exceeds ten. One instant refill restores stock to (10, 60].
        inline <- function(x, initial) {
            y <- numeric(length(x))
            s <- initial
            for (i in seq_along(x)) {
                s <- s - x[i]
                if (s <= 10) s <- s + 50
                y[i] <- s
            }
            y
        }
        step <- function(s, demand) {
            s <- s - demand
            if (s <= 10) s <- s + 50
            s
        }
        vectorised <- function(x, initial) initial - cumsum(x) %% 50
        compare(list(as.double(sample(0:10, n, replace = TRUE)), 60),
                inline, one_input, step, seq_inventory, vectorised)
    }

    dose <- function(n) {
        set.seed(126)
        # Synthetic feedback simulation in arbitrary units.
        inline <- function(x, initial) {
            y <- numeric(length(x))
            s <- initial
            for (i in seq_along(x)) {
                response <- s + x[i]
                if (response < 4) s <- min(s + 1, 10) else if (response > 6) s <- max(s - 1, 0)
                y[i] <- s
            }
            y
        }
        step <- function(s, noise) {
            response <- s + noise
            if (response < 4) s <- min(s + 1, 10) else if (response > 6) s <- max(s - 1, 0)
            s
        }
        compare(list(rnorm(n, sd = 2), 5), inline, one_input, step, seq_dose)
    }

    trading <- function(n) {
        set.seed(127)
        # Track account value after each signal. No borrowing or short sales.
        inline <- function(price, signal) {
            y <- numeric(length(price))
            cash <- 1000
            held <- 0
            for (i in seq_along(price)) {
                qty <- 0
                if (signal[i] > 0 && cash >= price[i]) qty <- 1
                if (signal[i] < 0 && held > 0) qty <- -1
                cash <- cash - qty * price[i]
                held <- held + qty
                y[i] <- cash + held * price[i]
            }
            y
        }
        with_step <- function(price, signal) {
            y <- numeric(length(price))
            cash <- 1000
            held <- 0
            for (i in seq_along(price)) {
                qty <- step(signal[i], price[i], cash, held)
                cash <- cash - qty * price[i]
                held <- held + qty
                y[i] <- cash + held * price[i]
            }
            y
        }
        step <- function(signal, price, cash, held) {
            qty <- 0
            if (signal > 0 && cash >= price) qty <- 1
            if (signal < 0 && held > 0) qty <- -1
            qty
        }
        compare(list(round(runif(n, 90, 110)), rnorm(n)), inline, with_step, step, seq_trade)
    }

    rejection <- function(n) {
        set.seed(128)
        # A fixed batch of n proposals for a normal truncated to [-3, 3].
        inline <- function(x, u) {
            keep <- logical(length(x))
            for (i in seq_along(x)) keep[i] <- u[i] <= dnorm(x[i])
            x[keep]
        }
        with_step <- function(x, u) {
            keep <- logical(length(x))
            for (i in seq_along(x)) keep[i] <- step(x[i], u[i]) != 0
            x[keep]
        }
        step <- function(x, u) u <= dnorm(x)
        vectorised <- function(x, u) x[u <= dnorm(x)]
        compare(list(runif(n, -3, 3), runif(n, 0, dnorm(0))),
                inline, with_step, step, seq_rejection, vectorised)
    }

    metropolis <- function(n) {
        set.seed(129)
        # Random-walk Metropolis with a standard normal target.
        inline <- function(x, z, initial) {
            y <- numeric(length(x))
            s <- initial
            for (i in seq_along(x)) {
                proposal <- s + x[i]
                if (z[i] < 0.5 * (s * s - proposal * proposal)) s <- proposal
                y[i] <- s
            }
            y
        }
        step <- function(s, increment, logu) {
            proposal <- s + increment
            if (logu < 0.5 * (s * s - proposal * proposal)) s <- proposal
            s
        }
        compare(list(rnorm(n), log(runif(n)), 0), inline, two_inputs, step, seq_metropolis)
    }

    logistic <- function(n) {
        set.seed(130)
        # Online logistic regression, one gradient update per observation.
        x <- rnorm(n)
        label <- as.double(runif(n) < plogis(0.8 * x))
        inline <- function(x, z, initial) {
            y <- numeric(length(x))
            b <- initial
            for (i in seq_along(x)) {
                b <- b + 0.05 * x[i] * (z[i] - plogis(b * x[i]))
                y[i] <- b
            }
            y
        }
        step <- function(b, x, label) b + 0.05 * x * (label - plogis(b * x))
        compare(list(x, label, 0), inline, two_inputs, step, seq_logistic)
    }

    cases <- list(cooldown = cooldown, balance = balance, inventory = inventory,
                  dose = dose, trading = trading, rejection = rejection,
                  metropolis = metropolis, logistic = logistic)
    if (length(args) > 1L) {
        stopifnot(all(args[-1L] %in% names(cases)))
        cases <- cases[args[-1L]]
    }
    cat(sprintf("R %s on %s, accelerate %s, Rcpp %s, R JIT %d, n = %d\n",
                getRversion(), R.version$platform, packageVersion("accelerate"),
                packageVersion("Rcpp"), compiler::enableJIT(-1L), n))
    cat(sprintf("Separate Rcpp setup and registration: %.3f s\n", setup[["elapsed"]]))
    times <- do.call(rbind, lapply(names(cases), function(name) {
        message("Running ", name)
        cases[[name]](n)
    }))
    rownames(times) <- names(cases)
    cat("First-call milliseconds, including cmpfun() or accelerate() for loops.\n")
    cat("All results identical to the inline R loop. n/a means no direct vector comparison.\n")
    print(times, na.print = "n/a")
    invisible(times)
})
