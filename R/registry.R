# Entries live in the current accelerate namespace. Keep the original R function
# for binding checks and the provider's native symbol for DLL lifetime checks.
.registry <- new.env(parent = emptyenv())
.session <- new.env(parent = emptyenv())
.session$entries <- list()
.session$aliases <- character()
.session$registry <- .registry

.onLoad <- function(libname, pkgname) {
    providers <- rcpp_providers()
    .session$distributions <- list()
    # R selects these entries by the presence of ncp or mu. Keep the
    # alternative with its R export so it shares that export's binding check.
    alternatives <- c(beta = "nbeta", chisq = "nchisq", f = "nf",
                      t = "nt", nbinom = "nbinom_mu")
    for (prefix in c("d", "p", "q", "r")) {
        for (family in names(alternatives)) {
            name <- paste0(prefix, family)
            variant <- paste0(prefix, alternatives[[family]])
            providers[[name]]$alternative <- providers[[variant]]$target
            providers[[variant]] <- NULL
        }
    }
    providers$log$alternative <- providers$log_base$target
    providers$log_base <- NULL
    providers$logb <- providers$log
    for (name in names(providers)) {
        item <- providers[[name]]
        package <- if (item$stats) "stats" else "base"
        f <- getExportedValue(package, name)
        params <- formals(args(f))
        if ("..." %in% names(params)) params[["..."]] <- NULL
        record <- list(target = item$target, params = params, package = package,
                       alternative = item$alternative, primitive = is.primitive(f))
        if (item$stats && any(names(params) %in% distribution_options))
            .session$distributions[[name]] <- f
        .registry[[name]] <- record
        .registry[[paste0(package, "::", name)]] <- record
    }
    # These stats exports have no scalar Rmath address. Keep the original
    # R function and its formal names for calls from compiled expressions.
    for (name in c("pbirthday", "qbirthday", "nextn", "psmirnov", "qsmirnov")) {
        f <- getExportedValue("stats", name)
        record <- list(target = NULL, params = formals(f), package = "stats",
                       namespace = environment(f))
        if (any(names(record$params) %in% distribution_options))
            .session$distributions[[name]] <- f
        .registry[[name]] <- record
        .registry[[paste0("stats::", name)]] <- record
    }

    if (is.null(getOption("accelerate.numeric.mode")))
        options(accelerate.numeric.mode = "relaxed")
    if (is.null(getOption("accelerate.threads")))
        options(accelerate.threads = 2L)
    if (is.null(getOption("accelerate.showPlan")))
        options(accelerate.showPlan = FALSE)
}

distribution_options <- c("lower.tail", "log.p", "log")

# Track the local definitions that feed distribution flags across separate
# arithmetic plans. A change of one ulp can cross an integer boundary.
flag_registry <- function(registry, expr, params = NULL) {
    distributions <- .session$distributions
    defaults <- as.expression(as.list(params))
    symbols <- c(all.names(expr), all.names(defaults))
    if (!any(symbols %in% c(names(distributions), "::", ":::"))) return(registry)

    inputs <- character()
    definitions <- Filter(length, lapply(params, all.vars))
    producers <- character()
    reference <- function(head) {
        while (is.call(head) && length(head) == 2L && identical(head[[1L]], quote(`(`)))
            head <- head[[2L]]
        if (is.call(head) && length(head) == 3L && is.symbol(head[[1L]]) &&
            as.character(head[[1L]]) %in% c("::", ":::") &&
            (identical(head[[2L]], quote(stats)) || identical(head[[2L]], "stats")))
            head <- head[[3L]]
        if (is.symbol(head) || is.character(head)) as.character(head)[1L] else ""
    }
    # A local name can refer to the same stats wrapper. Use its formals
    # solely to trace inputs. R still resolves and invokes the local name.
    remember <- function(target, rhs) {
        fun <- distributions[[reference(rhs)]]
        if (!is.null(fun)) distributions[[target]] <<- fun
    }
    for (i in seq_along(defaults)) remember(names(defaults)[i], defaults[[i]])
    visit <- function(x, control = character()) {
        if (!is.call(x)) return()
        name <- reference(x[[1L]])
        if (name %in% c("if", "while") && length(x) >= 3L)
            control <- union(control, all.vars(x[[2L]]))
        # A jump can suppress writes outside the guarding branch, including
        # writes in later iterations. Include the loop's inputs in that case.
        if (name %in% c("for", "while", "repeat") &&
            any(c("break", "next") %in% all.names(x)))
            control <- union(control, all.vars(x))
        if (name %in% c("<-", "=", "<<-", "for") && length(x) >= 3L) {
            lhs <- x[[2L]]
            target <- if (is.character(lhs)) lhs else all.vars(lhs)[1L]
            rhs <- x[[3L]]
            if (length(target) == 1L && !is.na(target) && nzchar(target)) {
                if (name != "for" && !is.call(lhs)) remember(target, rhs)
                definitions[[target]] <<- unique(c(definitions[[target]], control,
                                                   all.vars(lhs)[-1L], all.vars(rhs)))
                # Always trace the sequence and any control dependencies.
                # A complete counted traversal assigns exact indices, so
                # reusing its counter need not change a separate reduction.
                if (name != "for" || length(control) || !is.call(rhs) ||
                    !is.symbol(rhs[[1L]]) ||
                    !as.character(rhs[[1L]]) %in% c("seq_along", "seq_len"))
                    producers <<- union(producers, target)
            }
            if (name == "for") control <- union(control, all.vars(rhs))
        }
        fun <- distributions[[name]]
        if (!is.null(fun)) {
            matched <- tryCatch(suppressWarnings(match.call(fun, x, envir = emptyenv())),
                                error = function(e) NULL)
            # Dots can prevent static matching. Protect the supplied inputs
            # and leave the original call and argument matching to R.
            if (is.null(matched)) inputs <<- union(inputs, all.vars(x))
            for (key in intersect(names(matched), distribution_options))
                inputs <<- union(inputs, all.vars(matched[[key]]))
        }
        for (i in seq_along(x)[-1L]) visit(x[[i]], control)
    }
    visit(expr)
    for (i in seq_along(defaults)) visit(defaults[[i]])

    # Follow aliases, array stores and loop-carried assignments to a fixed
    # point. Keep the session registry shared when no local work feeds a flag.
    sources <- intersect(inputs, names(definitions))
    if (!length(sources)) return(registry)
    repeat {
        reads <- unlist(definitions[sources], use.names = FALSE)
        more <- setdiff(intersect(reads, names(definitions)), sources)
        if (!length(more)) break
        sources <- c(sources, more)
    }
    sources <- intersect(sources, producers)
    if (!length(sources)) return(registry)
    with_flag_sources(registry, sources)
}

with_flag_sources <- function(registry, sources) {
    local <- list2env(as.list(registry, all.names = TRUE), parent = emptyenv())
    attributes(local) <- attributes(registry)
    attr(local, "flag_sources") <- sources
    local
}

# Detached right-hand sides retain their assignment's arithmetic policy.
# A separate branch test has no output slot and can suppress multiple writes.
expression_registry <- function(registry, output = NULL) {
    sources <- attr(registry, "flag_sources")
    if (is.character(sources) && (is.null(output) || output %in% sources))
        with_flag_sources(registry, TRUE)
    else registry
}

# Rcpp and extendr produce a .Call expression with a literal address, a
# registered symbol in the package namespace, or a name and PACKAGE.
provider_symbol <- function(f) {
    expr <- body(f)
    if (is.call(expr) && identical(expr[[1L]], quote(`{`)) && length(expr) == 2L)
        expr <- expr[[2L]]
    if (!is.call(expr) || !identical(expr[[1L]], quote(.Call)))
        stop("Expected an Rcpp or extendr export", call. = FALSE)
    # Only direct exports forward each formal unchanged, in native order.
    actual <- as.list(expr)[-(1:2)]
    actual$PACKAGE <- NULL
    expected <- lapply(names(formals(f)), as.name)
    if (!identical(unname(actual), expected))
        stop("Expected a direct scalar export", call. = FALSE)
    symbol <- expr[[2L]]
    if (is.symbol(symbol)) {
        symbol <- get(as.character(symbol), environment(f))
    } else if (is.character(symbol) && is.character(expr$PACKAGE)) {
        symbol <- getNativeSymbolInfo(symbol, PACKAGE = expr$PACKAGE)
    }
    if (inherits(symbol, "NativeSymbolInfo")) symbol <- symbol$address
    if (typeof(symbol) != "externalptr" ||
        !inherits(symbol, c("NativeSymbol", "RegisteredNativeSymbol")))
        stop("Cannot identify the provider's native symbol", call. = FALSE)
    symbol
}

# One library can publish several typed scalar entry points.
provider_records <- function(provider, envir, use_provider = TRUE) {
    if (!is.function(provider) || is.primitive(provider) || length(formals(provider)))
        stop("Expected a registration function with no arguments", call. = FALSE)
    owner <- provider_symbol(provider)
    entries <- provider()
    keys <- names(entries)
    if (!is.list(entries) || !length(entries) || is.null(keys) ||
        anyNA(keys) || any(!nzchar(keys)) || anyDuplicated(keys))
        stop("Expected a named list of scalar functions", call. = FALSE)
    # Validate the entire set before publishing any entries.
    records <- lapply(keys, function(name) {
        if (grepl("::", name, fixed = TRUE))
            stop("Use the unqualified export name for ", name, call. = FALSE)
        # A factory may receive the provider without importing its exports.
        # An explicit registration environment remains authoritative.
        scope <- if (use_provider && !exists(name, envir, inherits = FALSE))
            environment(provider) else envir
        f <- get(name, scope, inherits = FALSE)
        if (!is.function(f) || is.primitive(f) || "..." %in% names(formals(f)))
            stop("Expected a fixed-arity function for ", name, call. = FALSE)
        target <- user_target(entries[[name]], length(formals(f)))
        if (is.null(target))
            stop("Invalid scalar pointer or arity for ", name, call. = FALSE)
        list(target = target, params = formals(f), package = NULL, fun = f,
             owner = owner, symbol = provider_symbol(f))
    })
    names(records) <- keys
    records
}

# A mapping can refer to an existing export or supply a registration
# function locally. Only typed scalar addresses are eligible for the JIT.
native_records <- function(native, envir, use_provider = TRUE) {
    if (is.null(native) || (is.list(native) && !length(native))) return(list())
    keys <- names(native)
    if (!is.list(native) || is.null(keys) || anyNA(keys) || any(!nzchar(keys)) ||
        anyDuplicated(keys) || any(grepl("::", keys, fixed = TRUE)))
        stop("native must be a list with unique, nonempty function names", call. = FALSE)

    registered <- as.list(.session$registry, all.names = TRUE)
    records <- lapply(keys, function(key) {
        f <- native[[key]]
        if (!is.function(f) || is.primitive(f))
            stop("Expected a native function for ", key, call. = FALSE)
        if (!length(formals(f))) {
            entries <- provider_records(f, envir, use_provider)
            if (length(entries) == 1L) return(entries[[1L]])
            if (!is.null(entries[[key]])) return(entries[[key]])
            stop("Use an exported function name to select a provider entry for ", key,
                 call. = FALSE)
        }
        for (entry in registered) {
            if (!is.null(entry$target) && identical(entry$fun, f)) return(entry)
        }
        # An ordinary export takes R objects. Preserve its generated R
        # interface when the library has supplied no scalar signature.
        provider_symbol(f)
        list(target = NULL, params = formals(f), package = NULL, fun = f)
    })
    names(records) <- keys
    records
}

# Publish a fresh lookup table. Existing plans retain their own mappings,
# and removing a user override automatically restores a built-in entry.
set_registrations <- function(entries, aliases) {
    registry <- .registry
    if (length(entries)) {
        registry <- list2env(as.list(.registry, all.names = TRUE), parent = emptyenv())
        list2env(entries, envir = registry)
    }
    .session$entries <- entries
    .session$aliases <- aliases
    .session$registry <- registry
    invisible(NULL)
}

#' @export
native_register <- function(..., envir = parent.frame()) {
    supplied <- list(...)
    if (!length(supplied)) stop("Supply a native function or provider", call. = FALSE)
    provider <- FALSE
    if (length(supplied) == 1L && is.null(names(supplied))) {
        item <- supplied[[1L]]
        provider <- is.function(item) && !length(formals(item))
        if (is.list(item)) {
            supplied <- item
        } else if (!provider) {
            name <- substitute(list(...))[[2L]]
            if (!is.symbol(name)) stop("Supply a name for the native function", call. = FALSE)
            names(supplied) <- as.character(name)
        }
    }
    records <- if (provider) provider_records(item, envir, missing(envir)) else
        native_records(supplied, envir, missing(envir))
    keys <- names(records)
    entries <- .session$entries
    entries[keys] <- records
    if (provider) {
        aliases <- setdiff(.session$aliases, keys)
        # Qualified exports remain distinct when packages share a name.
        exports <- if (isNamespace(envir)) intersect(keys, getNamespaceExports(envir))
        if (length(exports))
            entries[paste0(getNamespaceName(envir), "::", exports)] <- records[exports]
    } else {
        aliases <- union(.session$aliases, keys)
    }
    set_registrations(entries, aliases)
}

#' @export
native_unregister <- function(...) {
    supplied <- list(...)
    entries <- .session$entries
    if (!length(supplied)) return(set_registrations(list(), character()))
    valid <- function(x) is.character(x) && !anyNA(x) && all(nzchar(x))
    if (!all(vapply(supplied, valid, logical(1))))
        stop("Supply registration names as character strings", call. = FALSE)
    keys <- unlist(supplied, use.names = FALSE)
    # The bare export name also selects its package-qualified entries.
    remove <- names(entries) %in% keys | sub("^[^:]+::", "", names(entries)) %in% keys
    set_registrations(entries[!remove], setdiff(.session$aliases, keys))
}

# Share the same session and local mappings between functions and loops.
native_bindings <- function(expr, native, envir, params = NULL) {
    records <- list()
    if (length(.session$aliases)) {
        used <- character()
        collect <- function(head) {
            name <- as.character(head)
            if (name %in% .session$aliases) used <<- c(used, name)
            head
        }
        map_calls(expr, collect)
        for (i in seq_along(params)) {
            if (is.call(params[[i]])) map_calls(params[[i]], collect)
        }
        keys <- intersect(.session$aliases, used)
        if (length(keys)) records <- mget(keys, .session$registry, inherits = FALSE)
    }
    local <- native_records(native, envir)
    records[names(local)] <- local
    if (!length(records)) return(list(functions = list(), registry = .session$registry))

    registry <- list2env(as.list(.session$registry, all.names = TRUE), parent = emptyenv())
    functions <- lapply(records, `[[`, "fun")
    for (key in names(records)) registry[[key]] <- records[[key]]
    list(functions = functions, registry = registry)
}

# Give the accelerated closure its own bindings. The same names must be
# available when an unsupported statement or a failed guard runs in R.
bind_function <- function(f, functions) {
    params <- formals(f)
    for (key in intersect(names(functions), names(params))) {
        params[[key]] <- functions[[key]]
        functions[[key]] <- NULL
    }
    if (!identical(params, formals(f))) formals(f) <- params
    if (length(functions))
        environment(f) <- list2env(functions, parent = environment(f))
    f
}

# A formal such as fun in f(x, fun) can select a different function on each
# call. Cache the plans for the combinations that are actually used.
argument_dispatch <- function(expr, state) {
    if (!length(state$formals)) return(NULL)
    keys <- intersect(state$formals, all.names(expr))
    if (!length(keys)) return(NULL)
    keys <- setdiff(keys, all.vars(expr))
    if (!length(keys)) return(NULL)
    entries <- as.list(state$registry, all.names = TRUE)
    entries <- Filter(function(x) !is.null(x$fun) && !is.null(x$target), entries)
    if (!length(entries)) return(NULL)
    cache <- new.env(parent = emptyenv())
    cache$keys <- keys
    cache$parameters <- lapply(keys, as.name)
    cache$functions <- lapply(entries, `[[`, "fun")
    cache$entries <- entries
    cache$registry <- list2env(as.list(state$registry, all.names = TRUE), parent = emptyenv())
    attr(cache$registry, "flag_sources") <- attr(state$registry, "flag_sources")
    cache$expr <- expr
    cache$plans <- new.env(parent = emptyenv())
    cache
}

argument_plan <- function(cache, frame) {
    ids <- native_matches(frame, cache$parameters, cache$functions)
    if (is.null(ids)) return(NULL)
    key <- paste(ids, collapse = ",")
    if (!exists(key, cache$plans, inherits = FALSE)) {
        for (i in seq_along(ids))
            cache$registry[[cache$keys[[i]]]] <- cache$entries[[ids[[i]]]]
        cache$plans[[key]] <- plan(cache$expr, cache$registry)
    }
    cache$plans[[key]]
}
