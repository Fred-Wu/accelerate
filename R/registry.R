# Entries live in the current accelerate namespace. Keep the original R function
# for binding checks and the provider's native symbol for DLL lifetime checks.
.registry <- new.env(parent = emptyenv())
.session <- new.env(parent = emptyenv())
.session$entries <- list()
.session$aliases <- character()
.session$registry <- .registry

.onLoad <- function(libname, pkgname) {
    providers <- rcpp_providers()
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
        .registry[[name]] <- record
        .registry[[paste0(package, "::", name)]] <- record
    }
    if (is.null(getOption("accelerate.numeric.mode")))
        options(accelerate.numeric.mode = "strict")
    if (is.null(getOption("accelerate.threads")))
        options(accelerate.threads = 2L)
    if (is.null(getOption("accelerate.showPlan")))
        options(accelerate.showPlan = FALSE)
}

# Rcpp and extendr produce a .Call expression with a literal address, a
# registered symbol in the package namespace, or a name and PACKAGE.
provider_symbol <- function(f) {
    expr <- body(f)
    ops <- list(quote(.Call))
    if (is.call(expr) && identical(expr[[1L]], quote(`{`)) && length(expr) == 2L) {
        ops[[2L]] <- expr[[1L]]
        expr <- expr[[2L]]
    }
    if (!is.call(expr) || !identical(expr[[1L]], quote(.Call)))
        stop("Expected an Rcpp or extendr export", call. = FALSE)
    # R must evaluate a dynamic PACKAGE argument on each call. Keep the
    # wrapper as the mapping, even when a scalar address is available.
    package_args <- which(names(expr) == "PACKAGE")
    if (length(package_args) > 1L) return(NULL)
    if (length(package_args)) {
        # .Call checks PACKAGE even for a fixed address. Its 1024-byte
        # buffer includes the terminator after native-encoding translation.
        pkg <- expr$PACKAGE
        if (!is.character(pkg) || is.object(pkg) || length(pkg) != 1L ||
            is.na(pkg) || Encoding(pkg) == "bytes" ||
            nchar(enc2native(pkg), type = "bytes") >= 1024L) return(NULL)
    }
    # Only direct exports forward each formal unchanged, in native order.
    actual <- as.list(expr)[-(1:2)]
    actual$PACKAGE <- NULL
    expected <- lapply(names(formals(f)), as.name)
    if (!identical(unname(actual), expected))
        stop("Expected a direct scalar export", call. = FALSE)
    symbol <- expr[[2L]]
    name <- value <- NULL
    if (is.symbol(symbol)) {
        if (as.character(symbol) %in% names(formals(f)))
            stop("Expected a fixed native symbol", call. = FALSE)
        name <- symbol
        value <- symbol <- get(as.character(name), environment(f))
    } else if (is.character(symbol) && is.character(expr$PACKAGE)) {
        symbol <- getNativeSymbolInfo(symbol, PACKAGE = expr$PACKAGE)
    }
    if (inherits(symbol, "NativeSymbolInfo")) symbol <- symbol$address
    if (typeof(symbol) != "externalptr" ||
        !inherits(symbol, c("NativeSymbol", "RegisteredNativeSymbol")))
        stop("Cannot identify the provider's native symbol", call. = FALSE)
    # A wrapper can look up a different symbol while the original DLL
    # remains loaded. Keep the binding for the runtime identity check.
    list(address = symbol, name = name, value = value, ops = ops)
}

# One library can publish several typed scalar entry points.
provider_records <- function(provider, envir, use_provider = TRUE) {
    if (!is.function(provider) || is.primitive(provider) || length(formals(provider)))
        stop("Expected a registration function with no arguments", call. = FALSE)
    owner <- provider_symbol(provider)$address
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
        symbol <- provider_symbol(f)
        if (is.null(symbol) || is.null(owner)) target <- NULL
        list(target = target, params = formals(f), package = NULL, fun = f,
             owner = owner, symbol = symbol)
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
    cache$expr <- expr
    cache$nullable <- state$nullable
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
        ptr <- plan(cache$expr, cache$registry)
        # Keep each retry with the functions selected for this plan.
        # A later invocation can select other exports for the same names.
        if (!is.null(ptr))
            attr(ptr, "checked") <- checked_expression(cache$expr, all.vars(cache$expr),
                                                        cache$nullable, registry = cache$registry)
        cache$plans[[key]] <- ptr
    }
    cache$plans[[key]]
}
