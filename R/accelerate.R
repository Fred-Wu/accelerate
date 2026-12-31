#' @export
accelerate <- function(f, native = NULL) {
    expr <- substitute(f)
    caller <- parent.frame()
    if (standalone_for(expr)) {
        code <- prepare_loop(expr, native, caller)
        # Run the block in the caller's return context, including R fallback.
        return(do.call(base::`{`, list(code), envir = caller))
    }
    if (!is.function(f)) stop("Expected a function or a for loop", call. = FALSE)
    if (is.primitive(f)) return(f)

    original <- body(f)
    bindings <- native_bindings(original, native, caller, formals(f))
    if (length(bindings$functions)) f <- bind_function(f, bindings$functions)
    bindings$scope <- environment(f)
    bindings$arguments <- intersect(names(bindings$functions), names(formals(f)))
    state <- rewrite_state(bindings$registry, names(formals(f)), original)
    bindings$nullable <- state$nullable
    rewritten <- rewrite_statement(original, state)
    ptr <- NULL
    if (identical(original, rewritten) && length(state$formals)) {
        ptr <- scalar_plan(original, lapply(state$formals, as.name),
                           bindings$registry, dispatch_scalar, bindings$scope)
        if (!is.null(ptr)) {
            rewritten <- as.call(list(dispatch_scalar, ptr, original))
            # Keep the complete body for scalar execution and inlining.
            # Preserve separate statements when the array chain cannot be fused.
            if (isTRUE(attr(ptr, "has_assignments"))) {
                statements <- partial_body(original, bindings)
                # A simple test or a bare argument can remain outside the
                # individual plans even though it belongs to this program.
                rewritten[[4L]] <- checked_expression(statements, state$formals, state$nullable,
                                                       registry = state$registry)
            }
        }
    }
    if (is.null(ptr)) rewritten <- partial_body(rewritten, bindings)
    if (!identical(original, rewritten)) {
        attrs <- attributes(f)
        body(f) <- rewritten
        attrs$srcref <- NULL
        attributes(f) <- attrs
        # Keep dispatch for functions that already have an application class.
        if (!is.object(f)) f <- new_accelerate(f)
    }
    f
}

# Inspect syntax before forcing f. A function literal or a function-producing
# expression must continue to take the ordinary function path.
standalone_for <- function(expr) {
    if (!is.call(expr)) return(FALSE)
    if (identical(expr[[1L]], quote(`for`))) return(TRUE)
    if (identical(expr[[1L]], quote(`{`))) {
        parts <- as.list(expr)[-1L]
    } else if (identical(expr[[1L]], quote(`if`))) {
        parts <- as.list(expr)[-c(1L, 2L)]
    } else {
        return(FALSE)
    }
    any(vapply(parts, standalone_for, logical(1)))
}

prepare_loop <- function(expr, native, caller) {
    bindings <- native_bindings(expr, native, caller)
    if (length(bindings$functions)) {
        # Keep assignments in the caller. Embed mapped functions at call
        # sites so neither native execution nor R fallback needs temporary
        # bindings in the user's workspace.
        attr(bindings$registry, "aliases") <- bindings$functions
        expr <- map_calls(expr, function(head) {
            f <- bindings$functions[[as.character(head)]]
            if (is.null(f)) head else f
        })
    }
    state <- rewrite_state(bindings$registry, NULL, expr)
    rewrite_statement(expr, state, once = TRUE)
}

# Inspect and bind the same unqualified call sites. Captured syntax and
# nested function definitions have their own rules for name resolution.
map_calls <- function(expr, resolve) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    captures <- c("function", "quote", "substitute", "expression", "alist", "bquote", "~")
    if (is.symbol(head)) {
        name <- as.character(head)
        if (name %in% captures) return(expr)
        expr[[1L]] <- resolve(head)
    } else if (is.call(head) && identical(head[[1L]], quote(`::`)) && length(head) == 3L) {
        if (identical(head[[2L]], quote(base)) && as.character(head[[3L]]) %in% captures)
            return(expr)
    } else {
        return(expr)
    }
    for (i in seq_along(expr)[-1L]) {
        if (is.call(expr[[i]])) expr[[i]] <- map_calls(expr[[i]], resolve)
    }
    expr
}

rewrite_state <- function(registry, params, expr) {
    # A local result (including a dimension returned by a helper) can
    # feed a later plan. The binding check distinguishes supplied NULLs.
    nullable <- character()
    collect <- function(x) {
        if (!is.call(x) || !is.symbol(x[[1L]])) return()
        op <- as.character(x[[1L]])
        if (op == "for" && length(x) == 4L && is.symbol(x[[2L]]))
            nullable <<- union(nullable, as.character(x[[2L]]))
        if (op %in% c("<-", "=") && length(x) == 3L && is.symbol(x[[2L]])) {
            rhs <- x[[3L]]
            if ((is.call(rhs) && !native_call(rhs, registry)) ||
                (is.symbol(rhs) && as.character(rhs) %in% nullable))
                nullable <<- union(nullable, as.character(x[[2L]]))
        }
        if (op %in% c("{", "if", "for", "while", "repeat"))
            for (i in seq_along(x)[-1L]) if (is.call(x[[i]])) collect(x[[i]])
    }
    collect(expr)
    list(registry = registry, formals = params, nullable = nullable)
}

# Only visit statement positions. Calls such as quote(), substitute() and
# arbitrary functions may capture their arguments as unevaluated syntax.
rewrite_statement <- function(expr, state, once = FALSE) {
    if (!is.call(expr) || !is.symbol(expr[[1L]])) return(expr)
    op <- as.character(expr[[1L]])
    if (op %in% c("for", "while", "repeat")) {
        cache <- argument_dispatch(expr, state)
        if (!is.null(cache)) {
            # Unmatched arguments can still permit inlining or nested plans.
            fallback <- rewrite_r_loop(expr, op, state)
            return(loop_call(cache, expr, fallback, state))
        }
        ptr <- plan(expr, state$registry, once)
        if (is.null(ptr)) return(rewrite_r_loop(expr, op, state))
        # The same counter can change storage between loops. When the
        # actual types disagree, compile each child with its own binding.
        if (isTRUE(attr(ptr, "typed_reuse")))
            return(loop_call(ptr, expr, rewrite_r_loop(expr, op, state), state))

        # R can byte-compile the original loop with the enclosing function.
        return(loop_call(ptr, expr, state = state))
    }
    if (op == "{" && length(expr) > 2L) expr <- fused_passes(expr, state, once)
    if (op %in% c("{", "if")) {
        start <- if (op == "{") 2L else 3L
        if (length(expr) >= start) {
            for (i in start:length(expr)) {
                if (is.call(expr[[i]])) expr[[i]] <- rewrite_statement(expr[[i]], state, once)
            }
        }
    }
    expr
}

rewrite_r_loop <- function(expr, op, state) {
    # An enclosing R loop can execute an inner plan repeatedly, even in
    # a standalone block. Give those plans the same policy as functions.
    body_pos <- switch(op, "for" = 4L, "while" = 3L, "repeat" = 2L)
    if (length(expr) == body_pos && is.call(expr[[body_pos]])) {
        child <- rewrite_statement(expr[[body_pos]], state)
        if (identical(child, expr[[body_pos]])) {
            ptr <- inline_plan(expr, state$registry)
            if (!is.null(ptr)) return(loop_call(ptr, expr, state = state))
        }
        expr[[body_pos]] <- child
    }
    expr
}

# R interrupts have no error message. Give the caller's interrupt handlers
# the original condition and use R's top-level abort if none handles it.
signal_failure <- function(condition) {
    if (!inherits(condition, "interrupt")) stop(condition)
    signalCondition(condition)
    invokeRestart("abort")
}

# A promise can install a new binding for an operator that R has already
# resolved. Retain just the calls leading to that read. Later operands and
# loop bodies still look up their functions in the original environment.
resolved_prefix <- function(expr, input) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    if (is.function(head)) return(expr)
    if (is.call(head)) {
        expr[[1L]] <- getExportedValue(as.character(head[[2L]]), as.character(head[[3L]]))
    } else {
        name <- as.character(head)
        op <- get0(name, baseenv(), inherits = FALSE)
        if (is.null(op)) op <- getExportedValue("stats", name)
        expr[[1L]] <- op
    }
    positions <- if (is.symbol(head) && as.character(head) %in% c("for", "<-", "="))
        3L else seq_along(expr)[-1L]
    for (i in positions) {
        if (as.character(input) %in% all.vars(expr[[i]])) {
            expr[[i]] <- resolved_prefix(expr[[i]], input)
            break
        }
    }
    expr
}

# Only numerical operands cross this boundary. Inspect storage and dimensions
# directly so a class cannot opt in through an S3 method.
numerical_input <- function(x, nullable = FALSE) {
    # R can produce NULL for an empty loop's counter or nrow/ncol of a vector.
    if (nullable && is.null(x) && local_null(substitute(x), parent.frame())) return(x)
    dims <- attr(x, "dim", exact = TRUE)
    if (is.object(x) || isS4(x) || !typeof(x) %in% c("integer", "double", "logical") ||
        (!is.null(dims) && length(dims) != 2L)) {
        stop("Unsupported numerical input: ", class(x)[1L],
             ". Expected an integer, double or logical scalar, vector or matrix.",
             call. = FALSE)
    }
    x
}

# An input may be a promise, an active binding or a value on a skipped
# branch. Check it where the numerical expression actually reads it.
checked_expression <- function(expr, inputs, nullable = character(), frame = NULL,
                               registry = NULL) {
    seen <- FALSE
    visit <- function(x) {
        if (!is.call(x)) {
            seen <<- TRUE
            if (is.symbol(x) && as.character(x) %in% inputs)
                return(as.call(list(numerical_input, x, as.character(x) %in% nullable)))
            return(x)
        }
        op <- x[[1L]]
        # Embedded dispatchers check the inputs of their own expressions.
        if (identical(op, dispatch_scalar) || identical(op, dispatch_result) ||
            identical(op, dispatch_call) || identical(op, dispatch_loop) ||
            identical(op, dispatch_fused)) return(x)
        # An earlier argument can replace any later function, including
        # a base operator. The replacement sees the original promises.
        name <- call_name(x)
        named <- !is.null(name) && !name %in%
            c("{", "if", "return", "<-", "=", "for", "while", "repeat")
        if (named && is.call(op)) {
            expected <- getExportedValue(as.character(op[[2L]]), as.character(op[[3L]]))
        } else if (named && is.null(frame)) {
            # The invocation frame is unavailable when building a loop or
            # statement alternative. A helper is resolved when R calls it.
            entry <- registry[[name]]
            expected <- if (!is.null(entry$fun)) entry$fun else if (!is.null(entry$package))
                getExportedValue(entry$package, name) else get0(name, baseenv(), inherits = FALSE)
        } else {
            named <- named && seen
        }
        if (named) original <- x
        start <- 2L
        if (identical(op, quote(`for`))) {
            # The sequence can read the previous value of the counter.
            x[[3L]] <- visit(x[[3L]])
            nullable <<- union(nullable, as.character(x[[2L]]))
            x[[4L]] <- visit(x[[4L]])
            return(x)
        }
        if (is.symbol(op) && as.character(op) %in% c("<-", "=")) {
            start <- 3L
            lhs <- x[[2L]]
            if (is.call(lhs)) {
                for (i in 3L:length(lhs)) lhs[[i]] <- visit(lhs[[i]])
                x[[2L]] <- lhs
            }
        }
        if (length(x) >= start)
            for (i in start:length(x)) x[[i]] <- visit(x[[i]])
        if (start == 3L && is.call(lhs) && as.character(lhs[[2L]]) %in% inputs) {
            # Keep ordinary writes in the caller so R can update in place.
            # An active destination requires a replacement function to
            # check the actual value without a second getter invocation.
            active <- x
            active[[2L]][[1L]] <- call(":::", as.name("accelerate"), as.name("numerical_element"))
            x[[3L]] <- as.call(list(checked_store, x[[3L]], lhs[[2L]]))
            return(as.call(list(dispatch_store, as.character(lhs[[2L]]), active, x)))
        }
        if (start == 3L && is.symbol(lhs)) {
            # The right hand side has checked its external operands. A
            # numerical calculation can itself yield a NULL intermediate.
            nullable <<- union(nullable, as.character(lhs))
        }
        if (named && !identical(original, x)) {
            if (!is.null(frame) && is.symbol(op)) expected <- get(name, frame, mode = "function")
            return(as.call(list(dispatch_call, expected, original, x)))
        }
        x
    }
    visit(expr)
}

dispatch_store <- function(name, active, ordinary) {
    scope <- binding_scope(name, parent.frame())
    if (!identical(scope, emptyenv()) && bindingIsActive(name, scope))
        active else ordinary
}

checked_store <- function(value, target) {
    force(value)
    numerical_input(target)
    value
}

`numerical_element<-` <- function(target, ..., value) {
    target <- numerical_input(target)
    retry_numerical(target[...] <- value,
                    replacement = substitute(`[<-`(`*tmp*`, ..., value = value)))
    target
}

# Show the original call to condition handlers, including when R had to
# evaluate a promise before its storage type could be checked.
retry_numerical <- function(expr, operands = NULL, replacement = NULL, invocation = NULL,
                            guards = NULL) {
    # Native diagnostics can be attributed to the innermost R closure.
    # Give that frame a known call and restore the user's invocation.
    invoke <- function() expr
    evaluation <- substitute(expr)
    original <- function(x) {
        if (!is.call(x)) return(x)
        if (length(guards) && identical(x[[1L]], quote(`{`))) {
            if (length(x) == 3L && is.symbol(x[[2L]]) && as.character(x[[2L]]) %in% guards)
                return(x[[3L]])
            if (length(x) == 4L && identical(x[[4L]], quote(..accelerate_rhs)))
                return(original(x[[2L]][[3L]]))
        }
        if (identical(x[[1L]], numerical_input)) return(x[[2L]])
        if (identical(x[[1L]], checked_store)) return(original(x[[2L]]))
        if (identical(x[[1L]], dispatch_call) || identical(x[[1L]], dispatch_scalar) ||
            identical(x[[1L]], dispatch_result)) return(x[[3L]])
        for (i in seq_along(x)[-1L]) {
            if (is.call(x[[i]])) x[[i]] <- original(x[[i]])
        }
        x
    }
    restore_call <- function(cnd) {
        call <- conditionCall(cnd)
        if (is.null(call)) return()
        if (!is.null(invocation) && (identical(call, quote(invoke())) ||
            (!is.null(operands) && identical(call, evaluation)))) {
            source <- invocation
        } else if (!is.null(replacement) &&
            identical(call, quote(`[<-`(`*tmp*`, ..., value = value)))) {
            source <- original(replacement)
        } else if (!is.null(operands)) {
            source <- do.call(substitute, list(call, operands))
        } else {
            source <- original(call)
        }
        if (identical(source, call)) return()
        cnd$call <- source
        if (inherits(cnd, "error")) stop(cnd)
        warning(cnd)
        invokeRestart("muffleWarning")
    }
    withCallingHandlers(if (missing(invocation)) expr else invoke(),
                        warning = restore_call, error = restore_call)
}

# The original expression remains a promise in the function's own frame.
# NULL keeps the original R fallback. Returning the plan requests its
# statement-level alternative in the same frame as the original body.
dispatch_scalar <- function(ptr, original, statements) {
    frame <- parent.frame()
    value <- scalar_result(ptr, frame)
    # A symbol requests the next argument that R must evaluate before the
    # first operation. Recheck bindings and shapes after each such read.
    input <- NULL
    while (is.symbol(value)) {
        input <- value
        eval(input, envir = frame)
        value <- scalar_result(ptr, frame)
    }
    if (is.null(value) || is.character(value)) {
        # Calls crossing a function boundary only materialise literal inputs.
        resolve <- !is.null(input) && !isTRUE(attr(ptr, "function_calls"))
        if (is.null(value) && !resolve) return(original)
        retry <- substitute(original)
        if (is.character(value)) retry <- checked_expression(retry, value, attr(ptr, "nullable"), frame)
        if (resolve) retry <- resolved_prefix(retry, input)
        return(retry_numerical(do.call(base::`{`, list(retry), envir = frame)))
    }
    if (!missing(statements) && identical(value, ptr)) return(retry_numerical(statements))
    if (inherits(value, "condition")) signal_failure(value)
    value
}

# A nested fallback can have its own dispatcher. Keep the plain loop
# available if forcing the sequence input changes an operator binding.
loop_call <- function(ptr, expr, fallback = expr, state = NULL) {
    args <- list(dispatch_loop, ptr, fallback)
    if (!identical(expr, fallback)) args[[4L]] <- expr
    # Keep the checked loop in the same compilation context as the original.
    # Interpreted and byte-compiled subassignments can read active bindings
    # differently. A dynamic callback plan is only known at invocation time.
    if (!is.environment(ptr))
        args$checked <- checked_expression(fallback, all.vars(expr), state$nullable,
                                           registry = state$registry)
    keys <- intersect(all.vars(expr), state$formals)
    if (length(keys) && identical(expr, fallback)) {
        # A promise records whether the corresponding argument has already
        # passed validation. The data itself stays in its original variable.
        guards <- paste0("..accelerate_input_", seq_along(keys))
        names(guards) <- keys
        if (!any(c(guards, "..accelerate_rhs") %in% all.names(expr))) {
            args$delayed <- guarded_loop(expr, guards)
            args$guards <- guards
        }
    }
    as.call(args)
}

guarded_loop <- function(expr, guards) {
    guard <- function(x) {
        if (is.symbol(x) && as.character(x) %in% names(guards))
            as.name(guards[[as.character(x)]])
    }
    visit <- function(x) {
        if (!is.call(x)) {
            check <- guard(x)
            if (is.null(check)) return(x)
            return(as.call(list(quote(`{`), check, x)))
        }
        op <- call_name(x)
        if (is.null(op)) return(x)
        start <- if (op %in% c("for", "<-", "=")) 3L else 2L
        if (length(x) >= start)
            for (i in start:length(x)) x[i] <- list(visit(x[[i]]))
        if (op %in% c("<-", "=") && is.call(x[[2L]])) {
            lhs <- x[[2L]]
            for (i in 3L:length(lhs)) lhs[i] <- list(visit(lhs[[i]]))
            x[[2L]] <- lhs
            check <- guard(lhs[[2L]])
            # R evaluates the RHS before reading the destination. Check the
            # existing array at that point, without retaining a second copy.
            if (!is.null(check)) x[[3L]] <- substitute({
                ..accelerate_rhs <- rhs
                check
                ..accelerate_rhs
            }, list(check = check, rhs = x[[3L]]))
        }
        x
    }
    visit(expr)
}

retry_delayed <- function(expr, guards, frame) {
    install <- function(key) {
        force(key)
        delayedAssign(guards[[key]], {
            numerical_input(get(key, frame))
            NULL
        }, assign.env = frame)
    }
    installed <- character()
    on.exit(suspendInterrupts({
        if (exists("..accelerate_rhs", frame, inherits = FALSE))
            installed <- c(installed, "..accelerate_rhs")
        rm(list = installed, envir = frame)
    }))
    suspendInterrupts(for (key in names(guards)) {
        install(key)
        installed <- c(installed, guards[[key]])
    })
    retry_numerical(expr, guards = guards)
}

# Embedding this closure keeps dispatch independent of names in the caller.
dispatch_loop <- function(ptr, original, plain, checked, delayed, guards) {
    frame <- parent.frame()
    if (is.environment(ptr)) {
        ptr <- argument_plan(ptr, frame)
        if (is.null(ptr)) return(original)
    }
    input <- NULL
    result <- needs_r(ptr, frame, TRUE)
    if (is.symbol(result)) {
        input <- result
        eval(input, envir = frame)
        result <- needs_r(ptr, frame, FALSE)
    }
    if (is.character(result) || (isTRUE(result) && !is.null(input))) {
        loop <- if (missing(plain)) substitute(original) else substitute(plain)
        if (!is.null(input)) {
            sequence <- loop[[3L]]
            ops <- setdiff(all.names(sequence), all.vars(sequence))
            if (base_visible(c("for", ops), frame)) input <- NULL
        }
        if (is.null(input)) {
            if (isTRUE(result)) return(original)
            pending <- attr(result, "delayed")
            if (length(pending) && !missing(delayed) && all(pending %in% names(guards)) &&
                !environmentIsLocked(frame) &&
                !any(vapply(c(guards, "..accelerate_rhs"), exists, logical(1L),
                            envir = frame, inherits = FALSE)))
                return(retry_delayed(delayed, guards, frame))
            if (!missing(checked)) return(retry_numerical(checked))
        }
        if (is.character(result)) {
            cached <- attr(ptr, "checked")
            loop <- if (is.null(cached)) checked_expression(loop, result) else cached
        }
        if (!is.null(input)) loop <- resolved_prefix(loop, input)
        return(retry_numerical(do.call(base::`{`, list(loop), envir = frame)))
    }
    if (!is.logical(result)) signal_failure(result)
    if (result) original
}

# Internal counters distinguish native execution from a correct R fallback.
loop_stats <- function(f) {
    counters <- c("kernels", "runs", "retries", "compile_seconds")
    native <- c(counters, "simd_elements", "update_panels", "register_columns", "compact_kernels",
                "fixed_updates", "unrolled_by_2", "unrolled_by_4", "reduction_tiles",
                "jammed_by_2", "jammed_by_4", "jammed_by_8", "workers", "packed_panels",
                "shared_panels")
    helper <- c(counters, "iterations", "inlined")
    visit <- function(x) {
        if (!is.call(x)) return(NULL)
        if (identical(x[[1L]], dispatch_loop) || identical(x[[1L]], dispatch_fused) ||
            identical(x[[1L]], dispatch_result) ||
            identical(x[[1L]], dispatch_scalar)) {
            ptr <- x[[2L]]
            if (is.environment(ptr)) {
                results <- lapply(as.list(ptr$plans), stats)
                result <- Reduce(`+`, Filter(Negate(is.null), results), init = numeric(length(native)))
            } else {
                result <- stats(ptr)
            }
            if (is.null(result)) return(NULL)
            # A mapped argument can select a nested plan.
            if (result[2L] == 0 && identical(x[[1L]], dispatch_loop) && is.environment(ptr)) {
                other <- visit(x[[3L]])
                if (length(other)) return(other)
            }
            names(result) <- if (length(result) == length(helper)) helper else native
            # A reused counter can select the whole nest on one call and
            # separately typed child loops on the next. Report both paths.
            typed <- identical(x[[1L]], dispatch_loop) && isTRUE(attr(ptr, "typed_reuse"))
            if (typed || identical(x[[1L]], dispatch_fused) ||
                (identical(x[[1L]], dispatch_scalar) && length(x) == 4L)) {
                children <- visit(x[[if (typed) 3L else length(x)]])
                if (any(vapply(children, `[[`, numeric(1L), "kernels") > 0)) {
                    if (result[["kernels"]] == 0) return(children)
                    return(c(list(result), children))
                }
            }
            return(list(result))
        }
        if (!is.symbol(x[[1L]]) && !is.call(x[[1L]]) &&
            !identical(x[[1L]], base::`{`)) return(NULL)
        unlist(lapply(as.list(x)[-1L], visit), recursive = FALSE)
    }
    visit(body(f))
}
