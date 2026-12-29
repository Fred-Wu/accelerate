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
    state <- rewrite_state(bindings$registry, names(formals(f)))
    rewritten <- rewrite_kernels(original, state, params = formals(f))
    ptr <- NULL
    if (!state$r_loop && identical(original, rewritten) && length(state$formals)) {
        ptr <- scalar_plan(original, lapply(state$formals, as.name),
                           bindings$registry, dispatch_scalar)
        if (!is.null(ptr)) {
            rewritten <- as.call(list(dispatch_scalar, ptr, original))
            # Keep the complete body for scalar execution and inlining.
            # Preserve separate statements when the array chain cannot be fused.
            if (isTRUE(attr(ptr, "has_assignments")))
                rewritten[[4L]] <- partial_body(original, bindings$registry)
        }
    }
    if (is.null(ptr)) rewritten <- partial_body(rewritten, bindings$registry)
    if (!identical(original, rewritten)) {
        attrs <- attributes(f)
        body(f) <- rewritten
        attrs$srcref <- NULL
        attributes(f) <- attrs
        # Keep dispatch for functions that already have an application class.
        if (!is.object(f)) f <- new_accelerate(f)
    }
    # Keep ordinary calls in their original frame. R's byte compiler
    # preserves promises, function lookup and non-local control flow.
    if (state$r_loop) return(compiler::cmpfun(f))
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
    state <- rewrite_state(bindings$registry, NULL)
    rewrite_kernels(expr, state, once = TRUE)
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

rewrite_state <- function(registry, params) {
    state <- new.env(parent = emptyenv())
    state$registry <- registry
    state$r_loop <- FALSE
    state$formals <- params
    state
}

# Relax rounding only for a complete numerical block. An R statement
# anywhere in the block can arrange to read an intermediate value later.
rewrite_kernels <- function(expr, state, once = FALSE, params = NULL) {
    code <- rewrite_statement(expr, state, once)
    # Executable defaults are part of the surrounding R computation.
    if (identical(code, expr) || any(vapply(params, is.call, logical(1L)))) return(code)
    parts <- if (is.call(code) && identical(code[[1L]], quote(`{`)))
        as.list(code)[-1L] else list(code)
    steps <- vector("list", length(parts))
    for (i in seq_along(parts)) {
        step <- kernel_step(parts[[i]], i == length(parts))
        if (is.null(step)) return(code)
        steps[[i]] <- step
    }
    link_outputs(steps)
    code
}

# The only surrounding operations are slot initialization, buffer allocation
# and returning results. R performs them in the original function frame.
kernel_step <- function(x, last) {
    if (last && is.symbol(x)) return(list(character(), list(x), NULL))
    if (!is.call(x)) return(NULL)
    head <- x[[1L]]
    if (identical(head, dispatch_loop) || identical(head, dispatch_fused)) {
        if (typeof(x[[2L]]) == "externalptr") return(x[[2L]])
        return(NULL)
    }
    if (!is.symbol(head)) return(NULL)
    ops <- as.character(head)
    if (last) {
        if (!ops %in% c("list", "c", "return", "invisible")) return(NULL)
        args <- as.list(x)[-1L]
        if (!all(vapply(args, is.symbol, logical(1L)))) return(NULL)
        return(list(ops, args, NULL))
    }
    if (!ops %in% c("<-", "=") || length(x) != 3L || !is.symbol(x[[2L]])) return(NULL)
    rhs <- x[[3L]]
    while (is.call(rhs)) {
        if (length(rhs) != 2L || !is.symbol(rhs[[1L]])) return(NULL)
        op <- as.character(rhs[[1L]])
        if (!op %in% c("+", "-", "length", "nrow", "ncol", "numeric", "double",
                       "integer", "logical")) return(NULL)
        ops <- c(ops, op)
        rhs <- rhs[[2L]]
    }
    if (is.symbol(rhs)) inputs <- list(rhs)
    else if (typeof(rhs) %in% c("integer", "double", "logical") && !is.object(rhs))
        inputs <- list()
    else return(NULL)
    list(ops, inputs, x[[2L]])
}

# Only visit statement positions. Calls such as quote(), substitute() and
# arbitrary functions may capture their arguments as unevaluated syntax.
rewrite_statement <- function(expr, state, once = FALSE) {
    if (!is.call(expr) || !is.symbol(expr[[1L]])) return(expr)
    op <- as.character(expr[[1L]])
    if (op %in% c("for", "while", "repeat")) {
        cache <- argument_dispatch(expr, state)
        if (!is.null(cache)) {
            # Unsupported or unmatched function arguments retain the usual
            # compiled callback and nested-loop paths.
            fallback <- rewrite_r_loop(expr, op, state)
            return(loop_call(cache, expr, fallback))
        }
        ptr <- plan(expr, state$registry, once)
        if (is.null(ptr)) return(rewrite_r_loop(expr, op, state))
        # The same counter can change storage between loops. When the
        # actual types disagree, compile each child with its own binding.
        if (isTRUE(attr(ptr, "typed_reuse")))
            return(loop_call(ptr, expr, rewrite_r_loop(expr, op, state)))

        # Leave the original loop as a promise in the caller. R can then
        # byte-compile the fallback along with the surrounding function.
        return(loop_call(ptr, expr))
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
    state$r_loop <- TRUE
    # An enclosing R loop can execute an inner plan repeatedly, even in
    # a standalone block. Give those plans the same policy as functions.
    body_pos <- switch(op, "for" = 4L, "while" = 3L, "repeat" = 2L)
    if (length(expr) == body_pos && is.call(expr[[body_pos]])) {
        child <- rewrite_statement(expr[[body_pos]], state)
        if (identical(child, expr[[body_pos]])) {
            fallback <- if (op == "for") guarded_loop(expr, state) else expr
            return(callback_loop(expr, fallback, state$registry))
        }
        expr[[body_pos]] <- child
    }
    return(expr)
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

# The original expression remains a promise in the function's own frame.
# NULL keeps the original R fallback. Returning the plan requests its
# statement-level alternative in the same frame as the original body.
dispatch_scalar <- function(ptr, original, statements) {
    frame <- parent.frame()
    value <- scalar_result(ptr, frame)
    # A symbol requests the next argument that R must evaluate before the
    # first operation. Recheck bindings and shapes after each such read.
    while (is.symbol(value)) {
        input <- value
        eval(input, envir = frame)
        value <- scalar_result(ptr, frame)
        if (is.null(value)) {
            retry <- resolved_prefix(substitute(original), input)
            return(do.call(base::`{`, list(retry), envir = frame))
        }
    }
    if (is.null(value)) return(original)
    if (!missing(statements) && identical(value, ptr)) return(statements)
    if (inherits(value, "condition")) signal_failure(value)
    value
}

# A guarded or nested fallback has its own dispatcher. Keep the plain loop
# available if forcing the sequence input changes an operator binding.
loop_call <- function(ptr, expr, fallback = expr) {
    args <- list(dispatch_loop, ptr, fallback)
    if (!identical(expr, fallback)) args[[4L]] <- expr
    as.call(args)
}

# Embedding this closure keeps dispatch independent of names in the caller.
dispatch_loop <- function(ptr, original, plain) {
    frame <- parent.frame()
    if (is.environment(ptr)) {
        ptr <- argument_plan(ptr, frame)
        if (is.null(ptr)) return(original)
    }
    result <- needs_r(ptr, frame, TRUE)
    if (is.symbol(result)) {
        input <- result
        eval(input, envir = frame)
        result <- needs_r(ptr, frame, FALSE)
        if (isTRUE(result)) {
            loop <- if (missing(plain)) substitute(original) else substitute(plain)
            sequence <- loop[[3L]]
            ops <- setdiff(all.names(sequence), all.vars(sequence))
            if (base_visible(c("for", ops), frame)) return(original)
            retry <- resolved_prefix(loop, input)
            return(do.call(base::`{`, list(retry), envir = frame))
        }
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
    helper <- c(counters, "iterations", "direct", "inlined")
    visit <- function(x) {
        if (!is.call(x)) return(NULL)
        operands <- identical(x[[1L]], dispatch_operands)
        if (operands || identical(x[[1L]], dispatch_loop) || identical(x[[1L]], dispatch_fused) ||
            identical(x[[1L]], dispatch_scalar) || identical(x[[1L]], advance_scan)) {
            ptr <- x[[2L]]
            if (is.environment(ptr)) {
                results <- lapply(as.list(ptr$plans), stats)
                result <- Reduce(`+`, Filter(Negate(is.null), results), init = numeric(length(native)))
            } else {
                result <- stats(ptr)
            }
            if (is.null(result)) return(NULL)
            # A mapped argument or guarded loop can select a nested plan.
            if (result[2L] == 0 && identical(x[[1L]], dispatch_loop) &&
                (is.environment(ptr) || length(result) == length(helper))) {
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
            if (operands) {
                children <- unlist(lapply(as.list(x)[-(1:3)], visit), recursive = FALSE)
                return(c(children, list(result)))
            }
            return(list(result))
        }
        if (!is.symbol(x[[1L]]) && !is.call(x[[1L]]) &&
            !identical(x[[1L]], base::`if`) && !identical(x[[1L]], base::`{`)) return(NULL)
        unlist(lapply(as.list(x)[-1L], visit), recursive = FALSE)
    }
    visit(body(f))
}
