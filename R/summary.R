# Inspect only the statement positions visited by the rewriter. In particular,
# a dispatcher's saved R expression and its alternative plans describe the
# same source code. Show the primary plan once.
#' @export
summary.accelerate <- function(object, ...) {
    parts <- plan_parts(body(object))
    native <- parts$plan[nzchar(parts$plan)] == "Native"
    coverage <- if (all(native)) "full" else if (any(native)) "partial" else "fallback"
    structure(list(coverage = coverage, parts = parts), class = "summary.accelerate")
}

#' @export
print.summary.accelerate <- function(x, ...) {
    label <- switch(x$coverage, full = "Fully accelerated", partial = "Partially accelerated",
                    fallback = "R fallback")
    cat("Planned coverage: ", label, "\n\n", sep = "")
    parts <- x$parts
    for (i in seq_len(nrow(parts))) {
        prefix <- strrep("  ", parts$depth[i])
        code <- strsplit(parts$code[i], "\n", fixed = TRUE)[[1L]]
        line <- paste0(prefix, code, collapse = "\n        ")
        cat(sprintf("%6s  %s\n", parts$plan[i], line))
        if (nzchar(parts$note[i])) cat("        ", prefix, "# ", parts$note[i], "\n", sep = "")
    }
    if (x$coverage != "fallback")
        cat("\nNative execution depends on inputs and function bindings.\n")
    invisible(x)
}

# R's deparser treats calls to some names as syntax even when they have
# different arguments. Use ordinary call notation when that loses operands.
syntax_shape <- function(expr) {
    n <- length(expr)
    switch(as.character(expr[[1L]]),
        "function" = n %in% 3:4 && is.pairlist(expr[[2L]]) &&
            (n == 3L || is.null(expr[[4L]]) || inherits(expr[[4L]], "srcref")),
        "if" = n %in% 3:4,
        "for" = n == 4L,
        "while" = , "<-" = , "=" = , "<<-" = n == 3L,
        "repeat" = , "(" = , "!" = n == 2L,
        "break" = , "next" = n == 1L,
        "[" = , "[[" = n >= 3L,
        TRUE
    )
}

# Generated calls can embed closures and S4 objects anywhere in the syntax.
# Keep their implementations and slots out of the enclosing function's code.
compact_objects <- function(expr) {
    if (typeof(expr) == "closure") {
        if (inherits(expr, "accelerate")) return(quote(`<accelerated function>`))
        return(quote(`<function>`))
    }
    if (isS4(expr)) return(quote(`<S4 object>`))
    if (typeof(expr) %in% c("language", "pairlist", "list", "expression")) {
        # Work on a plain copy so indexing embedded objects cannot call user methods.
        if (is.object(expr)) expr <- unclass(expr)
        if (is.call(expr) && is.symbol(expr[[1L]]) && !syntax_shape(expr))
            expr[[1L]] <- as.call(list(quote(`(`), expr[[1L]]))
        for (i in seq_along(expr)) {
            if (is.recursive(expr[[i]]) || isS4(expr[[i]]))
                expr[[i]] <- compact_objects(expr[[i]])
        }
    }
    expr
}

plan_code <- function(expr) {
    deparse1(compact_objects(expr), collapse = "\n", width.cutoff = 72L, backtick = TRUE,
             control = c("keepInteger", "keepNA", "niceNames"))
}

# With keep.source, a saved function can have copies of the dispatcher's
# source references. Match its definition in the package namespace.
plan_dispatcher <- function(head) {
    if (!identical(environment(head), environment(plan_dispatcher))) return(NULL)
    for (fun in list(dispatch_scalar, dispatch_loop, dispatch_result, dispatch_fused,
                     checked_expression, numerical_input)) {
        if (identical(head, fun)) return(fun)
        if (identical(formals(head), formals(fun)) &&
            identical(utils::removeSource(head), utils::removeSource(fun))) return(fun)
    }
    NULL
}

is_block <- function(expr, nonempty = FALSE) {
    if (!is.call(expr)) return(FALSE)
    if (is.object(expr)) expr <- unclass(expr)
    if (nonempty && length(expr) == 1L) return(FALSE)
    head <- expr[[1L]]
    identical(head, base::`{`) || identical(head, quote(`{`))
}

plan_parts <- function(expr, depth = 0L) {
    part <- function(code, plan = "R") data.frame(plan, code, note = "", depth)
    if (!is.call(expr)) return(part(plan_code(expr)))
    if (is.object(expr)) expr <- unclass(expr)
    head <- expr[[1L]]
    if (typeof(head) == "closure") {
        fun <- plan_dispatcher(head)
        if (identical(fun, checked_expression)) return(part(plan_code(expr[[3L]])))
        if (identical(fun, numerical_input)) return(part(plan_code(expr[[2L]])))
        if (!is.null(fun)) return(dispatch_parts(expr, fun, depth))
    }
    # The rewriter visits every argument after the test, including extra
    # arguments supplied to an ordinary function named `if`.
    extra <- identical(head, quote(`if`)) && length(expr) > 4L
    if (extra || is_block(expr)) {
        if (length(expr) == 1L) return(part("{}"))
        # Tags on generated statements must never become arguments to rbind().
        statements <- unname(as.list(expr)[-1L])
        parts <- do.call(rbind, lapply(statements, plan_parts, depth = depth))
        if (extra) return(rbind(part("(`if`)("), parts, part(")")))
        return(parts)
    }
    if (!is.symbol(head)) return(part(plan_code(expr)))
    op <- as.character(head)
    if (op == "if" && length(expr) %in% 3:4) {
        # Align the complete condition with its header. Only the branches nest.
        test <- plan_parts(expr[[2L]], depth)
        header <- if (nrow(test) == 1L && test$plan == "R") {
            test$code <- paste0("if (", test$code, ")")
            test
        } else {
            rbind(part("if"), test)
        }
        yes <- plan_parts(expr[[3L]], depth + 1L)
        if (length(expr) == 3L) return(rbind(header, yes))
        return(rbind(header, yes, part("else"), plan_parts(expr[[4L]], depth + 1L)))
    }
    body_pos <- switch(op, "for" = 4L, "while" = 3L, "repeat" = 2L)
    if (!is.null(body_pos) && length(expr) == body_pos) {
        header <- switch(op,
            "for" = paste0("for (", plan_code(expr[[2L]]), " in ", plan_code(expr[[3L]]), ")"),
            "while" = paste0("while (", plan_code(expr[[2L]]), ")"),
            "repeat" = "repeat"
        )
        return(rbind(part(header), plan_parts(expr[[body_pos]], depth + 1L)))
    }
    if ((op %in% c("<-", "=") && length(expr) == 3L && is.symbol(expr[[2L]])) ||
        (op == "return" && length(expr) == 2L)) {
        label <- if (op == "return") "return" else paste(plan_code(expr[[2L]]), op)
        value_pos <- length(expr)
        # Keep the end of a block value distinct from the following statement.
        # A closing delimiter carries no evaluation plan.
        if (is_block(expr[[value_pos]], nonempty = TRUE)) {
            opening <- if (op == "return") "return({" else paste(label, "{")
            closing <- if (op == "return") "})" else "}"
            value <- plan_parts(expr[[value_pos]], depth + 1L)
            return(rbind(part(opening), value, part(closing, "")))
        }
        value <- plan_parts(expr[[value_pos]], depth)
        if (nrow(value) == 1L && value$plan == "R") {
            value$code <- if (op == "return") paste0("return(", value$code, ")") else
                paste(label, value$code)
            return(value)
        }
        return(rbind(part(label), value))
    }
    part(plan_code(expr))
}

dispatch_parts <- function(expr, head, depth) {
    ptr <- expr[[2L]]
    original <- expr[[3L]]
    # Fused passes retain each original loop with its own dispatcher.
    if (identical(head, dispatch_fused)) return(plan_parts(original, depth))
    # Test mapped defaults with the loop parser, leaving the live cache alone.
    if (is.environment(ptr)) {
        if (!is.null(ptr$defaults) && plan_kind(plan(ptr$expr, ptr$defaults)) == "native") {
            note <- "The loop uses the registered function argument by default."
            return(data.frame(plan = "Native", code = plan_code(ptr$expr), note, depth))
        }
        parts <- plan_parts(original, depth)
        parts$note[1L] <- "Function arguments are checked against registrations at call time."
        return(parts)
    }
    kind <- plan_kind(ptr)
    if (identical(head, dispatch_loop) && length(expr) == 4L) original <- expr[[4L]]
    if (kind == "missing_constant" && length(expr) == 4L && identical(head, dispatch_scalar))
        return(plan_parts(expr[[4L]], depth))
    if (kind == "missing_constant" && identical(head, dispatch_loop) && length(expr) == 4L)
        return(plan_parts(expr[[3L]], depth))

    note <- switch(kind,
        unavailable = "The native plan is unavailable in this R session.",
        missing_constant = "R preserves the original NA or NaN constant.",
        helper = "The loop requires a compatible accelerated function.",
        ""
    )
    native <- kind %in% c("native", "helper")
    plan <- if (native) "Native" else "R"
    code <- plan_code(original)
    if (kind != "unavailable" && identical(head, dispatch_result)) {
        # Earlier arithmetic can run natively even if the final operation uses R.
        inputs <- Filter(is.call, as.list(expr)[-(1:3)])
        source <- lapply(inputs, plan_parts, depth = depth)
        if (native) note <- "Only the arithmetic is native. Its inputs are shown below."
        return(rbind(data.frame(plan, code, note, depth), do.call(rbind, source)))
    }
    data.frame(plan, code, note, depth)
}
