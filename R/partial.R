# In a result block we can see all later uses of each local variable.
partial_body <- function(expr, registry, terminal = fusion_allowed(expr)) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    if (!is.symbol(head)) return(partial_expression(expr, registry))
    name <- as.character(head)
    if (name == "{") {
        if (terminal) expr <- fuse_block(expr, registry)
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]]))
                expr[[i]] <- partial_body(expr[[i]], registry, terminal && i == length(expr))
        }
    } else if (name == "if") {
        if (length(expr) >= 3L) {
            if (is.call(expr[[2L]])) expr[[2L]] <- partial_expression(expr[[2L]], registry)
            for (i in 3L:length(expr)) {
                if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], registry, terminal)
            }
        }
    } else if (name %in% c("<-", "=")) {
        if (length(expr) == 3L && is.symbol(expr[[2L]]) && is.call(expr[[3L]]))
            expr[[3L]] <- partial_body(expr[[3L]], registry, FALSE)
    } else if (name == "return") {
        if (length(expr) == 2L && is.call(expr[[2L]]))
            expr[[2L]] <- partial_body(expr[[2L]], registry, terminal)
    } else if (!name %in% c("for", "while", "repeat", "<<-")) {
        return(partial_expression(expr, registry))
    }
    expr
}

partial_expression <- function(expr, registry) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    # Existing compiled loops and embedded dispatchers own their fallbacks.
    if (!is.symbol(head) && !is.call(head)) return(expr)
    name <- if (is.symbol(head)) as.character(head) else ""
    if (name %in% c("length", "nrow", "ncol") && length(expr) == 2L &&
        is.symbol(expr[[2L]])) return(expr)
    # A nested block or non-local exit must keep the caller's assignments
    # and return target. The statement visitor handles these at top level.
    if (any(all.names(expr) %in% c("{", "return", "break", "next", "...", "on.exit")))
        return(expr)
    inputs <- all.vars(expr)
    if (length(inputs)) {
        ptr <- scalar_plan(expr, lapply(inputs, as.name), registry, dispatch_scalar)
        if (!is.null(ptr)) return(as.call(list(dispatch_scalar, ptr, expr)))
    }

    # Closures and special forms may capture their arguments. Only descend
    # through eager base primitives, and check their bindings at runtime.
    op <- eager_operator(expr)
    if (is.null(op)) return(expr)
    region <- operand_plan(expr, op, registry)
    if (!is.null(region)) {
        inputs <- lapply(region$inputs, partial_expression, registry = registry)
        operators <- region$operators
        # R resolves the enclosing primitives before the operands run. An
        # operand can subsequently replace a binding, even during a retry.
        fallback <- list(expr = region$template, ops = mget(operators, baseenv()))
        inner <- as.call(c(list(dispatch_operands, region$ptr, fallback), inputs))
    } else {
        inner <- expr
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]])) inner[[i]] <- partial_expression(expr[[i]], registry)
        }
        if (identical(inner, expr)) return(expr)
        operators <- op
    }
    as.call(list(base::`if`, as.call(list(visible_primitives, operators)), inner, expr))
}

# Return the binding that controls lookup. An explicit base:: call
# depends only on the namespace operator, even if the function is masked.
eager_operator <- function(expr) {
    if (!is.call(expr) || length(expr) < 2L) return(NULL)
    head <- expr[[1L]]
    if (is.symbol(head)) {
        binding <- name <- as.character(head)
    } else if (is.call(head) && length(head) == 3L &&
               identical(head[[1L]], quote(`::`)) && identical(head[[2L]], quote(base)) &&
               is.symbol(head[[3L]])) {
        binding <- "::"
        name <- as.character(head[[3L]])
    } else return(NULL)
    op <- get0(name, envir = baseenv(), inherits = FALSE)
    if (typeof(op) == "builtin") binding else NULL
}

# Replace the operands of one eager operation with private parameters.
# Fuse outer operations with literal arguments into the same traversal.
# For example sqrt((f(x) - y)^2 + 1) uses f(x) and y as the two inputs.
# A second expression with effects stays in its original position.
operand_plan <- function(expr, operators, registry, params = list(quote(lhs), quote(rhs))) {
    if (length(expr) > 3L || !is.null(names(expr))) return(NULL)
    args <- as.list(expr)[-1L]
    if (!any(vapply(args, is.call, logical(1)))) return(NULL)
    literal <- vapply(args, function(x) is.atomic(x) && length(x) == 1L, logical(1))
    positions <- which(!literal)
    child <- NULL
    if (length(positions) == 1L) {
        op <- eager_operator(args[[positions]])
        if (!is.null(op)) child <- operand_plan(args[[positions]], op, registry, params)
    }
    template <- expr
    if (is.null(child)) {
        if (operators == "(") return(NULL)
        inputs <- args[positions]
        template[positions + 1L] <- params[seq_along(inputs)]
    } else {
        inputs <- child$inputs
        template[[positions + 1L]] <- child$template
        operators <- unique(c(operators, child$operators))
    }
    params <- params[seq_along(inputs)]
    ptr <- scalar_plan(template, params, registry, dispatch_scalar)
    if (is.null(ptr)) return(NULL)
    list(ptr = ptr, template = template, inputs = inputs, operators = operators)
}

visible_primitives <- function(operators) base_visible(operators, parent.frame())

# Each promise evaluates in the caller exactly once, in the primitive's
# argument order. A failed numerical guard retries only the calculation
# on these saved values, even if an input came from a call with effects.
dispatch_operands <- function(ptr, fallback, lhs, rhs, rest) {
    force(lhs)
    if (!missing(rhs)) force(rhs)
    if (missing(rest)) {
        result <- scalar_result(ptr, environment())
    } else {
        values <- if (missing(rhs)) list(lhs) else list(lhs, rhs)
        names(values) <- fallback$params
        result <- scalar_result(ptr, parent.frame(), values)
    }
    if (is.null(result)) {
        if (missing(rest))
            values <- if (missing(rhs)) list(lhs = lhs) else list(lhs = lhs, rhs = rhs)
        first <- eval(fallback$expr, envir = c(values, fallback$ops), enclos = parent.frame())
        if (missing(rest)) return(first)
        # Recreate the first binding before resuming the original statements
        # in their own frame. Never evaluate the saved operands again.
        assign(fallback$target, first, envir = parent.frame())
        if (!is.null(fallback$output)) return(invisible(rest))
        return(rest)
    }
    if (inherits(result, "condition")) stop(result)
    if (!is.null(fallback$output))
        return(invisible(assign(fallback$output, result, envir = parent.frame())))
    result
}
