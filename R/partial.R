# Keep statements, assignments and control flow in the original function.
# Each numerical expression gets its own plan with only the inputs it reads.
partial_body <- function(expr, bindings) {
    if (is.symbol(expr) && isTRUE(bindings$numerical))
        return(as.call(list(numerical_input, expr)))
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    if (!is.symbol(head)) return(statement_expression(expr, bindings))
    name <- as.character(head)
    if (name == "{") {
        for (i in seq_along(expr)[-1L]) {
            if (!is.null(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], bindings)
        }
    } else if (name == "if") {
        if (length(expr) >= 3L) {
            test <- expr[[2L]]
            if (isTRUE(bindings$numerical))
                expr[[2L]] <- partial_body(test, bindings)
            else if (is.call(test) && !simple_test(test))
                expr[[2L]] <- partial_expression(test, bindings)
            for (i in 3L:length(expr)) {
                if (!is.null(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], bindings)
            }
        }
    } else if (name %in% c("<-", "=")) {
        if (length(expr) == 3L && is.symbol(expr[[2L]]) && !is.null(expr[[3L]]))
            expr[[3L]] <- partial_body(expr[[3L]], bindings)
    } else if (name == "return") {
        if (length(expr) == 2L && !is.null(expr[[2L]]))
            expr[[2L]] <- partial_body(expr[[2L]], bindings)
    } else if (!name %in% c("for", "while", "repeat", "<<-")) {
        return(statement_expression(expr, bindings))
    }
    expr
}

# A complete numerical plan can fall back to individual statements.
# Keep the same type checks on expressions that R evaluates directly.
statement_expression <- function(expr, bindings) {
    code <- partial_expression(expr, bindings)
    if (!isTRUE(bindings$numerical) || !identical(code, expr)) return(code)
    inputs <- all.vars(expr)
    if (!length(inputs)) return(expr)
    as.call(list(checked_expression, inputs, expr))
}

checked_expression <- function(inputs, expr) {
    checked_fallback(inputs, parent.frame(), substitute(expr))
}

# R consumes one value at a branch. Dispatching a separate native plan
# for a flag, extent or comparison costs more than the test itself.
simple_test <- function(expr) {
    if (!is.call(expr)) return(TRUE)
    head <- expr[[1L]]
    is.symbol(head) &&
        as.character(head) %in% c("(", "!", "&&", "||", "==", "!=", "<", "<=", ">", ">=",
                                   "length", "nrow", "ncol", "abs", "[", "[[") &&
        all(vapply(as.list(expr)[-1L], simple_test, logical(1)))
}

partial_expression <- function(expr, bindings) {
    head <- expr[[1L]]
    # Existing compiled loops and embedded dispatchers own their fallbacks.
    if (!is.symbol(head) && !is.call(head)) return(expr)
    name <- if (is.symbol(head)) as.character(head) else ""
    if (name %in% c("length", "nrow", "ncol") && length(expr) == 2L &&
        is.symbol(expr[[2L]])) return(expr)
    # A nested block or non-local exit must keep the caller's assignments
    # and return target. The statement visitor handles these at top level.
    symbols <- all.names(expr)
    if (any(symbols %in% c("{", "return", "break", "next", "...", "on.exit")))
        return(expr)
    # A compiled expression in a continuing R frame commits its input
    # reads. Leave branch selection to R and compile the surrounding math.
    variables <- all.vars(expr)
    if (any(symbols %in% c("if", "&&", "||"))) return(expr)
    if (length(variables) && !any(symbols %in% bindings$arguments)) {
        ptr <- scalar_plan(expr, lapply(variables, as.name),
                           bindings$registry, NULL, bindings$scope)
        if (!is.null(ptr)) return(as.call(list(dispatch_scalar, ptr, expr)))
    }
    if (!any(symbols %in% c(".Call", names(bindings$functions), names(.session$entries))))
        return(expr)
    result_expression(expr, bindings)
}

call_name <- function(expr) {
    head <- expr[[1L]]
    if (is.symbol(head)) {
        as.character(head)
    } else if (is.call(head) && identical(head[[1L]], quote(`::`)) && length(head) == 3L &&
               is.symbol(head[[2L]]) && is.symbol(head[[3L]])) {
        paste0(as.character(head[[2L]]), "::", as.character(head[[3L]]))
    }
}

# Evaluate each export once and pass the result to the arithmetic plan
# as an ordinary input. A retry can reuse the value without calling Rcpp
# or extendr a second time.
result_expression <- function(expr, bindings) {
    state <- environment()
    inputs <- list()
    stages <- integer()
    input <- function(x) {
        key <- paste0(".input", length(inputs) + 1L)
        state$inputs[key] <- list(x)
        as.name(key)
    }
    build <- function(x, depth = 0L) {
        if (!is.call(x)) return(input(x))
        if (depth >= 64L) return(NULL)
        name <- call_name(x)
        if (is.null(name)) return(NULL)
        entry <- bindings$registry[[name]]
        if (name %in% c(".Call", "base::.Call") || !is.null(entry$fun)) return(input(x))
        # Keep ordinary R calls and their arguments intact.
        if (is.null(entry) && typeof(get0(name, baseenv(), inherits = FALSE)) != "builtin")
            return(NULL)
        args <- as.list(x)[-1L]
        if (any(vapply(args, identical, logical(1), quote(expr = )))) return(NULL)
        dynamic <- which(vapply(args, function(a) is.symbol(a) || is.call(a), logical(1)))
        if (isFALSE(entry$primitive) && length(dynamic) != 1L) return(NULL)
        for (i in seq_along(args)) {
            # Finish an earlier calculation before evaluating a later
            # argument. A shape error can stop evaluation at this point.
            if (is.call(args[[i]]) && any(dynamic > i)) {
                x[[i + 1L]] <- input(args[[i]])
                state$stages <- c(stages, length(inputs))
            } else {
                item <- build(args[[i]], depth + 1L)
                if (is.null(item)) return(NULL)
                x[[i + 1L]] <- item
            }
        }
        x
    }
    code <- build(expr)
    if (!is.call(code) || !length(inputs)) return(expr)
    params <- lapply(names(inputs), as.name)
    ptr <- scalar_plan(code, params, .registry, NULL, baseenv())
    if (is.null(ptr)) return(expr)
    attr(ptr, "code") <- code
    attr(ptr, "inputs") <- inputs
    attr(ptr, "variables") <- which(vapply(inputs, is.symbol, logical(1)))
    for (i in stages) inputs[[i]] <- partial_expression(inputs[[i]], bindings)
    as.call(c(list(dispatch_result, ptr, expr), unname(inputs)))
}

dispatch_result <- function(ptr, original, ...) {
    caller <- parent.frame()
    if (!plan_visible(ptr, caller)) return(original)
    # Reject invalid supplied data without forcing later arguments. Read
    # and check the actual values in the calculation's evaluation order.
    source <- attr(ptr, "inputs")
    inputs <- vector("list", length(source))
    for (i in attr(ptr, "variables")) {
        if (invalid_input(source[[i]], caller)) numerical_input(...elt(i))
    }
    for (i in seq_along(inputs)) {
        inputs[[i]] <- numerical_input(...elt(i))
    }
    names(inputs) <- names(source)
    value <- scalar_result(ptr, list2env(inputs, parent = caller))
    if (is.null(value) || is.character(value)) {
        # Only retry the arithmetic. Preserve the user's call in diagnostics.
        restore <- function(cnd) {
            call <- conditionCall(cnd)
            if (is.null(call)) return()
            cnd$call <- do.call(substitute, list(call, source))
            if (identical(call, cnd$call)) return()
            if (inherits(cnd, "error")) stop(cnd)
            warning(cnd)
            invokeRestart("muffleWarning")
        }
        code <- attr(ptr, "code")
        if (!plan_visible(ptr, caller))
            code <- resolved_prefix(code, as.name(names(source)[1L]))
        return(withCallingHandlers(eval(code, inputs, caller),
                                   warning = restore, error = restore))
    }
    if (inherits(value, "condition")) signal_failure(value)
    value
}
