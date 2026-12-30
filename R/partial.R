# Keep statements, assignments and control flow in the original function.
# Each numerical expression gets its own plan with only the inputs it reads.
partial_body <- function(expr, registry) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    if (!is.symbol(head)) return(partial_expression(expr, registry))
    name <- as.character(head)
    if (name == "{") {
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], registry)
        }
    } else if (name == "if") {
        if (length(expr) >= 3L) {
            test <- expr[[2L]]
            if (is.call(test) && !simple_test(test))
                expr[[2L]] <- partial_expression(test, registry)
            for (i in 3L:length(expr)) {
                if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], registry)
            }
        }
    } else if (name %in% c("<-", "=")) {
        if (length(expr) == 3L && is.symbol(expr[[2L]]) && is.call(expr[[3L]]))
            expr[[3L]] <- partial_body(expr[[3L]], registry)
    } else if (name == "return") {
        if (length(expr) == 2L && is.call(expr[[2L]]))
            expr[[2L]] <- partial_body(expr[[2L]], registry)
    } else if (!name %in% c("for", "while", "repeat", "<<-")) {
        return(partial_expression(expr, registry))
    }
    expr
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

# A primitive on single cells and constants has no array traversal to
# amortise dispatch. Leave vector indices and slices eligible.
single_cell <- function(expr) {
    number <- function(x)
        typeof(x) %in% c("integer", "double") && !is.object(x) && length(x) == 1L
    if (number(expr)) return(TRUE)
    if (!is.call(expr) || !identical(expr[[1L]], quote(`[`)) ||
        length(expr) < 3L || !is.symbol(expr[[2L]]) || !is.null(names(expr))) return(FALSE)
    all(vapply(as.list(expr)[-c(1L, 2L)], function(i)
        number(i) && is.finite(i) && i >= 1, logical(1)))
}

partial_expression <- function(expr, registry) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    # Existing compiled loops and embedded dispatchers own their fallbacks.
    if (!is.symbol(head) && !is.call(head)) return(expr)
    name <- if (is.symbol(head)) as.character(head) else ""
    if (name %in% c("length", "nrow", "ncol") && length(expr) == 2L &&
        is.symbol(expr[[2L]])) return(expr)
    if (name %in% c("+", "-", "*", "/") &&
        all(vapply(as.list(expr)[-1L], single_cell, logical(1)))) return(expr)
    # A nested block or non-local exit must keep the caller's assignments
    # and return target. The statement visitor handles these at top level.
    symbols <- all.names(expr)
    if (any(symbols %in% c("{", "return", "break", "next", "...", "on.exit")))
        return(expr)
    # A compiled expression in a continuing R frame commits its input
    # reads. Leave branch selection to R and compile the surrounding math.
    variables <- all.vars(expr)
    if (length(variables) && !any(symbols %in% c("if", "&&", "||"))) {
        ptr <- scalar_plan(expr, lapply(variables, as.name), registry, NULL)
        if (!is.null(ptr)) return(as.call(list(dispatch_scalar, ptr, expr)))
    }
    expr
}
