# Keep statements, assignments and control flow in the original function.
# Each numerical expression gets its own plan with only the inputs it reads.
partial_body <- function(expr, bindings) {
    if (!is.call(expr)) return(expr)
    head <- expr[[1L]]
    if (!is.symbol(head)) return(partial_expression(expr, bindings))
    name <- as.character(head)
    if (name == "{") {
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], bindings)
        }
    } else if (name == "if") {
        if (length(expr) >= 3L) {
            test <- expr[[2L]]
            if (is.call(test) && !simple_test(test))
                expr[[2L]] <- partial_expression(test, bindings)
            for (i in 3L:length(expr)) {
                if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], bindings)
            }
        }
    } else if (name %in% c("<-", "=")) {
        if (length(expr) == 3L && is.symbol(expr[[2L]]) && is.call(expr[[3L]]))
            expr[[3L]] <- partial_body(expr[[3L]], bindings)
    } else if (name == "return") {
        if (length(expr) == 2L && is.call(expr[[2L]]))
            expr[[2L]] <- partial_body(expr[[2L]], bindings)
    } else if (!name %in% c("for", "while", "repeat", "<<-")) {
        return(partial_expression(expr, bindings))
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

# In f(x) + 1, let R call the native export f once. Its return value
# becomes an input to the same arithmetic compiler used for y + 1.
result_expression <- function(expr, bindings) {
    build <- function(x, depth = 0L) {
        if (!is.call(x) || depth >= 64L) return(NULL)
        head <- x[[1L]]
        if (is.symbol(head)) {
            name <- as.character(head)
        } else if (is.call(head) && identical(head[[1L]], quote(`::`)) && length(head) == 3L &&
                   is.symbol(head[[2L]]) && is.symbol(head[[3L]])) {
            name <- paste0(as.character(head[[2L]]), "::", as.character(head[[3L]]))
        } else {
            return(NULL)
        }
        entry <- bindings$registry[[name]]
        if (name %in% c(".Call", "base::.Call") || !is.null(entry$fun))
            return(list(native = TRUE))
        args <- as.list(x)[-1L]
        # Only eager numerical primitives may force several operands. A
        # registered math wrapper with one argument has no ordering choice.
        if (is.null(entry)) {
            if (!is.symbol(head)) return(NULL)
            operator <- get0(name, baseenv(), inherits = FALSE)
            if (typeof(operator) != "builtin") return(NULL)
        } else {
            if (!entry$primitive && length(args) != 1L) return(NULL)
            operator <- getExportedValue(entry$package, sub("^.*::", "", name))
        }
        if (any(names(args) %in% c(".plan", ".original")) ||
            any(vapply(args, identical, logical(1), quote(expr = )))) return(NULL)
        take <- which(vapply(args, function(a) is.call(a) || is.symbol(a), logical(1)))
        children <- lapply(args[take], build, depth = depth + 1L)
        if (all(vapply(children, is.null, logical(1)))) return(NULL)
        code <- x
        if (length(take) == 1L && !is.null(children[[1L]]$code)) {
            # Fuse unary operations and arithmetic with constants. The
            # operators on this path are resolved before the first input.
            child <- children[[1L]]
            code[[take + 1L]] <- child$code
            inner <- args[[take]][[1L]]
            key <- if (is.symbol(inner)) as.character(inner) else "::"
            x[[1L]] <- operator
            fallback <- c(child$fallback, list(list(call = x, key = key)))
            inputs <- child$inputs
            slots <- child$slots
        } else {
            # Let R evaluate separate operands in source order. Keep their
            # original syntax for methods that inspect their arguments.
            inputs <- args
            slots <- take
            names(slots) <- paste0(".input", seq_along(take))
            for (i in seq_along(take)) {
                code[[take[i] + 1L]] <- as.name(names(slots)[i])
            }
            fallback <- list(as.call(list(operator, quote(...))))
        }
        list(code = code, inputs = inputs, slots = slots, fallback = fallback)
    }
    result <- build(expr)
    if (is.null(result$code)) return(expr)
    params <- lapply(names(result$slots), as.name)
    ptr <- scalar_plan(result$code, params, .registry, NULL, baseenv())
    if (is.null(ptr)) return(expr)
    attr(ptr, "slots") <- result$slots
    attr(ptr, "fallback") <- result$fallback
    as.call(c(list(dispatch_result, .plan = ptr, .original = expr), result$inputs))
}

dispatch_result <- function(..., .plan, .original) {
    caller <- parent.frame()
    if (!plan_visible(.plan, caller)) return(.original)
    slots <- attr(.plan, "slots")
    inputs <- list(...)[slots]
    names(inputs) <- names(slots)
    value <- scalar_result(.plan, list2env(inputs, parent = caller))
    if (is.null(value)) {
        # Forward the forced promises and retain the caller's method lookup.
        fallback <- attr(.plan, "fallback")
        retry <- as.function(c(alist(... = ), fallback[1L]), envir = caller)
        value <- retry(...)
        # Each outer operation has one computed operand. Keep its syntax
        # intact for R methods and supply its value in a private frame.
        for (step in fallback[-1L]) {
            frame <- new.env(parent = caller)
            cached <- function(...) value
            frame[[step$key]] <- if (step$key == "::") function(...) cached else cached
            value <- eval(step$call, frame)
        }
        return(value)
    }
    if (inherits(value, "condition")) signal_failure(value)
    value
}
