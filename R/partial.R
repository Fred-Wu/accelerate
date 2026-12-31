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
        if (!is.null(ptr)) {
            nullable <- intersect(variables, bindings$nullable)
            if (length(nullable)) attr(ptr, "nullable") <- nullable
            return(as.call(list(dispatch_scalar, ptr, expr)))
        }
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

native_call <- function(expr, registry) {
    name <- call_name(expr)
    if (is.null(name)) return(FALSE)
    name %in% c(".Call", "base::.Call") || !is.null(registry[[name]]$fun)
}

# In f(x) + 1, let R call the native export f once. Its return value
# becomes an input to the same arithmetic compiler used for y + 1.
result_expression <- function(expr, bindings) {
    compile <- function(result, original, separate = FALSE) {
        if (!is.null(result$native)) {
            if (identical(result$native, original)) return(original)
            return(as.call(list(dispatch_call, result$expected, original, result$native)))
        }
        if (is.null(result$code)) return(original)
        params <- lapply(names(result$slots), as.name)
        ptr <- scalar_plan(result$code, params, .registry, NULL, baseenv())
        # A constant or a fused subexpression can prevent lowering even
        # when the operation itself is supported. In that case give each
        # operation its own plan and validate every operand as a value.
        if (is.null(ptr) && !separate)
            return(compile(build(original, separate = TRUE), original, separate = TRUE))
        if (is.null(ptr)) return(original)
        attr(ptr, "slots") <- result$slots
        attr(ptr, "code") <- result$code
        if (!is.null(result$invocation)) attr(ptr, "invocation") <- result$invocation
        attr(ptr, "operands") <- result$operands
        if (length(result$nullable)) attr(ptr, "nullable") <- result$nullable
        as.call(c(list(dispatch_result, .plan = ptr, .original = original), result$inputs))
    }
    build <- function(x, depth = 0L, separate = FALSE) {
        if (!is.call(x) || depth >= 64L) return(NULL)
        name <- call_name(x)
        if (is.null(name)) return(NULL)
        entry <- bindings$registry[[name]]
        direct <- name %in% c(".Call", "base::.Call")
        if (direct || !is.null(entry$fun)) {
            # Arithmetic in an export's arguments has its own input checks.
            # Keep .Call's routine selector and PACKAGE in their R context.
            positions <- seq_along(x)[-1L]
            if (direct) positions <- setdiff(positions, c(2L, which(names(x) == "PACKAGE")))
            for (i in positions) {
                if (is.call(x[[i]])) x[[i]] <- partial_expression(x[[i]], bindings)
            }
            return(list(native = x, expected = if (direct) base::.Call else entry$fun))
        }
        args <- as.list(x)[-1L]
        # A registered math wrapper may have literal options alongside
        # its numerical input. Only primitives can force several expressions.
        if (is.null(entry)) {
            if (!is.symbol(x[[1L]])) return(NULL)
            operator <- get0(name, baseenv(), inherits = FALSE)
            if (typeof(operator) != "builtin") return(NULL)
        }
        if (any(names(args) %in% c(".plan", ".original")) ||
            any(vapply(args, identical, logical(1), quote(expr = )))) return(NULL)
        expressions <- which(vapply(args, function(a) is.call(a) || is.symbol(a), logical(1)))
        if (isFALSE(entry$primitive) && length(expressions) != 1L) return(NULL)
        take <- if (separate) seq_along(args) else expressions
        children <- lapply(args[take], build, depth = depth + 1L, separate = separate)
        if (all(vapply(children, is.null, logical(1)))) return(NULL)
        # A condition raised while forcing the export can refer to the
        # innermost R closure whose argument is being evaluated.
        invocation <- if (isFALSE(entry$primitive)) x
        code <- x
        if (!separate && length(take) == 1L && !is.null(children[[1L]]$code)) {
            # Fuse unary operations and arithmetic with constants. The
            # operators on this path are resolved before the first input.
            child <- children[[1L]]
            code[[take + 1L]] <- child$code
            child$code <- code
            if (is.null(child$invocation)) child$invocation <- invocation
            return(child)
        }
        # Separate operands resolve their own operators in source order.
        # Check each native result before any surrounding arithmetic.
        inputs <- args
        slots <- take
        names(slots) <- paste0(".input", seq_along(take))
        operands <- args[take]
        names(operands) <- names(slots)
        nullable <- integer()
        for (i in seq_along(take)) {
            code[[take[i] + 1L]] <- as.name(names(slots)[i])
            arg <- args[[take[i]]]
            if (is.null(children[[i]]) && is.call(arg)) {
                # An R calculation such as nrow(vector) can yield NULL.
                nullable <- c(nullable, i)
                inputs[[take[i]]] <- partial_expression(arg, bindings)
            } else {
                if (is.symbol(arg) && as.character(arg) %in% bindings$nullable)
                    nullable <- c(nullable, i)
                inputs[take[i]] <- list(compile(children[[i]], arg, separate))
            }
        }
        list(code = code, inputs = inputs, slots = slots, operands = operands, nullable = nullable,
             invocation = invocation)
    }
    compile(build(expr), expr)
}

binding_scope <- function(name, scope) {
    while (!identical(scope, emptyenv()) && !exists(name, scope, inherits = FALSE))
        scope <- parent.env(scope)
    scope
}

# The original call retains its symbolic head and argument promises for
# match.call() and substitute(). Leave active lookups entirely to R.
dispatch_call <- function(expected, original, checked) {
    caller <- parent.frame()
    head <- substitute(original)[[1L]]
    if (is.symbol(head)) {
        name <- as.character(head)
        # Check base primitives without forcing a new binding. A masked
        # operator must receive the original call in the caller's frame.
        if (is.primitive(expected) && !identical(expected, base::.Call) &&
            base_visible(name, caller)) return(checked)
        scope <- binding_scope(name, caller)
        if (identical(scope, emptyenv()) || bindingIsActive(name, scope)) return(original)
        fun <- get(name, scope, inherits = FALSE)
    } else {
        if (!base_visible("::", caller)) return(original)
        fun <- eval(head, caller)
    }
    # A numerical helper can share a name with a base function. Resolve
    # its actual dispatcher before evaluating any of its arguments.
    if (!identical(fun, expected)) {
        definition <- if (is.function(fun)) body(fun)
        if (!is.call(definition) || !identical(definition[[1L]], dispatch_scalar)) return(original)
    }
    retry_numerical(checked, invocation = sys.call(sys.parent()))
}

dispatch_result <- function(..., .plan, .original) {
    caller <- parent.frame()
    if (!plan_visible(.plan, caller)) return(.original)
    slots <- attr(.plan, "slots")
    invocation <- attr(.plan, "invocation")
    if (is.null(invocation)) invocation <- sys.call(sys.parent())
    inputs <- retry_numerical(list(...), invocation = invocation)[slots]
    names(inputs) <- names(slots)
    value <- scalar_result(.plan, list2env(inputs, parent = caller))
    if (is.null(value) || is.character(value)) {
        nullable <- attr(.plan, "nullable")
        for (i in seq_along(inputs)) {
            if (is.null(inputs[[i]]) && i %in% nullable) {
                operand <- attr(.plan, "operands")[[i]]
                if (is.call(operand) || local_null(operand, caller)) next
            }
            numerical_input(inputs[[i]])
        }
        # These base and stats operators were resolved before forcing the
        # operands. Retry only their arithmetic, with each result held once.
        return(retry_numerical(eval(attr(.plan, "code"), inputs, asNamespace("stats")),
                               attr(.plan, "operands"), invocation = sys.call(sys.parent())))
    }
    if (inherits(value, "condition")) signal_failure(value)
    value
}
