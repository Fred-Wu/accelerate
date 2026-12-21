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
    leading <- NULL
    if (!is.null(region)) {
        inputs <- lapply(region$inputs, partial_expression, registry = registry)
        operators <- region$operators
        leading <- region$leading
        fallback <- list(expr = region$retry)
        inner <- as.call(c(list(dispatch_operands, region$ptr, fallback), inputs))
    } else {
        inner <- expr
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]])) inner[[i]] <- partial_expression(expr[[i]], registry)
        }
        if (identical(inner, expr)) return(expr)
        operators <- op
    }
    as.call(list(base::`if`, as.call(list(visible_primitives, operators, leading)), inner, expr))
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

# A later arithmetic operand can read the original inputs directly. Calls
# that may have effects must stay in their original evaluation order.
plain_operand <- function(expr) {
    if (!is.call(expr)) return(TRUE)
    is.symbol(expr[[1L]]) && as.character(expr[[1L]]) %in% c("(", "+", "-", "*", "/") &&
        all(vapply(as.list(expr)[-1L], plain_operand, logical(1)))
}

# Keep saved operands distinct from both the original variables and
# operands that a nested expression has already saved.
operand_names <- function(used, n) {
    keys <- make.unique(c(used, rep.int(".operand", n)))
    keys[length(used) + seq_len(n)]
}

# Retain the longest arithmetic expression that can consume the saved
# operands directly. Only primitives on the path to the first computation
# have been resolved when the operands begin evaluating.
operand_plan <- function(expr, operators, registry, used = all.names(expr)) {
    if (length(expr) > 3L || !is.null(names(expr))) return(NULL)
    args <- as.list(expr)[-1L]
    calls <- which(vapply(args, is.call, logical(1)))
    if (!length(calls)) return(NULL)
    literal <- vapply(args, function(x) is.atomic(x) && length(x) == 1L, logical(1))
    positions <- which(!literal)
    pos <- calls[[1L]]
    child <- NULL
    if (length(calls) == 1L || plain_operand(args[[2L]])) {
        op <- eager_operator(args[[pos]])
        if (!is.null(op)) child <- operand_plan(args[[pos]], op, registry, used)
    }

    template <- retry <- expr
    # Evaluate a retry with the original outer primitive and the saved
    # values. Operators in a later operand still resolve in the caller.
    head <- expr[[1L]]
    name <- if (is.symbol(head)) head else head[[3L]]
    retry[[1L]] <- get(as.character(name), baseenv(), inherits = FALSE)
    leading <- NULL
    if (!is.null(child)) {
        inputs <- child$inputs
        template[[pos + 1L]] <- child$template
        retry[[pos + 1L]] <- child$retry
        operators <- unique(c(operators, child$operators))
        leading <- child$leading
        if (pos == 2L && !literal[1L]) {
            # In w * (x - f(y)), R reads w before resolving the inner
            # operation. Save that value only if the read cannot run code.
            leading <- c(args[1L], leading)
            key <- operand_names(c(used, names(inputs)), 1L)
            inputs <- c(args[1L], inputs)
            names(inputs)[1L] <- key
            template[[2L]] <- retry[[2L]] <- as.name(key)
        }
    } else {
        if (operators == "(") return(NULL)
        # A pure right subtree can stay in the kernel after an R call on
        # the left, avoiding a separate vector result for that subtree.
        if (length(calls) == 2L && plain_operand(args[[2L]])) positions <- 1L
        inputs <- args[positions]
        keys <- operand_names(used, length(inputs))
        names(inputs) <- keys
        template[positions + 1L] <- retry[positions + 1L] <- lapply(keys, as.name)
    }
    params <- union(names(inputs), all.vars(template))
    ptr <- scalar_plan(template, lapply(params, as.name), registry, dispatch_scalar)
    if (is.null(ptr)) return(NULL)
    list(ptr = ptr, template = template, inputs = inputs, params = params,
         retry = retry, operators = operators, leading = leading)
}

visible_primitives <- function(operators, leading = NULL) {
    base_visible(operators, parent.frame(), leading)
}

# Each saved operand runs in the caller, once, in argument order. The
# original frame supplies any remaining inputs after these reads.
dispatch_operands <- function(ptr, fallback, ..., rest) {
    values <- list(...)
    frame <- parent.frame()
    result <- scalar_result(ptr, frame, values)
    if (is.null(result)) {
        first <- eval(fallback$expr, envir = values, enclos = frame)
        if (missing(rest)) return(first)
        assign(fallback$target, first, envir = frame)
        if (!is.null(fallback$output)) return(invisible(rest))
        return(rest)
    }
    if (inherits(result, "condition")) stop(result)
    if (!is.null(fallback$output))
        return(invisible(assign(fallback$output, result, envir = frame)))
    result
}
