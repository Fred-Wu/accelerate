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
                expr[[2L]] <- partial_expression(test, expression_registry(registry))
            for (i in 3L:length(expr)) {
                if (is.call(expr[[i]])) expr[[i]] <- partial_body(expr[[i]], registry)
            }
        }
    } else if (name %in% c("<-", "=")) {
        if (length(expr) == 3L && is.symbol(expr[[2L]]) && is.call(expr[[3L]])) {
            registry <- expression_registry(registry, as.character(expr[[2L]]))
            expr[[3L]] <- partial_body(expr[[3L]], registry)
        }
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
# Keep looking for useful work inside reductions and arithmetic chains.
simple_test <- function(expr) {
    if (!is.call(expr)) return(TRUE)
    head <- expr[[1L]]
    is.symbol(head) &&
        as.character(head) %in% c("(", "!", "&&", "||", "==", "!=", "<", "<=", ">", ">=",
                                   "length", "nrow", "ncol", "abs", "[", "[[") &&
        all(vapply(as.list(expr)[-1L], simple_test, logical(1)))
}

# A primitive on single cells and constants has no array traversal to
# amortise operand capture. Leave vector indices and slices eligible.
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
        fallback <- list(expr = region$retry, original = expr)
        inner <- as.call(c(list(dispatch_operands, region$ptr, fallback), inputs))
    } else {
        inner <- expr
        for (i in seq_along(expr)[-1L]) {
            if (is.call(expr[[i]])) inner[[i]] <- partial_expression(expr[[i]], registry)
        }
        if (identical(inner, expr)) return(expr)
        operators <- op
    }
    checks <- operand_checks(expr, operators)
    check <- as.call(list(visible_primitives, checks, leading))
    as.call(list(base::`if`, check, inner, expr))
}

# Calls can create objects even when all inputs are unclassed. Record
# the call sites before rewriting so each invocation checks its bindings.
operand_checks <- function(expr, operators) {
    inputs <- list()
    methods <- list()
    late_read <- FALSE
    numeric_ops <- c("(", "[", ":", "+", "-", "*", "/", "^", "%*%", "crossprod",
                     "tcrossprod", "==", "!=", "<", "<=", ">", ">=", "!", "&", "|",
                     "sum", "prod", "min", "max", "mean", "rev", "solve", "t",
                     "length", "nrow", "ncol")
    visit <- function(x) {
        if (!is.call(x)) {
            if (!identical(x, quote(expr = )) && (is.object(x) || isS4(x) ||
                !typeof(x) %in% c("integer", "double", "logical", "character")))
                inputs[length(inputs) + 1L] <<- list(x)
            return()
        }
        head <- x[[1L]]
        # A warning from an earlier argument can run a handler before
        # R reads the next binding, even for otherwise pure arithmetic.
        if (length(x) > 3L || (length(x) == 3L &&
            (is.symbol(x[[2L]]) || is.call(x[[2L]])) &&
            (is.symbol(x[[3L]]) || is.call(x[[3L]]))))
            late_read <<- TRUE
        qualified <- is.call(head) && length(head) == 3L &&
            identical(head[[1L]], quote(`::`)) && identical(head[[2L]], quote(base))
        op <- if (qualified) head[[3L]] else head
        name <- if (is.symbol(op)) as.character(op) else ""
        # UseMethod can find a user method even for an implicit class.
        generic <- name
        if (is.call(head) && identical(head[[1L]], quote(`::`)) &&
            length(head) == 3L && is.symbol(head[[3L]])) {
            operators <<- c(operators, "::")
            generic <- as.character(head[[3L]])
        }
        # Default methods can invoke another generic. A trimmed mean
        # can call median(), which in turn uses sort() and mean().
        generics <- switch(generic,
            mean = if (length(x) > 2L) c("mean", "median", "sort") else "mean",
            median = c("median", "sort", "mean"),
            solve = c("solve", "as.matrix"),
            rev = "rev", t = "t")
        for (method in generics) {
            classes <- c("matrix", "array", "integer", "double", "numeric", "logical", "character", "NULL")
            methods[[method]] <<- paste(method, classes, sep = ".")
            operators <<- c(operators, methods[[method]])
            if (method != "median") operators <<- c(operators, paste0(method, ".default"))
        }
        if (name %in% numeric_ops || !is.null(.registry[[paste0("base::", name)]])) {
            operators <<- c(operators, if (qualified) "::" else name)
        } else {
            inputs[[length(inputs) + 1L]] <<- x
        }
        # The selection check inspects both the list and its selected value.
        if (name %in% c("$", "[[")) return()
        for (i in seq_along(x)[-1L]) visit(x[[i]])
    }
    visit(expr)
    list(operators = unique(operators), inputs = inputs, methods = methods, late_read = late_read)
}

# Return the binding that controls lookup. An explicit base:: call
# depends only on the namespace operator, even if the function is masked.
eager_operator <- function(expr) {
    if (length(expr) < 2L) return(NULL)
    head <- expr[[1L]]
    if (is.symbol(head)) {
        binding <- name <- as.character(head)
    } else if (is.call(head) && length(head) == 3L &&
               identical(head[[1L]], quote(`::`)) && identical(head[[2L]], quote(base)) &&
               is.symbol(head[[3L]])) {
        binding <- "::"
        name <- as.character(head[[3L]])
    } else {
        return(NULL)
    }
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
    pos <- calls[[1L]]
    plain_right <- length(calls) == 2L && plain_operand(args[[2L]])
    child <- NULL
    if (length(calls) == 1L || plain_right) {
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
        positions <- if (plain_right) 1L else which(!literal)
        inputs <- args[positions]
        keys <- operand_names(used, length(inputs))
        names(inputs) <- keys
        template[positions + 1L] <- retry[positions + 1L] <- lapply(keys, as.name)
    }
    params <- union(names(inputs), all.vars(template))
    ptr <- scalar_plan(template, lapply(params, as.name), registry, NULL)
    if (is.null(ptr)) return(NULL)
    list(ptr = ptr, template = template, inputs = inputs,
         retry = retry, operators = operators, leading = leading)
}

visible_primitives <- function(checks, leading) {
    if (!base_visible(checks$operators, parent.frame(), leading, checks$inputs))
        return(FALSE)
    if (checks$late_read) {
        if (length(globalCallingHandlers()) || !is.null(getOption("warning.expression")))
            return(FALSE)
        for (i in seq_len(sys.nframe() - 1L))
            if (identical(sys.function(i), withCallingHandlers)) return(FALSE)
    }
    # Registered methods need not be visible on the lexical search path.
    # Registration can change after accelerate() prepared the expression.
    for (generic in names(checks$methods)) {
        ns <- if (generic == "median") asNamespace("stats") else .BaseNamespaceEnv
        table <- get(".__S3MethodsTable__.", ns, inherits = FALSE)
        default <- paste0(generic, ".default")
        # S3 can also see methods on the search path when the caller's
        # lexical lookup reached the base namespace first.
        if (!base_visible(checks$methods[[generic]], globalenv()) ||
            any(vapply(checks$methods[[generic]], exists, logical(1),
                       envir = table, inherits = FALSE)) ||
            !identical(table[[default]], ns[[default]])) return(FALSE)
    }
    TRUE
}

# Each saved operand runs in the caller, once, in argument order. The
# original frame supplies any remaining inputs after these reads.
dispatch_operands <- function(ptr, fallback, ...) {
    values <- list(...)
    frame <- parent.frame()
    result <- scalar_result(ptr, frame, values)
    if (is.null(result)) {
        # R's method dispatcher needs the original expression as well as
        # its value. Reuse the forced arguments in the caller's frame.
        retry <- retry_operands(fallback$expr, get("...", inherits = FALSE))
        # A primitive reports its evaluated call on failure. Replace
        # that call before R prints the contents of a forced argument.
        report <- function(condition) {
            original <- retry_source(conditionCall(condition), retry, fallback$original)
            if (is.null(original)) return()
            condition$call <- original
            if (inherits(condition, "error")) stop(condition)
            warning(condition)
            invokeRestart("muffleWarning")
        }
        return(withCallingHandlers(do.call(base::`{`, list(retry), envir = frame),
                                   simpleWarning = report, simpleError = report))
    }
    if (inherits(result, "condition")) signal_failure(result)
    result
}

retry_source <- function(call, retry, original) {
    if (!is.call(retry) || !is.primitive(retry[[1L]])) return(NULL)
    if (identical(call, retry)) return(original)
    for (i in seq_along(retry)[-1L]) {
        source <- retry_source(call, retry[[i]], original[[i]])
        if (!is.null(source)) return(source)
    }
    NULL
}
