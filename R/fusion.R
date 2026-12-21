# Preserve the original assignments when a function explicitly inspects or
# captures its own frame. The outer statement visitor controls the scope.
fusion_allowed <- function(expr) {
    !any(all.names(expr) %in% c("on.exit", "environment", "function", "sys.frame",
                               "sys.frames", "parent.frame", "delayedAssign", "substitute"))
}

local_assignment <- function(stmt) {
    is.call(stmt) && length(stmt) == 3L && is.symbol(stmt[[1L]]) &&
        as.character(stmt[[1L]]) %in% c("<-", "=") &&
        is.symbol(stmt[[2L]]) && is.call(stmt[[3L]])
}

# Work backwards so a name used after a region stays materialized. R calls,
# branches and loops separate regions. Only the result of each chain crosses
# that boundary, either as a named assignment or as the function result.
fuse_block <- function(block, registry) {
    end <- length(block)
    later <- character()
    while (end >= 3L) {
        region <- fuse_region(block, end, later, registry)
        start <- if (is.null(region)) end else region$start
        later <- union(later, all.names(block[c(1L, start:end)]))
        if (!is.null(region)) {
            block[[start]] <- region$call
            block <- block[-((start + 1L):end)]
        }
        end <- start - 1L
    }
    block
}

# Grow a connected chain from the result. Keep the longest plan accepted by
# the scalar parser. A local has one definition and cannot be a live input.
fuse_region <- function(block, end, later, registry) {
    last <- block[[end]]
    output <- NULL
    if (local_assignment(last)) {
        output <- as.character(last[[2L]])
        result <- last[[3L]]
    } else if (end == length(block) && (is.call(last) || is.symbol(last))) {
        result <- last
    } else return(NULL)
    live <- all.vars(result)
    locals <- character()
    best <- NULL
    for (i in (end - 1L):2L) {
        stmt <- block[[i]]
        if (!local_assignment(stmt)) break
        target <- as.character(stmt[[2L]])
        if (!target %in% live || target %in% later || identical(target, output)) break
        # The compiler will guard the assignment operator for the entire chain.
        if (!is.null(output) && !identical(stmt[[1L]], last[[1L]])) break
        locals <- c(target, locals)
        remaining <- setdiff(live, target)
        live <- union(all.vars(stmt[[3L]]), remaining)
        if (any(locals %in% live)) break

        original <- block[c(1L, i:end)]
        template <- original
        template[[length(template)]] <- result
        ptr <- scalar_plan(template, lapply(live, as.name), registry, dispatch_scalar, fused = TRUE)
        if (is.null(ptr)) {
            # An eager R operand must run before the first arithmetic operation.
            call <- fuse_operands(original, template, remaining, output, registry)
            if (!is.null(call)) best <- list(start = i, call = call)
            break
        }
        call <- as.call(list(dispatch_scalar, ptr, original, output))
        best <- list(start = i, call = call)
    }
    best
}

# For r <- y - x %*% b followed by r * r, R supplies y and x %*% b.
# Other arguments used later in the block still come from the caller.
fuse_operands <- function(original, template, remaining, output, registry) {
    stmt <- original[[2L]]
    rhs <- stmt[[3L]]
    op <- eager_operator(rhs)
    if (is.null(op) || any(all.names(rhs) %in%
        c("{", "return", "break", "next", "...", "<-", "=", "<<-"))) return(NULL)
    used <- all.names(original)
    private <- make.unique(c(used, "lhs", "rhs"))[length(used) + 1:2]
    region <- operand_plan(rhs, op, registry, lapply(private, as.name))
    if (is.null(region)) return(NULL)
    private <- private[seq_along(region$inputs)]
    params <- lapply(c(private, remaining), as.name)
    template[[2L]][[3L]] <- region$template
    ptr <- scalar_plan(template, params, registry, dispatch_scalar, fused = TRUE)
    if (is.null(ptr)) return(NULL)

    inputs <- lapply(region$inputs, partial_expression, registry = registry)
    fallback <- list(expr = region$template, ops = mget(region$operators, baseenv()),
                     params = private, target = as.character(stmt[[2L]]), output = output)
    rest <- original[-2L]
    inner <- as.call(c(list(dispatch_operands, ptr, fallback), inputs, list(rest = rest)))
    operators <- c(as.character(stmt[[1L]]), region$operators)
    as.call(list(base::`if`, as.call(list(visible_primitives, operators)), inner, original))
}
