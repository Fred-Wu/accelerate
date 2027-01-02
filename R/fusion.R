# Adjacent passes can share a traversal when all reads and writes refer
# to the current cell. Keep the original passes for R recovery.
fused_passes <- function(block, state, once) {
    parts <- as.list(block)[-1L]
    if (length(parts) < 2L) return(block)
    pass <- function(loop) {
        if (!is.call(loop) || !identical(loop[[1L]], quote(`for`)) ||
            length(loop) != 4L || !is.symbol(loop[[2L]])) return(NULL)
        index <- loop[[2L]]
        seq <- loop[[3L]]
        if (!is.call(seq) || length(seq) != 2L || !is.symbol(seq[[1L]]) ||
            !as.character(seq[[1L]]) %in% c("seq_along", "seq_len") ||
            !is.symbol(seq[[2L]]) || identical(index, seq[[2L]])) return(NULL)
        cell <- function(x) {
            is.call(x) && length(x) == 3L && identical(x[[1L]], quote(`[`)) &&
                is.symbol(x[[2L]]) && !identical(x[[2L]], index) && identical(x[[3L]], index)
        }
        pure <- function(x) {
            if (is.object(x)) return(FALSE)
            if (typeof(x) %in% c("integer", "double")) return(length(x) == 1L)
            if (cell(x)) return(TRUE)
            is.call(x) && is.symbol(x[[1L]]) && length(x) %in% 2:3 &&
                as.character(x[[1L]]) %in% c("+", "-", "*", "/") &&
                all(vapply(as.list(x)[-1L], pure, logical(1L)))
        }
        store <- loop[[4L]]
        if (is.call(store) && length(store) == 2L && identical(store[[1L]], quote(`{`)))
            store <- store[[2L]]
        if (!is.call(store) || length(store) != 3L || !identical(store[[1L]], quote(`<-`)) ||
            !cell(store[[2L]]) || !pure(store[[3L]])) return(NULL)
        # In-bounds cell writes preserve the length used by seq_along.
        # They can change the value used by the next seq_len.
        if (identical(seq[[1L]], quote(seq_len)) &&
            identical(store[[2L]][[2L]], seq[[2L]])) return(NULL)
        store
    }
    original_length <- length(parts)
    i <- 1L
    while (i < length(parts)) {
        loop <- parts[[i]]
        first <- pass(loop)
        if (!is.null(first)) {
            end <- i
            stores <- list(first)
            while (end < length(parts)) {
                other <- parts[[end + 1L]]
                next_store <- pass(other)
                if (is.null(next_store) || !identical(other[[2L]], loop[[2L]]) ||
                    !identical(other[[3L]], loop[[3L]])) break
                stores <- c(stores, list(next_store))
                end <- end + 1L
            }
            if (end > i) {
                loop[[4L]] <- as.call(c(list(quote(`{`)), stores))
                ptr <- plan(loop, state$registry, once)
                if (!is.null(ptr)) {
                    # Both single- and multi-output fusion reorder writes
                    # across cells. The JIT checks their storage dependencies.
                    distinct <- function(s) !identical(s[[2L]], first[[2L]])
                    attr(ptr, "fused_multiple_outputs") <- any(vapply(stores, distinct, logical(1L)))
                    separate <- lapply(parts[i:end], rewrite_statement, state = state, once = once)
                    original <- as.call(c(list(base::`{`), separate))
                    parts[[i]] <- as.call(list(dispatch_fused, ptr, original))
                    parts <- parts[-seq.int(i + 1L, end)]
                }
            }
        }
        i <- i + 1L
    }
    if (length(parts) == original_length) return(block)
    as.call(c(list(quote(`{`)), parts))
}

# An effectful sequence promise must run in the first original loop.
# Keep each pass eligible for its usual native execution in that case.
dispatch_fused <- function(ptr, original) {
    result <- needs_r(ptr, parent.frame(), FALSE)
    # The separate plans check their own inputs in execution order.
    if (is.character(result)) return(original)
    if (!is.logical(result)) signal_failure(result)
    if (result) original
}
