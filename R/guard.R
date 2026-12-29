# Skip runs of iterations that cannot call R. Only the predicate goes
# into the search plan. The original body runs in the user's function.
guarded_loop <- function(expr, state) {
    seq <- expr[[3L]]
    if (!is.call(seq) || length(seq) != 2L ||
        !identical(seq[[1L]], quote(seq_along)) || !is.symbol(seq[[2L]]))
        return(expr)
    body <- expr[[4L]]
    block <- identical(body[[1L]], quote(`{`))
    branch <- if (block && length(body) > 1L) body[[2L]] else body
    if (!is.call(branch) || length(branch) != 3L ||
        !identical(branch[[1L]], quote(`if`))) return(expr)
    if (block && length(body) > 2L) {
        if (!identical(branch[[3L]], call("next"))) return(expr)
        branch[[2L]] <- call("!", branch[[2L]])
    }
    probe <- expr
    branch[[3L]] <- call("break")
    probe[[4L]] <- branch
    ptr <- plan(probe, expression_registry(state$registry))
    if (is.null(ptr)) return(expr)

    # Keep the loop in the original frame. Calls to the three scan
    # helpers at this level have the same depth. Recursion uses its own
    # slot, and a non-local exit leaves only two numbers for reuse.
    cursors <- new.env(parent = emptyenv())
    tail <- expr
    tail[[3L]] <- as.call(list(scan_tail, cursors))
    out <- substitute(
        if (INIT(PLAN, CURSORS, SEQ)) {
            repeat {
                if (ADVANCE(PLAN, CURSORS, INDEX)) {
                    TAIL
                    break
                }
                BODY
            }
        },
        list(INIT = begin_scan, SEQ = seq, ADVANCE = advance_scan,
             PLAN = ptr, CURSORS = cursors, INDEX = as.character(expr[[2L]]),
             TAIL = tail, BODY = expr[[4L]]))
    # Use base if and attach the original loop directly. The caller may
    # have masked either `if` or `{`.
    out[[1L]] <- base::`if`
    out[[4L]] <- expr
    out
}

begin_scan <- function(ptr, cursors, sequence) {
    if (!can_scan(ptr, parent.frame())) return(FALSE)
    # An unmasked seq_along() always supplies the consecutive indices.
    cursors[[as.character(sys.nframe())]] <- c(1L, length(sequence))
    TRUE
}

advance_scan <- function(ptr, cursors, index) {
    frame <- parent.frame()
    key <- as.character(sys.nframe())
    cursor <- cursors[[key]]
    start <- cursor[[1L]]
    n <- cursor[[2L]]
    if (start >= n || n > .Machine$integer.max) return(TRUE)
    # The first test runs in R so any promises it needs are forced
    # at the original use site, including a caller-supplied threshold.
    if (start == 1L) {
        if (exists(index, frame, inherits = FALSE) &&
            (bindingIsActive(index, frame) || bindingIsLocked(index, frame)))
            return(TRUE)
        cursors[[key]] <- c(2L, n)
        assign(index, 1L, frame)
        return(FALSE)
    }
    hit <- seek(ptr, frame, start, n)
    if (!is.integer(hit)) signal_failure(hit)
    # A failed guard returns start. Keep every unexamined iteration.
    if (hit == start) return(TRUE)
    # Short gaps cost more to dispatch than to run in R bytecode.
    # This only selects the engine for the remaining iterations.
    if (hit == n || hit - start < 256L) {
        cursors[[key]] <- c(hit, n)
        return(TRUE)
    }
    cursors[[key]] <- c(hit + 1L, n)
    assign(index, hit, frame)
    FALSE
}

scan_tail <- function(cursors) {
    cursor <- cursors[[as.character(sys.nframe())]]
    start <- cursor[[1L]]
    n <- cursor[[2L]]
    if (start == 1L) seq_len(n) else start:n
}
