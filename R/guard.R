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
        if (!identical(branch[[3L]], quote(next))) return(expr)
        branch[[2L]] <- call("!", branch[[2L]])
    }
    probe <- expr
    branch[[3L]] <- quote(break)
    probe[[4L]] <- branch
    ptr <- plan(probe, state$registry)
    if (is.null(ptr)) return(expr)

    if (state$standalone) {
        # A one-shot plan owns its cursor. Keep it out of the caller's
        # workspace even if the body throws or transfers control.
        key <- cursor <- new.env(parent = emptyenv())
    } else {
        # A reusable function needs a fresh cursor in each invocation.
        key <- ".accelerate_cursor"
        if (!is.null(state$original)) {
            state$names <- c(state$names, all.names(state$original))
            state$original <- NULL
        }
        while (key %in% state$names) key <- paste0(key, "_")
        state$names <- c(state$names, key)
        cursor <- as.name(key)
    }
    tail <- expr
    tail[[3L]] <- as.call(list(scan_tail, cursor))
    out <- substitute(
        if (INIT(PLAN, KEY, SEQ)) {
            repeat {
                if (ADVANCE(PLAN, CURSOR, INDEX)) {
                    TAIL
                    break
                }
                BODY
            }
            CLEANUP(KEY)
        } else ORIGINAL,
        list(INIT = begin_scan, KEY = key, SEQ = seq, ADVANCE = advance_scan,
             PLAN = ptr, CURSOR = cursor, INDEX = as.character(expr[[2L]]),
             TAIL = tail, BODY = expr[[4L]], CLEANUP = end_scan, ORIGINAL = expr))
    # This guard must be able to select the original loop even if the
    # user's environment defines its own control operators.
    out[[1L]] <- base::`if`
    out
}

begin_scan <- function(ptr, key, sequence) {
    frame <- parent.frame()
    if (!can_scan(ptr, frame)) return(FALSE)
    if (is.environment(key)) {
        cursor <- key
    } else {
        if (exists(key, frame, inherits = FALSE)) return(FALSE)
        cursor <- new.env(parent = emptyenv())
    }
    cursor$sequence <- sequence
    cursor$start <- 1L
    if (is.character(key)) assign(key, cursor, frame)
    TRUE
}

advance_scan <- function(ptr, cursor, index) {
    frame <- parent.frame()
    if (!is.integer(cursor$sequence) || is.object(cursor$sequence)) return(TRUE)
    n <- length(cursor$sequence)
    start <- cursor$start
    if (start >= n || n > .Machine$integer.max) return(TRUE)
    # The first test runs in R so any promises it needs are forced
    # at the original use site, including a caller-supplied threshold.
    if (start == 1L) {
        if (exists(index, frame, inherits = FALSE) &&
            (bindingIsActive(index, frame) || bindingIsLocked(index, frame)))
            return(TRUE)
        cursor$start <- 2L
        assign(index, 1L, frame)
        return(FALSE)
    }
    hit <- seek(ptr, frame, start, n)
    if (!is.integer(hit)) signal_failure(hit)
    # A failed guard returns start. Keep every unexamined iteration.
    if (hit == start) return(TRUE)
    cursor$start <- hit
    # Short gaps cost more to dispatch than to run in R bytecode.
    # This only selects the engine for the remaining iterations.
    if (hit == n || hit - start < 256L) return(TRUE)
    cursor$start <- hit + 1L
    assign(index, hit, frame)
    FALSE
}

scan_tail <- function(cursor) {
    if (cursor$start == 1L) cursor$sequence else cursor$start:length(cursor$sequence)
}

end_scan <- function(key) {
    frame <- parent.frame()
    if (is.character(key) && !environmentIsLocked(frame) && exists(key, frame, inherits = FALSE))
        rm(list = key, envir = frame)
    invisible(NULL)
}
