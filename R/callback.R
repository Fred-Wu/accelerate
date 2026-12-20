# An explicitly accelerated helper can join any numerical loop. Limit
# ordinary R callbacks to the existing straight-line counted loops.
callback_loop <- function(expr, fallback, registry) {
    direct <- identical(expr, fallback) && identical(expr[[1L]], quote(`for`)) &&
        is.call(expr[[3L]]) && length(expr[[3L]]) == 2L &&
        is.symbol(expr[[3L]][[1L]]) &&
        as.character(expr[[3L]][[1L]]) %in% c("seq_along", "seq_len") &&
        !any(all.names(expr[[4L]]) %in% c("break", "next", "return", "for", "while", "repeat"))
    ptr <- callback_plan(expr, registry, direct)
    if (is.null(ptr)) return(fallback)
    as.call(list(dispatch_loop, ptr, fallback))
}
