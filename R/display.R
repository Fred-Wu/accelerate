# Register function inheritance and the subclass used by trace() before
# the namespace is locked. Keep the constructor separate from accelerate().
#' @importFrom methods new setClass setMethod show
#' @importClassesFrom methods traceable
#' @exportClass accelerate
new_accelerate <- setClass("accelerate", contains = "function")
setClass("accelerateWithTrace", contains = c("accelerate", "traceable"))

# Explicit print() calls otherwise use R's inherited function printer,
# which exposes the rewritten body even when the session option is off.
#' @export
print.accelerate <- function(x, ...) {
    show(x)
    invisible(x)
}

#' @exportMethod show
setMethod("show", "accelerate", function(object) {
    if (isTRUE(getOption("accelerate.show_plan"))) return(print.function(asS3(object)))

    # Let R quote names and format defaults on a temporary function.
    # A mapped or accelerated default can itself contain a whole body.
    params <- formals(object)
    for (i in seq_along(params)) {
        if (typeof(params[[i]]) == "closure")
            params[[i]] <- closure_pointer(params[[i]])
    }
    inputs <- lapply(names(params), as.name)
    call <- as.call(c(list(quote(.accelerate), closure_pointer(object)), inputs))
    display <- as.function(c(params, list(call)), envir = globalenv())
    show(display)
})
