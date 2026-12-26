local({
    saved <- options(accelerate.numeric.mode = "strict", accelerate.threads = 1L,
                     accelerate.show_plan = TRUE)
    on.exit(options(saved))
    library(accelerate)
    stopifnot(identical(getOption("accelerate.numeric.mode"), "strict"),
              identical(getOption("accelerate.threads"), 1L),
              isTRUE(getOption("accelerate.show_plan")))
})
