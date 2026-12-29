local({
    saved <- options(accelerate.numeric.mode = "relaxed", accelerate.threads = 1L,
                     accelerate.showPlan = TRUE)
    on.exit(options(saved))
    library(accelerate)
    stopifnot(identical(getOption("accelerate.numeric.mode"), "relaxed"),
              identical(getOption("accelerate.threads"), 1L),
              isTRUE(getOption("accelerate.showPlan")))
})
