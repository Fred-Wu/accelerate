# The main workflow allows unrelated submission notes. Fail on a native
# code diagnostic even when R classifies it as a NOTE.
log <- readLines("check/accelerate.Rcheck/00check.log")
result <- grep("checking compiled code ", log, value = TRUE)
if (length(result) != 1L || !endsWith(result, " OK"))
    stop("Expected a clean compiled-code check\n", paste(result, collapse = "\n"))
