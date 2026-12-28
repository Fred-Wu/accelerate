# The main workflow allows unrelated submission notes. Fail on a native
# code diagnostic even when R classifies it as a NOTE.
log <- readLines("check/accelerate.Rcheck/00check.log")
result <- grep("checking compiled code ", log, value = TRUE)
if (length(result) != 1L || !endsWith(result, " OK"))
    stop("Expected a clean compiled-code check\n", paste(result, collapse = "\n"))

# Check the shipped wrappers against the native interface built by R CMD check.
dll <- list.files("check/accelerate.Rcheck/accelerate/libs", recursive = TRUE,
                  full.names = TRUE, pattern = "^accelerate\\.(dll|so)$")
stopifnot(length(dll) == 1L)
wrappers <- tempfile(fileext = ".R")
status <- system2("Rscript", c("--vanilla", "tools/document.R", "accelerate",
                               shQuote(dll), shQuote(wrappers)))
if (status != 0L)
    stop("Could not generate wrappers from ", dll)
if (!identical(readLines(wrappers), readLines("R/extendr-wrappers.R")))
    stop("Regenerate R/extendr-wrappers.R in a fresh R session with ",
         "devtools::clean_dll() followed by devtools::document()")

# Loading at the preferred address can hide invalid TLS relocations.
if (.Platform$OS.type == "windows") {
    headers <- pkgbuild::with_build_tools(system2("objdump", c("-p", dll), stdout = TRUE))
    if (!is.null(attr(headers, "status")) || !any(grepl("DIR64", headers, fixed = TRUE)))
        stop("Could not inspect the x64 DLL relocations")
    if (any(grepl("HIGHLOW", headers, fixed = TRUE)))
        stop("Unexpected 32-bit base relocation in accelerate.dll")
}
