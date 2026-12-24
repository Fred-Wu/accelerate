# The main workflow allows unrelated submission notes. Fail on a native
# code diagnostic even when R classifies it as a NOTE.
log <- readLines("check/accelerate.Rcheck/00check.log")
result <- grep("checking compiled code ", log, value = TRUE)
if (length(result) != 1L || !endsWith(result, " OK"))
    stop("Expected a clean compiled-code check\n", paste(result, collapse = "\n"))

# Loading at the preferred address can hide invalid TLS relocations.
if (.Platform$OS.type == "windows") {
    dll <- "check/accelerate.Rcheck/accelerate/libs/x64/accelerate.dll"
    headers <- pkgbuild::with_build_tools(system2("objdump", c("-p", dll), stdout = TRUE))
    if (!is.null(attr(headers, "status")) || !any(grepl("DIR64", headers, fixed = TRUE)))
        stop("Could not inspect the x64 DLL relocations")
    if (any(grepl("HIGHLOW", headers, fixed = TRUE)))
        stop("Unexpected 32-bit base relocation in accelerate.dll")
}
