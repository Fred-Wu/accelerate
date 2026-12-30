# Check each tool against its own minimum in DESCRIPTION before invoking Cargo.
requirements <- read.dcf("DESCRIPTION", fields = "SystemRequirements")[1L]
parts <- strsplit(requirements, ",[[:space:]]*")[[1L]]

tool_minimum <- function(tool) {
  rule <- grep(paste0("^", tool, " "), parts, value = TRUE, ignore.case = TRUE)
  pattern <- "^[^ ]+ [(]>= ([0-9]+[.][0-9]+([.][0-9]+)?)[)]$"
  if (length(rule) != 1L || !grepl(pattern, rule))
    stop("Expected a minimum version for ", tool, " in DESCRIPTION", call. = FALSE)
  sub(pattern, "\\1", rule)
}

check_tool <- function(tool) {
  minimum <- tool_minimum(tool)
  command <- tolower(tool)
  output <- tryCatch(system2(command, "--version", stdout = TRUE),
                     error = function(e) character())
  version <- paste0("^", command, " ([0-9]+[.][0-9]+([.][0-9]+)?)([- ].*)?$")
  if (length(output) != 1L || !is.null(attr(output, "status")) || !grepl(version, output))
    stop("Cannot determine the version of ", command,
         ". Install Rust from https://rust-lang.org/tools/install/", call. = FALSE)
  actual <- sub(version, "\\1", output)
  if (numeric_version(actual) < numeric_version(minimum))
    stop(tool, " >= ", minimum, " is required. Found ", actual, ".", call. = FALSE)
  message("Using ", output)
}

if (.Platform$OS.type == "unix")
  Sys.setenv(PATH = paste(Sys.getenv("PATH"), path.expand("~/.cargo/bin"), sep = ":"))
check_tool("Cargo")
check_tool("rustc")
