# Run from the package root. Keep Cargo's registry and build output out
# of the source tree and the user's home directory during installation.
options(warn = 2)
mode <- match.arg(commandArgs(trailingOnly = TRUE),
                  c("--check", "--build", "--test", "--test-provider", "--document"))
windows <- .Platform$OS.type == "windows"
if (.Machine$sizeof.pointer != 8L)
    stop("accelerate requires a 64-bit R installation", call. = FALSE)

# R CMD build may wrap DESCRIPTION fields between any two words.
requirements <- read.dcf("DESCRIPTION", fields = "SystemRequirements")[1L]
requirements <- gsub("[[:space:]]+", " ", requirements)
find_tool <- function(name) {
    pattern <- paste0(name, " \\(>= ([0-9.]+)\\)")
    match <- regmatches(requirements, regexec(pattern, requirements, ignore.case = TRUE))[[1L]]
    if (length(match) != 2L) stop("Missing version requirement for ", name)
    required <- match[2L]
    dirs <- strsplit(Sys.getenv("PATH"), .Platform$path.sep, fixed = TRUE)[[1L]]
    homes <- c(Sys.getenv("CARGO_HOME"), path.expand("~/.cargo"))
    if (windows) homes <- c(homes, file.path(Sys.getenv("USERPROFILE"), ".cargo"))
    dirs <- unique(c(dirs, file.path(homes[nzchar(homes)], "bin")))
    files <- file.path(dirs[nzchar(dirs)], if (windows) paste0(name, ".exe") else name)
    for (exe in files[file.access(files, 1L) == 0L]) {
        info <- tryCatch(system2(exe, "--version", stdout = TRUE, stderr = TRUE),
                         error = function(e) character())
        line <- grep(paste0("^", name, " [0-9]+\\.[0-9]+\\.[0-9]+"), info, value = TRUE)
        if (!length(line)) next
        version <- sub("^[^ ]+ ([0-9.]+).*", "\\1", line[1L])
        if (mode == "--check") message(exe, "  ", line[1L])
        if (numeric_version(version) >= numeric_version(required)) return(exe)
    }
    stop("Install ", name, " >= ", required,
         " using your system package manager or https://rustup.rs/ ",
         "and make it available on PATH or in ~/.cargo/bin.", call. = FALSE)
}

cargo <- find_tool("cargo")
rustc <- find_tool("rustc")
if (windows) {
    host <- system2(rustc, "-vV", stdout = TRUE)
    if (!"host: x86_64-pc-windows-gnu" %in% host)
        stop("Select the x86_64-pc-windows-gnu Rust toolchain for Rtools.", call. = FALSE)
}
if (!file.exists("src/rust/vendor.tar.xz"))
    stop("The bundled Rust sources are missing from src/rust/vendor.tar.xz.", call. = FALSE)
if (mode == "--check") quit(status = 0L)

# Cargo resolves source paths relative to the parent of the config directory.
build <- tempfile("accelerate-")
dir.create(build)
home <- file.path(build, "cargo")
dir.create(home)
utils::untar("src/rust/vendor.tar.xz", exdir = build, tar = "internal")
writeLines(c('[source.crates-io]', 'replace-with = "vendored-sources"',
             '[source.vendored-sources]', 'directory = "vendor"'),
           file.path(home, "config.toml"))
target <- Sys.getenv("CARGO_TARGET_DIR", unset = file.path(build, "target"))
dir.create(target, showWarnings = FALSE, recursive = TRUE)
target <- normalizePath(target, winslash = "/", mustWork = TRUE)
Sys.setenv(CARGO_HOME = home, CARGO_TARGET_DIR = target, CARGO_NET_OFFLINE = "true",
           RUSTC = rustc, R_HOME = R.home(), R_INCLUDE_DIR = R.home("include"))
if (windows) {
    # Generate imports from Windows API declarations using the GNU toolchain.
    if (nzchar(Sys.getenv("CARGO_ENCODED_RUSTFLAGS"))) {
        Sys.setenv(CARGO_ENCODED_RUSTFLAGS = paste(Sys.getenv("CARGO_ENCODED_RUSTFLAGS"),
                                                  "--cfg", "windows_raw_dylib", sep = "\037"))
    } else {
        Sys.setenv(RUSTFLAGS = paste(Sys.getenv("RUSTFLAGS"), "--cfg windows_raw_dylib"))
    }
}

setwd("src")
run <- function(...) {
    status <- system2(cargo, c(...))
    if (status != 0L) stop("Cargo failed with status ", status, call. = FALSE)
}
flags <- c("--release", "--frozen", "-j", "2", "--manifest-path", "rust/Cargo.toml")
if (mode == "--test") {
    run("fmt", "--manifest-path", "rust/Cargo.toml", "--check")
    run("clippy", flags, "--all-targets", "--", "-D", "warnings")
    run("test", flags)
} else if (mode == "--test-provider") {
    source("../tools/ci/test-rust-provider.R")
} else if (mode == "--document") {
    run("run", "--bin", "document", flags)
} else {
    run("build", "--lib", flags)
    lib <- switch(Sys.info()[["sysname"]],
                  Windows = "accelerate.dll", Darwin = "libaccelerate.dylib",
                  "libaccelerate.so")
    if (!file.copy(file.path(target, "release", lib),
                   paste0("accelerate", .Platform$dynlib.ext), overwrite = TRUE))
        stop("Failed to copy the compiled accelerate library", call. = FALSE)
}
