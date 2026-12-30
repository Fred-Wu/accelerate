# Enforce the minimum versions declared in the package manifests.
description <- read.dcf("DESCRIPTION")
r_min <- sub("^R \\(>= ([0-9.]+)\\)$", "\\1", description[1, "Depends"])
rcpp_min <- sub("^Rcpp \\(>= ([0-9.-]+)\\)$", "\\1", description[1, "LinkingTo"])
rust_min <- sub('^rust-version = "([0-9.]+)"$', "\\1",
                grep("^rust-version =", readLines("src/rust/Cargo.toml"), value = TRUE))
stopifnot(length(rust_min) == 1L,
          all(vapply(c("Cargo", "rustc"), function(tool)
              grepl(paste0(tool, " (>= ", rust_min, ")"),
                    description[1, "SystemRequirements"], fixed = TRUE), logical(1))))

verify <- function(name, actual, required) {
    actual <- numeric_version(actual)
    required <- numeric_version(required)
    message(name, " ", actual)
    if (actual < required) {
        stop("Expected ", name, " >= ", required)
    }
}

rust <- system2("rustc", "-vV", stdout = TRUE)
cargo <- system2("cargo", "--version", stdout = TRUE)
host <- sub("^host: ", "", grep("^host: ", rust, value = TRUE))
stopifnot(length(host) == 1L, .Machine$sizeof.pointer == 8L)
message("Rust host ", host)
if (.Platform$OS.type == "windows" && host != "x86_64-pc-windows-gnu") {
    stop("Rtools requires the x86_64-pc-windows-gnu Rust toolchain")
}
verify("R", getRversion(), r_min)
verify("Rcpp", packageVersion("Rcpp"), rcpp_min)
verify("rustc", strsplit(rust[1], " ")[[1]][2], rust_min)
verify("cargo", strsplit(cargo[1], " ")[[1]][2], rust_min)

# Exercise the installation checks independently of the runner's toolchain.
check_versions <- function(cargo, rustc) {
    previous <- Sys.getenv("PATH")
    on.exit(Sys.setenv(PATH = previous))
    versions <- c(cargo = cargo, rustc = rustc)
    system2 <- function(command, ...) paste(command, versions[[command]], "(test)")
    tryCatch({
        suppressMessages(sys.source("tools/msrv.R", envir = environment()))
        TRUE
    }, error = conditionMessage)
}
stopifnot(isTRUE(check_versions(rust_min, rust_min)),
          startsWith(check_versions("1.0.0", rust_min), "Cargo >="),
          startsWith(check_versions(rust_min, "1.0.0"), "rustc >="),
          grepl("cannot determine", check_versions("unknown", rust_min), ignore.case = TRUE))

# The generated Makevars uses both files for offline builds. Standalone
# Cargo tests use a separate target outside the source tree.
stopifnot(file.exists("src/rust/vendor.tar.xz"), file.exists("src/rust/vendor-config.toml"))
if (nzchar(Sys.getenv("GITHUB_ENV"))) {
    tmp <- normalizePath(Sys.getenv("RUNNER_TEMP"), winslash = "/", mustWork = TRUE)
    cat("CARGO_NET_OFFLINE=true\nCARGO_TARGET_DIR=", file.path(tmp, "accelerate-target"),
        "\n", sep = "", file = Sys.getenv("GITHUB_ENV"), append = TRUE)
}

# R CMD check --as-cran checks configure with checkbashisms on Unix.
# Some runners omit this tool. Extract just the verified Debian script
# into the job's temporary directory, outside the R source package.
if (.Platform$OS.type == "unix" && nzchar(Sys.getenv("GITHUB_PATH")) &&
    !nzchar(Sys.which("checkbashisms"))) {
    dir <- file.path(Sys.getenv("RUNNER_TEMP"), "accelerate-check-tools")
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    url <- "https://deb.debian.org/debian/pool/main/d/devscripts/devscripts_2.26.18.tar.xz"
    digest <- "d155c986ded158c93ad6cde9951d93330ed3cc66654599ce9a4780c7cdd197f1"
    archive <- tempfile(fileext = ".tar.xz")
    download.file(url, archive, mode = "wb", quiet = TRUE)
    stopifnot(unname(tools::sha256sum(archive)) == digest)
    script <- "devscripts/scripts/checkbashisms.pl"
    untar(archive, files = script, exdir = dir)
    exe <- file.path(dir, "checkbashisms")
    stopifnot(file.copy(file.path(dir, script), exe, overwrite = TRUE))
    Sys.chmod(exe, "0755")
    stopifnot(system2(exe, c("-p", "-n", "configure", "configure.win")) == 0L)
    cat(dir, "\n", sep = "", file = Sys.getenv("GITHUB_PATH"), append = TRUE)
}
