# Maintainer tests only. R CMD INSTALL uses the generated rextendr files.
options(warn = 2)
mode <- match.arg(commandArgs(trailingOnly = TRUE), c("--test", "--test-provider"))
source("tools/msrv.R")

# Cargo resolves source paths relative to the parent of the config directory.
build <- tempfile("accelerate-")
dir.create(build)
home <- file.path(build, "cargo")
dir.create(home)
utils::untar("src/rust/vendor.tar.xz", exdir = build, tar = "internal")
stopifnot(file.copy("src/rust/vendor-config.toml", file.path(home, "config.toml")))
target <- Sys.getenv("CARGO_TARGET_DIR", unset = file.path(build, "target"))
dir.create(target, showWarnings = FALSE, recursive = TRUE)
target <- normalizePath(target, winslash = "/", mustWork = TRUE)
Sys.setenv(CARGO_HOME = home, CARGO_TARGET_DIR = target, CARGO_NET_OFFLINE = "true",
           R_HOME = R.home(), R_INCLUDE_DIR = R.home("include"))
if (.Platform$OS.type == "windows") {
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
    status <- system2("cargo", c(...))
    if (status != 0L) stop("Cargo failed with status ", status, call. = FALSE)
}
flags <- c("--release", "--frozen", "-j", "2", "--manifest-path", "rust/Cargo.toml")
if (mode == "--test") {
    run("fmt", "--manifest-path", "rust/Cargo.toml", "--check")
    run("clippy", flags, "--all-targets", "--", "-D", "warnings")
    run("test", flags)
    # The development rlib contains this crate and its Rcpp bridge. The
    # staticlib also includes Rust's own runtime and dependency objects.
    listing <- file.path(target, "accelerate.ll")
    run("rustc", "--lib", "--crate-type", "rlib", "--frozen", "-j", "2", "--manifest-path", "rust/Cargo.toml",
        "--", "-Ccodegen-units=1", shQuote(paste0("--emit=llvm-ir=", listing)))
    archive <- file.path(target, "debug", "libaccelerate.rlib")
    symbols <- system2("nm", c("-g", shQuote(archive)), stdout = TRUE, stderr = TRUE)
    stopifnot(is.null(attr(symbols, "status")),
              any(grepl(" T _?R_init_accelerate_native_extendr$", symbols)),
              any(grepl(" T _?accelerate_register_rcpp$", symbols)))
    fatal <- grep("[[:space:]](__imp_)?_?(abort|exit|_exit|_Exit|quick_exit)$|3std7process(5abort|4exit)",
                  symbols, value = TRUE)
    # Rust instantiates the standard thread destructor in the calling crate.
    # nm cannot identify the caller. Accept only a direct abort in that
    # destructor, failing closed on other calls or address references.
    if (any(grepl("3std7process5abort", fatal, fixed = TRUE))) {
        ir <- readLines(listing, warn = FALSE)
        refs <- grep("3std7process5abort", ir, fixed = TRUE)
        refs <- refs[!startsWith(ir[refs], "declare ")]
        functions <- grep("^define ", ir)
        owners <- findInterval(refs, functions)
        if (length(refs) && all(owners > 0L) &&
            all(grepl("^ +(call|invoke) void @[^ ]+3std7process5abort[(][)]", ir[refs])) &&
            all(grepl("3std6thread(9lifecycle|6scoped).*6PacketbE.*4Drop4dropC",
                      ir[functions[owners]]))) {
            fatal <- fatal[!grepl("3std7process5abort", fatal, fixed = TRUE)]
        }
    }
    if (length(fatal))
        stop("Process termination in package code\n", paste(fatal, collapse = "\n"))
} else {
    source("../tools/ci/test-rust-provider.R")
}
