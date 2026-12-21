# Refresh the Rust source bundle and notices from the repository root.
# Only this maintainer script needs jsonlite and access to Cargo's registry.
options(warn = 2)

# Some crates omit authors from their published manifests.
authors <- c(
    cc = "Alex Crichton and cc-rs contributors",
    "cranelift-assembler-x64" = "The Cranelift Project Developers",
    "cranelift-assembler-x64-meta" = "The Cranelift Project Developers",
    equivalent = "The equivalent contributors",
    "extendr-api" = "The Extendr contributors",
    "extendr-ffi" = "The Extendr contributors",
    "extendr-macros" = "The Extendr contributors",
    "find-msvc-tools" = "Alex Crichton and cc-rs contributors",
    gimli = "The gimli contributors",
    hashbrown = "Amanieu d'Antras and hashbrown contributors",
    heck = "The heck contributors",
    indexmap = "The indexmap contributors",
    libc = "The Rust Project Developers",
    mach2 = "Nick Fitzgerald, Yuki Okushi and mach2 contributors",
    "windows-link" = "Microsoft Corporation",
    "windows-sys" = "Microsoft Corporation"
)

prepare <- function(crate, name) {
    checks <- file.path(crate, ".cargo-checksum.json")
    data <- jsonlite::read_json(checks)
    # Rust generates Windows imports. unicode-ident's fst files are test fixtures.
    paths <- names(data$files)
    omit <- (startsWith(name, "windows_") & grepl("\\.(lib|a)$", paths)) |
        (name == "unicode-ident" & endsWith(paths, ".fst"))
    if (any(omit)) {
        stopifnot(all(file.remove(file.path(crate, paths[omit]))))
        data$files <- data$files[!omit]
    }
    if (name == "extendr-ffi") {
        build <- file.path(crate, "build.rs")
        code <- readLines(build, encoding = "UTF-8")
        link <- '    println!("cargo:rustc-link-lib=dylib=R");'
        if (sum(code == link) != 1L) stop("Review extendr-ffi linking for the new version")
        code[code == link] <- paste(
            "    // accelerate: leave R symbols to the host for static R installations.",
            '    if cfg!(windows) || libdir.join(format!("libR{}", std::env::consts::DLL_SUFFIX)).is_file() {',
            paste0("    ", link), "    }", sep = "\n")
        writeBin(charToRaw(paste0(code, "\n", collapse = "")), build)
        data$files[["build.rs"]] <- unname(tools::sha256sum(build))
    }
    if (any(omit) || name == "extendr-ffi") {
        writeBin(charToRaw(jsonlite::toJSON(data, auto_unbox = TRUE)), checks)
    }
}

notices <- function(packages, licenses) {
    lines <- c(
        "Rust dependencies of accelerate",
        "===============================", "",
        "Each crate retains its upstream authorship and license. The following",
        "list gives the crate, version, authors and license expression. The",
        "corresponding notices and terms follow, grouped by identical text.",
        "Additional file-level notices remain in src/rust/vendor.tar.xz.", "",
        "The source bundle omits precompiled Windows import libraries and",
        "unicode-ident binary test fixtures. The extendr-ffi build script",
        "links libR on Unix only when the installing R supplies a shared library.", ""
    )
    texts <- character()
    for (id in names(packages)) {
        crate <- file.path("vendor", id)
        meta <- packages[[id]]
        name <- meta$name
        prepare(crate, name)
        by <- if (length(meta$authors)) unlist(meta$authors) else authors[name]
        if (anyNA(by) || !length(meta$license) || !nzchar(meta$license)) {
            stop("Missing author or license for ", id)
        }
        by <- paste(gsub("[[:space:]]*<[^>]+>", "", by), collapse = ", ")
        lines <- c(lines, sprintf("%s %s (%s)", name, meta$version, meta$license), paste0("    ", by))
        docs <- list.files(crate, "^(licen[sc]e|notice|copyright|copying)",
                           ignore.case = TRUE, full.names = TRUE)
        docs <- sort(docs[!dir.exists(docs)], method = "radix")
        if (startsWith(name, "extendr-")) {
            vcs <- jsonlite::read_json(file.path(crate, ".cargo_vcs_info.json"))
            if (!vcs$git$sha1 %in% c("564d0de80ba6cff3f8c04e3b3e336d1346590ec6",
                                   "4848773321e9905f0426d12878b0c212085d4814")) {
                stop("Refresh tools/licenses from the new extendr commit")
            }
            docs <- c(docs, file.path(licenses, c("extendr-LICENSE", "extendr-CONTRIBUTORS.md")))
        }
        if (!length(docs) && meta$license == "Apache-2.0 WITH LLVM-exception") {
            docs <- Sys.glob("vendor/cranelift-codegen-[0-9]*/LICENSE")
        }
        if (!length(docs)) stop("Missing license for ", id)
        for (doc in docs) {
            content <- readLines(doc, warn = FALSE, encoding = "UTF-8")
            text <- trimws(paste(content, collapse = "\n"))
            if (!nzchar(text)) stop("Empty license in ", doc)
            texts <- c(texts, setNames(text, id))
        }
    }
    for (text in unique(texts)) {
        lines <- c(lines, "", strrep("-", 72L), names(texts)[texts == text], "", text)
    }
    paste0(lines, "\n", collapse = "")
}

bundle <- function(archive) {
    files <- list.files("vendor", recursive = TRUE, all.files = TRUE, full.names = TRUE)
    # Order path components bytewise, with directories before longer names.
    files <- files[order(chartr("/", "\001", files), method = "radix")]
    for (path in files) {
        if (nzchar(Sys.readlink(path)) || as.raw(0) %in% readBin(path, "raw", 4096L)) {
            stop("Unexpected non-source file ", path)
        }
    }

    # R's tar records local user names, IDs and timestamps. Normalize those
    # fields and the header checksum to keep the bundle reproducible.
    utils::tar("vendor.tar", files, tar = "internal")
    bytes <- readBin("vendor.tar", "raw", file.size("vendor.tar"))
    info <- file.info(files)
    offset <- 0
    for (i in seq_along(files)) {
        header <- bytes[offset + 1:512]
        mode <- if (bitwAnd(info$mode[i], as.octmode("111"))) "0000755" else "0000644"
        header[101:107] <- charToRaw(mode)
        header[c(109:115, 117:123, 137:147)] <- charToRaw("0")
        header[266:329] <- as.raw(0)
        header[149:156] <- charToRaw(" ")
        header[149:154] <- charToRaw(sprintf("%06o", sum(as.integer(header))))
        header[155] <- as.raw(0)
        bytes[offset + 1:512] <- header
        offset <- offset + 512 * (1 + ceiling(info$size[i] / 512))
    }
    bytes <- c(bytes, raw(-length(bytes) %% 10240))
    # Retain the existing compression when the tar contents are identical.
    if (file.exists(archive)) {
        old <- xzfile(archive, "rb")
        same <- tryCatch(identical(bytes, readBin(old, "raw", length(bytes) + 1L)),
                         finally = close(old))
        if (same) return(invisible(NULL))
    }
    out <- xzfile("vendor.tar.xz", "wb")
    tryCatch(writeBin(bytes, out), finally = close(out))
    stopifnot(file.copy("vendor.tar.xz", archive, overwrite = TRUE))
}

main <- function() {
    if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Install jsonlite to refresh the bundle")
    tmp <- tempfile("accelerate-")
    dir.create(tmp)
    on.exit(unlink(tmp, recursive = TRUE))
    manifest <- c("--manifest-path", "src/rust/Cargo.toml", "--locked")
    metadata <- file.path(tmp, "metadata.json")
    stopifnot(system2("cargo", c("vendor", manifest, "--versioned-dirs",
                                shQuote(file.path(tmp, "vendor"))), stdout = FALSE) == 0L,
              system2("cargo", c("metadata", manifest, "--format-version", "1"),
                      stdout = metadata) == 0L)
    packages <- jsonlite::read_json(metadata)$packages
    names(packages) <- vapply(packages, function(p) paste(p$name, p$version, sep = "-"), "")
    root <- setwd(tmp)
    on.exit(setwd(root), add = TRUE, after = FALSE)
    ids <- sort(list.files("vendor"), method = "radix")
    stopifnot(length(ids) > 0L, all(ids %in% names(packages)))
    text <- notices(packages[ids], file.path(root, "tools/licenses"))
    archive <- file.path(root, "src/rust/vendor.tar.xz")
    bundle(archive)
    writeBin(charToRaw(enc2utf8(text)), file.path(root, "inst/COPYRIGHTS"))
    message("Bundled ", length(ids), " crates in ", file.size(archive), " bytes")
}

main()
