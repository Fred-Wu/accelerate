use std::process::Command;

fn main() {
    for var in ["R_HOME", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=src/rcpp.cpp");
    println!("cargo:rerun-if-changed=src/cache.cpp");
    let rscript = std::env::var_os("R_HOME")
        .map(|home| std::path::PathBuf::from(home).join("bin").join("Rscript"))
        .unwrap_or_else(|| "Rscript".into());
    let output = Command::new(rscript)
        .args([
            "--vanilla",
            "-e",
            // Windows Rscript needs the entire -e expression on one line.
            concat!(
                "cat(R.home('include'), system.file('include', package='Rcpp', mustWork=TRUE), ",
                "'binom.kind' %in% names(formals(base::RNGkind)), sep='\\n')",
            ),
        ])
        .output()
        .expect("Rscript is required to locate the R and Rcpp headers");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let paths = String::from_utf8(output.stdout).expect("R include paths");
    let mut paths = paths.lines();
    let r = paths.next().expect("R include directory");
    let rcpp = paths.next().expect("Rcpp include directory");
    println!("cargo:rustc-check-cfg=cfg(r_binom_kind)");
    if paths.next() == Some("TRUE") {
        println!("cargo:rustc-cfg=r_binom_kind");
    }
    println!("cargo:rerun-if-changed={r}/Rversion.h");
    println!("cargo:rerun-if-changed={r}/Rmath.h");
    println!("cargo:rerun-if-changed={rcpp}/Rcpp/Rmath.h");
    println!("cargo:rerun-if-changed={rcpp}/Rcpp/sugar/functions/math.h");
    let mut bridge = cc::Build::new();
    bridge
        .cpp(true)
        .std("c++17")
        .include(r)
        .flag("-isystem")
        .flag(rcpp)
        .file("src/rcpp.cpp")
        .file("src/cache.cpp");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // cc defaults to the installed SDK version, which can exceed the
        // deployment target of both the Rust archive and R's linker.
        let deployment = Command::new(std::env::var_os("RUSTC").unwrap())
            .arg("--target")
            .arg(std::env::var_os("TARGET").unwrap())
            .args(["--print", "deployment-target"])
            .output()
            .expect("querying the Rust deployment target");
        let deployment = String::from_utf8(deployment.stdout).expect("macOS deployment target");
        let (key, version) = deployment
            .trim()
            .split_once('=')
            .expect("deployment target");
        bridge.env(key, version);

        // R can select GNU C++ on macOS. Cargo also links the bridge into
        // extendr's document executable, where cc otherwise assumes libc++.
        let compiler = bridge.get_compiler();
        if compiler.is_like_gnu() {
            let output = compiler
                .to_command()
                .arg("-print-file-name=libstdc++.dylib")
                .output()
                .expect("locating the GNU C++ runtime");
            let path = String::from_utf8(output.stdout).expect("GNU C++ runtime path");
            let dir = std::path::Path::new(path.trim())
                .parent()
                .expect("GNU C++ library directory");
            println!("cargo:rustc-link-search=native={}", dir.display());
            bridge.cpp_link_stdlib("stdc++");
        }
    }
    bridge.compile("accelerate_rcpp");
}
