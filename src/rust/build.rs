use std::process::Command;

fn main() {
    for var in ["R_HOME", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=src/rcpp.cpp");
    let rscript = std::env::var_os("R_HOME")
        .map(|home| std::path::PathBuf::from(home).join("bin").join("Rscript"))
        .unwrap_or_else(|| "Rscript".into());
    let output = Command::new(rscript)
        .args([
            "--vanilla",
            "-e",
            "cat(R.home('include'), system.file('include', package='Rcpp', mustWork=TRUE), sep='\\n')",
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
    println!("cargo:rerun-if-changed={r}/Rmath.h");
    println!("cargo:rerun-if-changed={rcpp}/Rcpp/Rmath.h");
    println!("cargo:rerun-if-changed={rcpp}/Rcpp/sugar/functions/math.h");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(r)
        .flag("-isystem")
        .flag(rcpp)
        .file("src/rcpp.cpp")
        .compile("accelerate_rcpp");
}
