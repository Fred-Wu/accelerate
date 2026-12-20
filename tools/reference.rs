// Handwritten baseline for tools/benchmark.R. The .C interface supplies two
// distinct R double vectors of length n, and scalar threshold and n.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn threshold_scan(
    x: *const f64,
    threshold: *const f64,
    n: *const i32,
    y: *mut f64,
) {
    let n = unsafe { *n as usize };
    let cutoff = unsafe { *threshold };
    let input = unsafe { std::slice::from_raw_parts(x, n) };
    let output = unsafe { std::slice::from_raw_parts_mut(y, n) };
    let mut sum = 0.0;
    for (&value, result) in input.iter().zip(output) {
        sum = if value > cutoff { sum + value } else { 0.0 };
        *result = sum;
    }
}
