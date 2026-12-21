use extendr_api::prelude::*;
include!("accelerate.rs");

#[extendr]
extern "C" fn rust_step(x: f64, offset: f64) -> f64 {
    x * 2.0 + offset
}

#[extendr]
fn rust_functions() -> List {
    list!(rust_step = accelerate_scalar!(rust_step, f64, f64))
}

extendr_module! {
    mod accelerate_provider;
    fn rust_step;
    fn rust_functions;
}

#[unsafe(no_mangle)]
unsafe extern "C" fn R_init_accelerate_provider(info: *mut extendr_ffi::DllInfo) {
    R_init_accelerate_provider_extendr(info);
}
