// Include in an extendr provider. Supply only pure, non-panicking extern "C"
// functions defined in the provider's own library.
macro_rules! accelerate_scalar {
    ($func:path, $($arg:ty),+ $(,)?) => {{
        use extendr_api::prelude::*;
        unsafe extern "C" {
            #[allow(improper_ctypes, reason = "SEXP is an opaque pointer")]
            fn R_MakeExternalPtrFn(
                ptr: unsafe extern "C" fn() -> *mut std::ffi::c_void,
                tag: extendr_api::SEXP,
                protected: extendr_api::SEXP,
            ) -> extendr_api::SEXP;
        }
        let function: extern "C" fn($($arg),+) -> f64 = $func;
        $(let _: $arg = 0.0_f64;)+
        let arity: Robj = ([$(stringify!($arg)),+].len() as i32).into();
        let tag = Symbol::from_string("accelerate.scalar.v1");
        unsafe {
            Robj::from_sexp(R_MakeExternalPtrFn(
                std::mem::transmute::<extern "C" fn($($arg),+) -> f64, unsafe extern "C" fn() -> *mut std::ffi::c_void>(function),
                tag.get(), arity.get(),
            ))
        }
    }};
}
