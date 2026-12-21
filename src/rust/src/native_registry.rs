//! The compiler receives a typed native address only from a provider.
//! A .Call symbol is a lifetime guard and is never used as the scalar entry.
use extendr_api::prelude::*;
use std::ffi::{CStr, c_char, c_void};

#[derive(Clone, Copy)]
pub enum Kind {
    Double,
    Flag,
}

#[derive(Clone)]
pub struct Native {
    pub address: usize,
    pub args: Vec<Kind>,
    pub finish_draw: Option<FinishDraw>,
}

type FinishDraw = unsafe extern "C" fn(f64, f64) -> f64;
type Add = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    usize,
    *const c_char,
    bool,
    Option<FinishDraw>,
);

unsafe extern "C" {
    #[allow(improper_ctypes, reason = "SEXP is an opaque pointer")]
    fn R_ExternalPtrAddrFn(ptr: extendr_ffi::SEXP) -> extendr_ffi::DL_FUNC;
    fn accelerate_register_rcpp(context: *mut c_void, add: Add);
}

type Providers = Vec<(String, Native, bool)>;

// The callback runs synchronously. Copy the temporary C++ signature here.
unsafe extern "C" fn add(
    context: *mut c_void,
    name: *const c_char,
    address: usize,
    signature: *const c_char,
    stats: bool,
    finish_draw: Option<FinishDraw>,
) {
    let providers = unsafe { &mut *context.cast::<Providers>() };
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let args = unsafe { CStr::from_ptr(signature) }
        .to_bytes()
        .iter()
        .map(|c| match c {
            b'd' => Some(Kind::Double),
            b'l' => Some(Kind::Flag),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    if let Some(args) = args {
        providers.push((
            name.into_owned(),
            Native {
                address,
                args,
                finish_draw,
            },
            stats,
        ));
    }
}

pub fn rcpp() -> List {
    let mut providers = Providers::new();
    unsafe { accelerate_register_rcpp((&raw mut providers).cast(), add) };
    List::from_pairs(
        providers
            .into_iter()
            .map(|(name, native, stats)| {
                (
                    name,
                    Robj::from(list!(target = ExternalPtr::new(native), stats = stats)),
                )
            })
            .collect::<Vec<_>>(),
    )
}

// Native providers use the versioned tag in the installed C++ and Rust
// helpers. The arity is computed from the scalar's native function type.
pub fn scalar(ptr: &Robj, arity: i32) -> Option<Native> {
    if !ptr.is_external_pointer() || arity < 1 {
        return None;
    }
    unsafe {
        let tag = extendr_ffi::R_ExternalPtrTag(ptr.get());
        let size = Robj::from_sexp(extendr_ffi::R_ExternalPtrProtected(ptr.get()));
        let address = R_ExternalPtrAddrFn(ptr.get())? as usize;
        if tag != extendr_ffi::Rf_install(c"accelerate.scalar.v1".as_ptr())
            || size.as_integer()? != arity
        {
            return None;
        }
        Some(Native {
            address,
            args: vec![Kind::Double; arity as usize],
            finish_draw: None,
        })
    }
}
