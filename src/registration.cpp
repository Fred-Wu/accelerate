#include <R_ext/Rdynload.h>

static_assert(sizeof(void *) == 8, "accelerate requires a 64-bit R installation");

extern "C" void R_init_accelerate_native_extendr(DllInfo *);

// The generated entry point calls this hook. extendr enables string lookup
// during registration, so require the wrappers' native symbols afterwards.
extern "C" void R_init_accelerate_extendr(void *info) {
    auto *dll = static_cast<DllInfo *>(info);
    R_init_accelerate_native_extendr(dll);
    R_forceSymbols(dll, TRUE);
}
