#ifndef ACCELERATE_H
#define ACCELERATE_H

#include <Rcpp.h>
#include <type_traits>

namespace accelerate {
template<class... Args>
constexpr bool double_arguments() {
    const bool types[] = {std::is_same<Args, double>::value..., true};
    for (bool ok : types) if (!ok) return false;
    return sizeof...(Args) > 0;
}

// Use only for pure, non-throwing functions from the provider's own DLL.
// R constructs the ordinary Rcpp export separately.
template<class... Args>
Rcpp::RObject scalar(double (*fn)(Args...)) {
    static_assert(double_arguments<Args...>(),
                  "accelerate requires scalar double arguments");
    Rcpp::Shield<SEXP> size(Rf_ScalarInteger(sizeof...(Args)));
    return Rcpp::RObject(R_MakeExternalPtrFn(reinterpret_cast<DL_FUNC>(fn),
                                            Rf_install("accelerate.scalar.v1"), size));
}
}

#endif
