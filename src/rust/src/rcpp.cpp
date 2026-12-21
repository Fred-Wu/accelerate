#define RCPP_NO_MODULES
#define RCPP_USE_GLOBAL_ROSTREAM
#include <Rcpp.h>
#include <R_ext/Utils.h>
#include <Rmath.h>
#include <cmath>
#include <limits>
#include <cstdint>
#include <type_traits>

// Called by generated code. Keep R's nonlocal jump inside this call, so
// Rust can restore any borrowed output buffers before R handles the signal.
extern "C" SEXP accelerate_check_interrupt() {
    SEXP classes = PROTECT(Rf_mkString("condition"));
    SEXP result = R_tryCatch(
        [](void *) -> SEXP {
            R_CheckUserInterrupt();
            return R_NilValue;
        }, nullptr, classes,
        [](SEXP condition, void *) { return condition; }, nullptr, nullptr, nullptr);
    UNPROTECT(1);
    return result;
}

namespace {
using FinishDraw = double (*)(double, double);
using Add = void (*)(void *, const char *, std::uintptr_t, const char *, bool, FinishDraw);

// Sugar's result type carries the scalar function as a template argument.
// decltype selects it at build time without constructing an R vector.
template<class Expr> struct Sugar;
template<Rcpp::sugar::DDFun Fn, bool NA, class Vec>
struct Sugar<Rcpp::sugar::Vectorized<Fn, NA, Vec>> {
    static constexpr auto scalar = Fn;
};

// R selects the dedicated base-2 and base-10 functions for those bases.
// Other bases need two scalar logarithms. Keep the unary path separate.
double log_base(double x, double base) {
    if (base == 2) return std::log2(x);
    if (base == 10) return std::log10(x);
    return std::log(x) / std::log(base);
}

// R uses floor division, with a correction for a quotient rounded across
// an integer boundary. Leave exceptional divisors and precision warnings to R.
template<bool remainder>
double floor_divide(double x, double y) {
    const double q = x / y;
    if (!std::isfinite(q) || !std::isfinite(y) ||
        std::abs(q) >= 1 / std::numeric_limits<double>::epsilon() ||
        std::abs(y) >= 1 / std::numeric_limits<double>::epsilon())
        return std::numeric_limits<double>::quiet_NaN();
    // A tiny negative quotient can round its residual to the full divisor.
    // The quotient here depends only on the signs, even after underflow.
    if (!remainder && std::abs(x) < std::abs(y))
        return x != 0 && std::signbit(x) != std::signbit(y) ? -1.0 : 0.0;
    const long double integral = std::floor(q);
    const long double residual = std::fma(-integral, static_cast<long double>(y),
                                          static_cast<long double>(x));
    const long double correction = std::floor(residual / y);
    if constexpr (remainder) return residual - correction * y;
    return integral + correction + 0.0;
}

// stats forces the denominator's parameter between the two draws. It can
// itself consume random numbers, so let the caller evaluate it at that point.
double random_nbeta(double a, double ncp) {
    return R::rnchisq(2 * a, ncp);
}
double finish_nbeta(double x, double b) {
    return x / (x + R::rchisq(2 * b));
}
double random_nt(double ncp) {
    return R::rnorm(ncp, 1);
}
double finish_nt(double x, double df) {
    return x / std::sqrt(R::rchisq(df) / df);
}
double random_nf(double df1, double ncp) {
    return R::rnchisq(df1, ncp) / df1;
}
double finish_nf(double x, double df2) {
    return x / (R::rchisq(df2) / df2);
}

struct Registry {
    void *context;
    Add add;

    // In these Rcpp signatures int denotes an R logical flag.
    template<class... Args>
    void register_function(const char *name, double (*fn)(Args...), bool stats = false,
                           FinishDraw finish = nullptr) const {
        static_assert(((std::is_same_v<Args, double> || std::is_same_v<Args, int>) && ...));
        const char signature[] = {(std::is_same_v<Args, double> ? 'd' : 'l')..., 0};
        add(context, name, reinterpret_cast<std::uintptr_t>(fn), signature, stats, finish);
    }
};
}

// Called once. The registered pointers refer to the functions themselves.
extern "C" void accelerate_register_rcpp(void *context, Add add) {
    const Registry registry{context, add};
#define MATH(name) registry.register_function(#name, \
    Sugar<decltype(Rcpp::name(std::declval<SEXP>()))>::scalar)
    MATH(abs);
    MATH(sqrt);
    MATH(floor);
    MATH(ceiling);
    MATH(exp);
    MATH(expm1);
    MATH(log);
    MATH(log1p);
    MATH(log10);
    MATH(sin);
    MATH(cos);
    MATH(tan);
    MATH(asin);
    MATH(acos);
    MATH(atan);
    MATH(sinh);
    MATH(cosh);
    MATH(tanh);
#undef MATH

    // Rcpp has no real-valued Sugar equivalents for these operations.
    using Unary = double (*)(double);
    registry.register_function("log2", static_cast<Unary>(&std::log2));
    registry.register_function("log_base", &log_base);
    registry.register_function("asinh", static_cast<Unary>(&std::asinh));
    registry.register_function("acosh", static_cast<Unary>(&std::acosh));
    registry.register_function("atanh", static_cast<Unary>(&std::atanh));
    registry.register_function("atan2", static_cast<double (*)(double, double)>(&std::atan2));
    registry.register_function("sign", &R::sign);
    registry.register_function("trunc", &R::ftrunc);
    registry.register_function("round", &R::fround);
    registry.register_function("signif", &R::fprec);
    registry.register_function("^", &R_pow);
    registry.register_function("%%", &floor_divide<true>);
    registry.register_function("%/%", &floor_divide<false>);
    registry.register_function("sinpi", static_cast<Unary>(&::sinpi));
    registry.register_function("cospi", static_cast<Unary>(&::cospi));
    registry.register_function("tanpi", &Rtanpi);
    registry.register_function("gamma", &R::gammafn);
    registry.register_function("lgamma", &R::lgammafn);
    registry.register_function("factorial", &R::gammafn);
    registry.register_function("lfactorial", &R::lgammafn);
    registry.register_function("digamma", &R::digamma);
    registry.register_function("trigamma", &R::trigamma);
    registry.register_function("psigamma", &R::psigamma);
    registry.register_function("beta", &R::beta);
    registry.register_function("lbeta", &R::lbeta);
    registry.register_function("choose", &R::choose);
    registry.register_function("lchoose", &R::lchoose);
    registry.register_function("besselI", &R::bessel_i);
    registry.register_function("besselJ", &R::bessel_j);
    registry.register_function("besselK", &R::bessel_k);
    registry.register_function("besselY", &R::bessel_y);

#define DISTRIBUTION(family) \
    registry.register_function("d" #family, &R::d##family, true); \
    registry.register_function("p" #family, &R::p##family, true); \
    registry.register_function("q" #family, &R::q##family, true)
    DISTRIBUTION(norm);
    DISTRIBUTION(lnorm);
    DISTRIBUTION(unif);
    DISTRIBUTION(logis);
    DISTRIBUTION(cauchy);
    DISTRIBUTION(weibull);
    DISTRIBUTION(exp);
    DISTRIBUTION(gamma);
    DISTRIBUTION(beta);
    DISTRIBUTION(nbeta);
    DISTRIBUTION(chisq);
    DISTRIBUTION(nchisq);
    DISTRIBUTION(f);
    DISTRIBUTION(nf);
    DISTRIBUTION(t);
    DISTRIBUTION(nt);
    DISTRIBUTION(pois);
    DISTRIBUTION(binom);
    DISTRIBUTION(nbinom);
    DISTRIBUTION(nbinom_mu);
    DISTRIBUTION(geom);
    DISTRIBUTION(hyper);
    DISTRIBUTION(wilcox);
    DISTRIBUTION(signrank);
#undef DISTRIBUTION
    registry.register_function("ptukey", &R::ptukey, true);
    registry.register_function("qtukey", &R::qtukey, true);

#define DRAW(family) registry.register_function("r" #family, &R::r##family, true)
    DRAW(norm);
    DRAW(lnorm);
    DRAW(unif);
    DRAW(logis);
    DRAW(cauchy);
    DRAW(weibull);
    DRAW(exp);
    DRAW(gamma);
    DRAW(beta);
    DRAW(chisq);
    DRAW(nchisq);
    DRAW(f);
    DRAW(t);
    DRAW(pois);
    DRAW(binom);
    DRAW(nbinom);
    DRAW(geom);
    DRAW(hyper);
    DRAW(wilcox);
    DRAW(signrank);
#undef DRAW
    registry.register_function("rnbinom_mu", &Rf_rnbinom_mu, true);
    registry.register_function("rnbeta", &random_nbeta, true, &finish_nbeta);
    registry.register_function("rnt", &random_nt, true, &finish_nt);
    registry.register_function("rnf", &random_nf, true, &finish_nf);
}
