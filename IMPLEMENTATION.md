# accelerate 0.0.1

`accelerate(f, native = NULL)` accepts a standalone `for` loop, a braced
block containing a `for` loop, or an R function. Standalone code runs
immediately in the calling environment. For a function, `accelerate()`
returns a callable copy and leaves the input unchanged. R evaluates setup,
unsupported operations and result construction. `native_register()` supplies
session mappings for subsequent calls to `accelerate()`. A named `native`
list supplies mappings local to one standalone call or returned function.

## Build and run

Source installation requires 64-bit R 4.6 or later, the Rcpp headers,
make, a C++17 compiler, a system linker, and Cargo and rustc 1.97 or later.
Cranelift 0.138.2 sets the minimum Rust version. The configuration scripts
check the tool versions on the system path and in the user's Cargo bin
directory. Windows builds use Rtools and the `x86_64-pc-windows-gnu` Rust
toolchain.

`tools/build-rust.R` extracts `src/rust/vendor.tar.xz` in a temporary
directory. Cargo builds from these sources with the lockfile frozen,
network access disabled, and two compilation jobs. The build uses a
temporary Cargo home and respects an explicit `CARGO_TARGET_DIR`. The
installed R package loads a Rust shared library containing extendr and
Cranelift. Compiling loops at runtime requires permission to allocate
executable memory on a supported processor.

After changing dependencies, refresh `Cargo.lock` and run
`python3 tools/vendor-rust.py` with Python 3.11 or later. This maintainer
step uses `cargo vendor --locked`, updates `inst/COPYRIGHTS` and creates the
compressed source archive. The archive excludes precompiled Windows
libraries. Rust generates Windows imports from the API declarations.
The bundled extendr-ffi build script links to the installing R's shared
library when present. On Unix with static R, the host resolves R symbols.

Run these commands from the package root.

```sh
R CMD INSTALL .
R CMD build .
R CMD check accelerate_0.0.1.tar.gz
```

```r
library(accelerate)

x <- c(2, 4, -1, 6)
y <- numeric(length(x))
accelerate(for (i in seq_along(x)) {
    y[i] <- 2 * x[i] + 1
})
stopifnot(identical(y, c(5, 9, -1, 13)), identical(i, 4L))

running <- function(x, threshold) {
    y <- numeric(length(x))
    s <- 0
    for (i in seq_along(x)) {
        if (x[i] > threshold) s <- s + x[i] else s <- 0
        y[i] <- s
    }
    y
}

fast <- accelerate(running)
stopifnot(identical(fast(c(1, 2, -1, 4, 5), 0), c(1, 3, 0, 4, 9)))
```

## Execution

The package ships private extendr wrappers generated from
`extendr_module!`. After changing the Rust interface, run
`Rscript tools/build-rust.R --document` to regenerate
`R/extendr-wrappers.R` with `src/rust/document.rs`, then run
`devtools::document()` to update the namespace.

1. `R/accelerate.R` captures the argument with `substitute()` before
   forcing it. For a standalone loop or block it prepares a fresh plan
   and invokes the base block primitive with `do.call()` in `parent.frame()`.
   Assignments and the loop index remain there, and `return()` targets the
   enclosing function. A bare loop returns invisible `NULL`.
   A block preserves the value and visibility of its last expression.
   A function keeps its plans across calls. Both paths visit statements
   in braces and conditional branches.
   It passes each candidate loop to `plan()`. Arbitrary call arguments,
   quoted expressions and nested function definitions are left alone.
2. `lib.rs` registers the Rust functions with extendr. `syntax.rs` reads the
   unevaluated R calls using extendr, retaining each symbol and recording
   its role. It parses a whole loop, including nested loops, into expressions
   and statements. When the body needs R, the visitor also considers its
   nested loops for independent compilation.
3. A replacement statement passes the plan and the original R loop to
   `dispatch_loop()`. The loop is a lazy argument in the caller's frame.
   R can byte-compile the fallback with the surrounding function. At each
   invocation `runtime.rs` checks that operators resolve to base R and that
   bindings and objects are usable. Literals and direct references to
   ordinary values can run in one call to the extendr wrapper. If the outer
   sequence needs an expression evaluated, R evaluates it at loop entry
   and Rust checks the bindings again. On fallback, `resolved_prefix()`
   retains the operators already resolved before the input was read.
   Later operands and the loop body use current bindings. Each invocation records which
   delayed arguments were read, so skipped branches can leave arguments
   lazy. Rust calls R 4.6's experimental binding API
   directly for operations that extendr does not expose.
4. `lib.rs` keys the plan cache by R storage types, input access patterns
   and any inlined helper. `jit.rs` emits typed
   Cranelift instructions on the first eligible call. Each plan caches up
   to eight signatures, including signatures rejected by type checking.
   When a new sharing pattern meets a full cache, the runtime can reuse
   a general kernel or replace a shared-input kernel with a general one.
   Bounds and dimensions are checked per invocation. Machine code receives
   pointers valid for that invocation only. The external pointer finalizer
   frees the code. A serialized function can run its original R loops after
   loading. Call `accelerate()` on the original function to build a fresh cache.
5. `jit/sequence.rs` evaluates the sequence bounds once each time a loop
   starts. `seq.int` evaluates arguments in source order. For `seq`, dispatch
   forces the first supplied argument and the default method reads the
   remaining arguments in formal order. With two zero endpoints, the
   default method returns the endpoint without forcing a pending step.
   A zero-based counter tracks the position. The loop variable
   receives a one-based index, a vector element, or a value computed from
   the starting point and stride. Ranges run without allocating an index
   vector. The final binding retains the last value visited, including on
   `break`. An index bounded by a vector length or matrix dimension reuses
   that check when indexing the same dimension. Counted loops check the
   initial position at entry and the next position after each iteration.
   `next` uses the same test and `break` exits immediately.
   `jit/bounds.rs` collects direct subscripts and single whole-number
   offsets for each counter, vector and dimension. It checks the smallest
   and largest positions once per loop entry. For example, the positions
   visited by `seq.int(2L, 8L, by = 4L)` are 2 and 6. Checking positions
   3 through 7 covers `x[i + 1L]`. When control flow can skip accesses,
   the generated code selects a loop with per-access checks if the full
   range fails. Both paths use the same sequence values. The checked
   path keeps nested loops checked to limit code duplication.
   `jit/counted.rs` recognises a stable limit and a single constant step
   at the beginning or end of a `while` or `repeat` body. It tests for
   an empty interval before checking body accesses. A trailing exit test
   in `repeat` guarantees at least one iteration. The compiler calculates
   the last visited position and checks for overflow of integer counters.
   Fractional counters and limits take the general compiled loop. In
   `while (k <= p[j + 1L])`, the limit is read once each time the inner
   loop starts.
6. `jit/integer.rs` widens integer arithmetic to 64 bits before checking
   the R integer range. For an integer subscript such as `rows[k] + 1L`,
   one unsigned comparison of the zero-based position with the destination
   length rejects missing, overflowing and out-of-range indices. A double
   update such as `y[i] <- y[i] + values[k]` shares the checked address
   between the load and store.
   `jit/offsets.rs` reuses a validated position for repeated scalar or
   indirect subscripts on the same straight-line path. Writes to the
   counter or the index vector invalidate that position. Each access sees
   the current contents of the target vector. Branches, joins and new
   iterations require fresh evidence. An explicit integer range test in
   the R code can supply that evidence.
7. `runtime.rs` takes read-only pointers to input buffers. For a writable
   vector or matrix, it checks ownership on each invocation before extendr
   takes a reference. An ordinary unshared local such as `y <- numeric(n)`
   can serve as the output directly when a scan confirms every byte is zero.
   This distinguishes positive and negative floating-point zero. Arguments,
   shared objects, ALTREP objects and buffers with other contents use private
   storage. Loops with callbacks, registered user code or calls requiring
   R condition handling also keep their writes private.
8. A private buffer can skip copying the old contents for a direct,
   unconditional `y[i]` store when the outer sequence covers the vector,
   no elements of `y` are read, and the loop contains no `break` or `next`.
   The runtime checks the length on every call. On success only changed
   bindings are written back, including loop indices and temporaries.
   The loop returns invisible `NULL`.
9. If native execution fails, the runtime zeroes each reused output and
   discards private writes before the original loop runs in R.
   This preserves R's handling of missing values, integer overflow warnings,
   invalid subscripts, negative square roots and zero-trip `for` loops.
   Scalar Rmath calls and supported calls into the stats namespace use
   the condition handling described below.

## Scalar function providers

`src/rust/build.rs` builds the C++ registry into the Rust library.
When accelerate loads, `R/registry.R` calls the private extendr function
`rcpp_providers()`. The single entry point in `src/rust/src/rcpp.cpp`
supplies function addresses and their parameter types to `native_registry.rs`.
Rcpp Sugar stores the numerical function as a template argument.
The registry extracts that address from the expression type at build time
without allocating vectors.
Rcpp's distribution functions call the Rmath library supplied by R.

| Provider | Supported calls |
| --- | --- |
| Rcpp Sugar scalar targets | `abs`, `sqrt`, `floor`, `ceiling`, `exp`, `expm1`, unary `log` and `logb`, `log1p`, `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` |
| Rcpp numerical utilities | `sign`, `trunc`, `round`, `signif` |
| Rmath | `^` via `R_pow`, `sinpi`, `cospi`, `tanpi` via `Rtanpi` |
| Rcpp special functions | `gamma`, `lgamma`, `digamma`, `trigamma`, `psigamma`, `factorial`, `lfactorial`, `beta`, `lbeta`, `choose`, `lchoose`, `besselI`, `besselJ`, `besselK`, `besselY` |
| Rcpp and Rmath distributions | The `d`, `p`, `q`, `r` functions for `norm`, `lnorm`, `unif`, `logis`, `cauchy`, `weibull`, `exp`, `gamma`, `beta`, `chisq`, `f`, `t`, `pois`, `binom`, `nbinom`, `geom`, `hyper`, `wilcox` and `signrank`, plus `ptukey` and `qtukey` |
| Compiler operations | `%%`, `%/%`, `xor`, two-scalar `min` and `max`, `is.na`, `is.nan`, `is.finite`, `is.infinite` |
| R stats exports evaluated from a compiled loop | `pbirthday`, `qbirthday`, `nextn`, `psmirnov`, `qsmirnov` |
| Standard C++ math library | `log2`, `log` and `logb` with a base, `atan2`, `asinh`, `acosh`, `atanh` |

The registry takes argument names and defaults from R. During planning
`functions.rs` matches exact names before positional arguments. It keeps
the source order for eager primitive calls so nested random draws occur
in that order before the results enter their native parameter slots.
`jit/call.rs` uses the registered signature and host calling convention
to emit a direct call through the address. Numeric inputs use doubles
and distribution flags use C integers. For example, `pnorm(x[i])`
uses the pointer to `R::pnorm` and the defaults of `stats::pnorm`.
For beta, chi-squared, F and Student's t, an explicit `ncp` selects the
noncentral target even when its value is zero. Negative binomial calls
select the `prob` or `mu` target. These alternatives give 24 sets of
density, probability and quantile routines under 19 R distribution names.
The planner reorders the Tukey arguments and leaves conflicting parameter
choices to R. Generated code converts exponential and gamma rates to
scales, adds one for factorials and converts Bessel scaling flags to
Rmath's numerical codes.

The compiler preserves the integer result type of `abs` on integer
and logical inputs. Compiled calls use the scalar routine's rounding
and sign of zero. For example, `exp(-x)` can differ from R's vector
approximation `1 - x` for very small `x`. The compiled calculation
continues with the scalar result.

Each invocation checks the current bindings, including unqualified names
from `stats`. Qualified calls use the specified namespace. A NaN result
returns control to R for the original calculation and its warnings.
Some Rmath routines can signal a warning and return a finite value.
For these routines, a condition handler surrounds the whole kernel.
A warning or error discards the private output so the original R code
can signal it once at the correct iteration. Kernels using Wilcoxon or
signed-rank functions release Rmath's scratch storage after execution.

Predicates can examine a missing element before the ordinary arithmetic
checks run. Integer and logical elements use R's missing integer sentinel.
For doubles, `is.na` recognizes all NaNs and `is.nan` uses `R_IsNaN` to
distinguish ordinary NaNs from R's missing-value representation. Scalar
minimum and maximum retain the first value on ties, including signed zeros.

### Single random draws

The count argument must equal one. The generated loop calls `GetRNGstate`
on the first executed draw and `PutRNGstate` after the final successful
guard. Skipped calls leave the seed untouched. A failed numerical guard
discards private output and leaves the original seed for R to reload.
The compiler preserves discrete result types. For noncentral beta, F and
Student's t, it evaluates `shape2`, `df2` or `df` between the two draws,
including any random calls in that argument. Box-Muller and user
generators can keep state outside `.Random.seed` and use R execution.
The conditional search optimization excludes random draws.

### Scalar inputs to R stats exports

`syntax/parse_stats.rs` retains the original stats call, its namespace and the
positions of compiled arguments. `jit/emit_stats.rs` evaluates a fresh copy
of the call for each scalar result. The surrounding arithmetic and loop
control stay compiled. Read-only parameters such as sample sizes and
factors can come from plain numeric vectors. Calls requiring simulation,
mixed calls into R with an open random stream and vector summaries
use the ordinary R path.

### User-written Rcpp and Rust functions

One zero-argument export per library returns a named list of scalar
addresses. Use `accelerate::scalar(&name)` from `inst/include/accelerate.h`
for C++ and `accelerate_scalar!(name, f64)` from `inst/rust/accelerate.rs`
for Rust. Rust functions use the C calling convention. The helpers check
the types of the actual functions. The current user interface supports
one or more double arguments and a double result. See
`?accelerate::native_register` for runnable Rcpp and extendr examples.

Use `native_register(provider, envir = env)` to register all the typed
addresses in a library. An explicit environment supplies all exports.
Without one, each export is resolved first in the caller and then in
the provider's defining environment. Local providers follow the same rule.
Registration validates the full list and associates each address with
its corresponding R export, argument names and defaults. Ordinary Rcpp
and extendr exports also work through their generated R interfaces when
the library supplies no scalar address.

`native_register(test_fun = cpp_fun)` makes the name `test_fun` available to
subsequent calls to `accelerate()`. Session aliases apply to unqualified
call sites in the body and formal defaults. Quoted code, nested function
definitions and ordinary data references retain their bindings. The equivalent local mapping is
`accelerate(f, native = list(test_fun = cpp_fun))`. A local mapping takes
precedence over the session mapping. A single-function provider can also
be the value of a mapping. With a multi-function provider the mapping
name selects one export. For function inputs, free names are bound in a
private environment whose parent is the original enclosing environment.
For standalone code, the mapped function is embedded directly at its call
sites. The compiler matches the function to its registry entry by identity.
R callbacks and fallback see the same export, and the caller's variable
of the same name stays untouched.

Use `native_unregister("test_fun")` to remove an alias. For a provider,
pass one or more export names. A bare name removes its qualified entries
as well. A qualified name removes only that package entry.
`native_unregister()` clears all user registrations.
Each change rebuilds the session lookup table from the built-ins and
remaining registrations. Existing accelerated functions retain their plans.
Unregistering leaves the provider library loaded. When the last reference
to a plan is gone, its finalizer can release the generated machine code.

For `f(x, fun)`, `accelerate(f, native = list(fun = cpp_fun))` sets the
default for `fun`. An explicit function argument takes precedence.
At loop entry, `native_matches()` checks the actual function identities
without evaluating arbitrary argument expressions. Each observed
combination of registered scalar functions gets a separate plan and
kernel cache. Only executed calls mark a function promise as read.
Unmatched functions retain R evaluation.

The provider must associate the right address with each R function.
The scalar and provider must belong to the same library. Registered code
must be deterministic, free of side effects and safe to replay. It must
avoid R API calls, exceptions and panics. The compiled loop supplies only
scalar values. The runtime verifies the R closure and checks that both
the provider and export symbols are live before entering cached code.
Replacing a registered function or unloading its library selects R
evaluation. After rebuilding a library, register it and accelerate the
original function again.

## Scalar, vector and matrix functions

`syntax/scalar.rs` records the parameters, assignments, branches and result
of a loop-free numerical function. Scalar calls and helpers inlined into
explicit loops use the full scalar program. A final conditional requires
values from both branches. Free variables, random draws and observable
effects keep R evaluation.

For a function with assignments, `R/accelerate.R` also prepares a version
with a separate plan for each eligible expression. When an input is a
vector or matrix, `runtime/buffers.rs` selects this version before running
any numerical code. R evaluates the statements in the function's frame
and binds each intermediate result. For example, `p <- pnorm(x)` followed
by `sqrt(x) * p + exp(-x)` makes two passes and stores `p` as an R vector
or matrix. The single expression `sqrt(x) * pnorm(x) + exp(-x)` makes one
pass. Each plan caches its own code. A failed numerical check retries
only the affected expression.

### Choosing a traversal

1. `runtime/buffers.rs` inspects plain logical, integer and double inputs.
   A length-one vector is a scalar. A matrix retains both dimensions even
   at size 1 by 1. Direct values can be inspected without forcing promises.
   `runtime/arguments.rs` identifies plain input constructors needed before
   the first operation. R forces earlier operands before running a constructor
   that could signal a warning. After each read the dispatcher rechecks
   bindings. Arbitrary argument expressions keep their original evaluation
   context.
2. `shape.rs` defines scalar, vector and matrix shapes. `shape/infer.rs`
   checks the operands and result of one expression at a time. Element-wise
   operators accept scalars, conforming matrices and exact vector recycling. A matrix and
   vector combine in column-major order. Numerical library calls check
   their argument shapes separately and require scalar option flags.
   A branch condition must be scalar and both paths must agree on shapes.
3. The inferred layout specifies how to read each argument. A scalar is
   reused, a full input is read linearly, a recycled input uses a wrapping
   counter, and a dimension query alone needs no data pointer. Only the
   access modes enter the cache alongside storage types. The invocation
   supplies lengths, dimensions and borrowed input addresses on every call.
   When two arguments reference the same R object with the same access
   mode, the later argument uses the earlier argument's loaded value.
   Each argument retains its own local variable. Scalar and SIMD iterations
   share reads this way, including a single cursor for a recycled input.
   The runtime checks object identity on each call and caches only the
   relationship between argument slots.
4. `jit/map.rs` generates a loop for one expression. At compile time, the
   scalar emitter generates the element calculation and determines its
   storage type. The runtime allocates one private R result with the inferred
   dimensions. A failed guard discards it and R evaluates the original code.
   Empty output can skip the body only when doing so preserves evaluation
   of scalar expressions.

A new element-wise operation uses the scalar emitter and declares any
special shape rules in `shape/infer.rs`. New traversal modes belong in
`shape.rs` and `jit/map.rs`. R evaluates reductions, matrix products,
partial recycling, incompatible dimensions, names and class dispatch.

### SIMD vectorisation

On x86-64 and ARM64, `jit/simd.rs` generates one packed loop for
element-wise expressions and independent iterations of explicit loops.
Both use the same scalar arithmetic emitter with Cranelift `f64x2` values.
Eligible expressions use doubles, unary signs, addition, subtraction,
multiplication, division and local assignments. A base R power with a
literal exponent of two multiplies the evaluated base by itself.

The compiler checks how each input and output is accessed before it
generates the packed loop.

- For vector and matrix expressions, `jit/map.rs` uses the shape plan.
  Linear inputs have the output length. Repeated arguments can share a
  load, and scalar arguments and constants broadcast to both lanes.
- For indexed `for` loops and counted `while` and `repeat` loops,
  `jit/dependence.rs` checks that iterations are independent. Each array
  uses one fixed offset from the counter, optionally within a column
  selected by an enclosing loop. The bounds proof covers the whole range.
  A scalar must be invariant or assigned before its first use in each
  iteration. A same-index update such as `y[i] <- y[i] + x[i]` can use
  pairs. A recurrence such as `y[i] <- y[i - 1L] + x[i]` stays sequential.

The shared loop processes adjacent pairs in either direction. Each pair
loads its inputs, evaluates assignments in source order and writes each
output once. The last logical iteration supplies the final local variables.
An odd final element runs through the original scalar loop. Integer and
logical inputs, non-unit strides, recycling, branches and general function
calls keep their scalar traversal.

Each assignment contributes to a two-lane validity mask. A missing or NaN
result in either lane causes the runtime to discard or restore all outputs
and retry in R. The internal `simd_elements` counter accumulates iterations
processed in pairs across successful calls, including nested loops.

### Partial compilation

When a function needs R for part of its body, `R/partial.R` looks for
numerical expressions in local assignments, conditions, branches, returns
and result expressions. The existing loop visitor owns loop bodies.
Each compiled region uses the scalar parser, shape inference and JIT
with its own inputs and cache. R evaluates the surrounding statements in
the original frame.

Each supported expression is compiled in the position where it appears.
R performs the assignment and stores the resulting value in the caller's
frame. A later statement sees the same binding, including when a helper
inspects its caller. For example, in this block R evaluates the matrix
product once, the first compiled expression performs the subtraction,
and the second squares the stored residual. R evaluates `sum()`.

```r
residual <- y - x %*% beta
squared <- residual * residual
sum(squared)
```

A compact expression such as `(y - x %*% beta)^2` uses one compiled
traversal of the operands supplied by R. Saved values occupy the first
parameter slots. Other inputs and operator bindings come from the original
frame. If a shape or numerical guard fails, R evaluates the arithmetic
on the saved values with the originally resolved primitives.

For `((y - fit$fitted.values) * weight + y) / weight`, the dispatcher
reads `y` and evaluates the field access once in R. The compiler reads
`weight` and the later reference to `y` from the caller. One traversal
writes the final result. A later arithmetic operand such as `y + weight`
can also use the same traversal. An intervening call with possible effects
keeps its original evaluation point.

In `weight * (y - f(x))`, R reads `weight` before resolving the subtraction.
The planner saves this leading value when a binding check proves the read
cannot run user code. Active bindings and effectful promises keep the
original expression. A retry uses the resolved outer primitives and looks
up operators inside later operands at their original evaluation points.

On successful execution, `runtime/buffers.rs` commits the reads of
direct argument promises before the next statement can change their
sources. R controls conditional reads in `if`, `&&` and `||` so skipped
arguments remain lazy.

The visitor can enter arguments of eager base primitives such as `sum`.
`base_visible()` checks bindings before any argument evaluation so a mask
receives the original expression. Ordinary closures, special forms and
quoted arguments retain their original syntax. Pure matrix formulas
remain unchanged. Internal `loop_stats()` reports each compiled region
separately, including regions embedded in operands.

### Scalar inlining in explicit loops

The R wrapper keeps the original expression for fallback. A loop with one
positional helper call site can recognize the accelerated closure by the
embedded scalar dispatcher and plan. The compiler checks formal names,
lexical bindings and delayed inputs on every invocation. It then emits
the scalar body into the loop with separate local variables and a shared
numerical fallback. The loop cache keys include the helper plan identity,
so passing a different function can select a different kernel. The
`inlined` counter records executed scalar calls in successful native runs.

## Loops that call R

For `seq_along(x)` and `seq_len(n)`, a numerical loop can call an
ordinary R helper with positional double arguments. For example,
`s <- step(s, x[i], z[i])` can feed a later `y[i] <- s` in the same
iteration. Cranelift handles the indices, state and surrounding work.
R evaluates the original closure on the calling thread each time its call
site is reached. Each invocation owns a private R call with fresh scalar
arguments. The `iterations` counter counts completed loop iterations and
`direct` counts direct helper calls, including calls inside branches.

`R/callback.R` requests a plan for a single helper call site. At loop
entry, `closure.rs` resolves the current closure and checks its arguments,
bindings, local assignments, branches and scalar result. It permits
arithmetic, comparisons and supported deterministic scalar calls.
`jit/helper.rs` emits the call to R or inlines a compiled helper.
The helper can return a double or logical result. Arguments that could force
a delayed input require an unconditional read. A changed helper is checked
again even when an existing kernel matches the result type.

When the helper can observe its caller, use nonlocal data, change bindings
or perform other observable work, R executes the original loop as a unit.
R byte-compiles the surrounding function, preserving promises, updates,
control transfers and the order of side effects. Only verified pure
computations can be discarded and retried on a numerical guard failure
or condition.

`R/guard.R` recognizes a single conditional body or a leading conditional
`next` in a `seq_along(x)` loop. R evaluates the sequence once and the
first iteration in the original frame. A separate numerical loop searches
from the next position until the first matching index or the final index.
The search never calls the user's function. R evaluates the original body
at that index, so the next search can see input changes made by the call.
Standalone plans hold the search cursor directly. A reusable function
uses a temporary hidden cursor binding per invocation with a name absent
from the function's source. Code that inspects all local bindings can see it.

A failed search resumes R bytecode at the first unprocessed position.
When a search skips fewer than 256 positions, R finishes the remaining
sequence starting with the match. This dispatch heuristic avoids paying
the search cost repeatedly for frequent calls. The iteration count and
number of R calls are unrestricted.

## Coverage and limits

- Sequences include `seq_along(x)`, `seq_len(n)`, direct iteration over a
  plain vector, ascending and descending integer ranges `a:b`, and
  `seq(from, to, by)` or `seq.int(from, to, by)`. The step is optional.
  The compiler accepts positional arguments and the exact names `from`,
  `to` and `by`. It computes stepped values from the position to avoid
  accumulated rounding error. R handles cases where the sequence's type
  or rounding depends on runtime details, including some `seq.int` steps.
  Direct iteration over a vector modified by the loop uses R to preserve
  the original sequence. Control flow includes `while`, `repeat`, nested loops, statement
  `if` and `else`, `break` and `next`.
- Scalars and plain vectors use logical, integer or double storage. Matrices
  can carry a two-element dimension attribute. Element access uses one-based
  integral subscripts and R's column-major layout. The compiler supports
  local assignments, arithmetic with `+`, `-`, `*`, `/`, `^`, `%%`, `%/%`, comparisons,
  `!`, `&`, `|`, `&&`, `||`, `xor`, `length`, `nrow` and `ncol`. The scalar
  function table lists the supported calls inside numerical expressions.
- Class dispatch, names, active or locked bindings,
  nonlocal state, type-changing assignments and general delayed expressions
  can select R execution. Body inspection and call-stack introspection may
  observe the transformation. Keep an original function for those uses.
- The syntax limits are 512 nodes, 64 variables and depth 64 per plan.
  Native loops have no cumulative iteration budget. All loop headers in
  a kernel share a counter. Every 65,536 visits, a generated helper saves
  the live registers and calls R's interrupt check under `R_tryCatch`.
  An interrupt or time limit exits the kernel, restores reused buffers
  and signals the condition in R without replaying the loop.

### Subscript checks by loop form

The compiler checks each input shape on every invocation. Row, column and
linear bounds are independent, even for matrices of equal total length.

| Loop or access | Where the compiler checks the bound |
| --- | --- |
| `seq_along(x)`, `seq_len(n)`, `a:b`, `seq(a, b)`, `seq.int(a, b)` | At entry for direct subscripts, including `x[i]`, `x[i - 1L]`, `x[1 + i]` and `m[i, j + 1L]`. A sequence over the same dimension already establishes the unshifted bound. |
| Explicit `by` in `seq` or `seq.int` | At entry for ascending and descending whole-number steps with integral endpoints in R's integer range. Fractional sequences use individual subscript checks. |
| `while (i <= end)` or `while (i > end)` | At entry for a whole-number counter with a stable limit and one matching leading or trailing step such as `i <- i + 2L`. The compiler accounts for the position of the step relative to `break` and `next`. |
| `repeat` with a leading or trailing `if (condition) break` | At entry for the same counted patterns with a matching exit comparison. An equality exit requires a reachable unit step. Extra transfers before a trailing exit test use the general loop. |
| Nested loops | Each eligible counter establishes its own bounds. Outer counters can also cover inner sequences such as `start[j]:end[j]` and accesses in the inner body. |
| Branches, short-circuit conditions, `break` and `next` | At entry when the entire range fits. Otherwise the checked path validates only positions actually reached. |
| `for (v in x)`, changing limits and data-dependent loops | The sequence supplies a valid position in `x`. For `y[v]`, an integer test such as `v >= 1L && v <= length(y)` can establish the bound. Otherwise the first access checks it. |
| `y[rows[i]]` | The range of `i` can cover `rows[i]`. The row value needs a destination check. Repeated uses on the same path share it until the selector or its source changes. |
| Other computed subscripts | At the access. An invalid position returns control to R to preserve indexing, warnings and errors. |

## Validation

`.github/workflows/R-CMD-check.yaml` runs on pushes, pull requests and manual
dispatches. Each configuration builds the package, runs `R CMD check` with
`--as-cran --no-manual`, fails on warnings or errors and retains the check
logs. The workflow has read-only repository access.

| Group | Platforms | Toolchains |
| --- | --- | --- |
| Release and development | Ubuntu, Windows, macOS 15 and 26 on Intel and Apple Silicon | R release and R-devel with stable Rust |
| Minimum dependencies | Ubuntu 22.04 and 24.04, Windows, macOS 15 on Intel and Apple Silicon | R 4.6.0 with Rcpp 1.1.1-1.1 and Rust and Cargo 1.97.0 |
| Linux compilers | Debian and Fedora R-hub containers | R-devel with both GCC and Clang, plus stable Rust |

`tools/ci/prepare-build.R` checks toolchain versions against `DESCRIPTION`
and `Cargo.toml`. It checks for the bundled sources and keeps Cargo
output outside the check artifacts. The Ubuntu release job also runs
Rust formatting, Clippy and Cargo tests with the bundled sources.
`Rscript tools/build-rust.R --test-provider` builds an independent extendr
library against the installed macro and checks registration, native calls,
fallback and library unloading. Linux compiler jobs select matching C and
C++ drivers for R, the Rcpp bridge and Cargo's linker.

`tests/loops.R` checks native runs, type-specialized cache reuse, a cached
100-million-iteration loop, nested loops, output reuse, shared bindings
and mixed R functions.
`tests/indices.R` compares stepped and shifted subscripts, matrix dimensions,
counted loops, changing limits and indirect index updates against R. It
checks native completion, cache reuse and retries on invalid positions.
`tests/loop-simd.R` checks paired execution, final indices and locals,
nested matrix columns, dependencies, aliased inputs and failed guards.
`tests/standalone.R` checks direct execution, caller assignments, return
visibility, control flow, fallback and callback errors.
`tests/math-stats.R` compares each scalar provider with R, checks the
execution path, and exercises named arguments, masking and warnings.
`tests/random.R` compares values, storage types, warnings, saved seeds and
subsequent draws for compiled execution, skipped draws and retries.
`tests/interrupts.R` checks that time limits stop native loops, preserve
the saved seed and leave cached kernels available for the next invocation.
`tests/native.R` compiles Rcpp exports and checks session and local
mappings in loops and functions, argument defaults, switching functions
between calls, lazy evaluation, replacement and library unloading.
`tests/scalars.R` checks standalone scalar results, inlining across loop
forms, cache selection, lexical scope and fallback.
`tests/shapes.R` compares scalar, vector and matrix results with R and
checks separate assignments, compact expressions, SIMD counts, odd lengths,
shared and distinct inputs, cache reuse, recycling, lazy inputs and conditions.
`tests/partial.R` checks native execution counts for individual expressions
in mixed R code, intermediate bindings, nested expressions, evaluation
order, masked calls and retries after observable operations.
`tests/callbacks.R` checks argument evaluation, call order, changes to
bindings, recursion and resumption after a numerical guard fails.
`tests/fallback.R` checks values, warnings, errors, side effects and
restoration of multiple outputs after a failed guard. Internal statistics distinguish a completed native
loop from a successful fallback. Rust formatting and lint checks run in
`src/rust` with `cargo fmt --check` and
`cargo clippy --release --locked -- -D warnings`.

Run `Rscript --vanilla tools/benchmark-loops.R` from the package root for
the scalar comparison. An optional argument sets the input length, which
defaults to one million. The script times square roots, `z * pnorm(z)`
and a recurrence that feeds the last result into the next input. It checks
each output against an inline R loop and verifies the execution path using
the loop counters. Each `system.time()` includes the first invocation and
the corresponding `compiler::cmpfun()` or `accelerate()` setup for loops.
Rcpp compilation and registration are timed separately.

Run `Rscript --vanilla tools/benchmark-sequential.R` to compare eight
examples with one million inputs each. The `Fast_R` column calls the ordinary
R closure. The `Fast_scalar` column includes compilation of that closure
with `accelerate()`. The scripts check for one direct or inlined call
per input and verify equality against the R result. For a single case, supply the size
and case name, for example `10000000 cooldown`.

Run `Rscript --vanilla tools/benchmark.R` from this directory after installing
the package. It measures the threshold example with one million integer-valued
doubles. The vectorized cumulative-difference calculation is exact for this
input. The script checks every result against base R, times compilation and
the first accelerate invocation separately, then reports medians across eleven
warm calls. The optional comparisons use quickr with a Fortran toolchain and
a handwritten Rust library built in a temporary directory. The latter includes
R's `.C` copying costs. Rprofmem measures R allocations, including the private
output copy, and excludes native compiler allocations and executable pages.

### Local measurement

One run on Apple Silicon with R 4.6.1, R JIT level 3 and quickr 0.3.0
produced the following results. The first accelerate call took 18.50 ms,
including 0.72 ms for native compilation. The results were identical for
all five implementations on the benchmark input.

| Implementation | Median warm call (ms) | R allocation (MiB) |
| --- | ---: | ---: |
| Base R loop | 75.87 | 7.63 |
| accelerate | 9.09 | 15.26 |
| Vectorized R | 12.71 | 41.96 |
| quickr | 4.52 | 7.63 |
| Handwritten Rust via `.C` | 3.67 | 22.89 |

For a separate scalar sum over `set.seed(123)` followed by `x <- runif(1e8)`,
the base R loop took 2.779 seconds. After a warm-up on the first million
elements, three calls to the accelerated function took 0.093, 0.094 and
0.093 seconds. Each result was identical to R's. The calls reused one
compiled kernel and recorded zero retries.

The speed and allocation trade-offs depend on loop structure, input size,
storage types and the frequency of fallback.
