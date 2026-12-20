# accelerate 0.0.1

Initial development version (unreleased).

* `accelerate()` compiles numerical loops and scalar R functions to machine
  code using Rust, extendr and Cranelift. Compiled functions reuse code
  across calls with compatible input types.
* Run a standalone `for` loop at the R console or compile a function with
  `for`, `while` and `repeat` loops, including nested loops, conditional
  branches, `break` and `next`.
* Compile a scalar R helper with `accelerate(step)` and pass it to a
  compiled loop. Eligible loops include the helper's arithmetic, local
  assignments and branches directly in the generated code.
* Use scalar math and distribution functions, arithmetic, comparisons,
  logical operations and indexed reads and writes on plain logical,
  integer and double vectors and matrices.
* Use `native_register()` or the `native` argument to supply Rcpp and
  extendr exports. Typed providers support direct calls from compiled loops.
* Ordinary R functions remain available in loops. R evaluates unsupported
  operations and handles inputs that require R semantics.
