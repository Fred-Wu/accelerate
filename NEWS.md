# accelerate 0.0.13

* When an `if` condition inside a numerical loop depends only on a fixed flag or matrix dimension, the compiler can select the branch once per call. The same compiled function can take a different branch on the next call.
* More rectangular and triangular matrix loops can reuse blocks of input data across calculations. This includes loops with shifted subscripts, scaled inputs and multiple sums, as well as counted `while` and `repeat` loops. The compiler checks bounds and dependencies before changing the order of execution.
* Adjacent element-wise loops can share a pass even when they write to different outputs. Simple tests and calculations on individual cells can stay in R to avoid the cost of a separate compiled call.
* Long packed matrix calculations check for interrupts between batches. An interrupted call discards partial results and leaves the compiled function available for reuse.

# accelerate 0.0.5

* The compiler can unroll short matrix updates and independent loops over pairs of doubles. It estimates the work and register use of the loop body before choosing one, two or four copies. The SIMD width stays at 128 bits and each output keeps its original arithmetic order.
* The least-squares benchmark now applies Householder QR directly to the design matrix and checks the coefficients against `stats::lm.fit()`.

# accelerate 0.0.4

* Repeated updates such as `a[i, j] <- a[i, j] + x[i, k] * y[j, k]` can now keep several output cells in registers across passes. The compiler specialises the loop for up to four rows and 16 columns, including the `y[k, j]` layout. Each cell retains the original order of multiplication and addition.
* A cached function checks dimensions on every call. It can reuse the same compiled code when the shape or number of passes changes.

# accelerate 0.0.1

This first release introduces `accelerate()`, a just-in-time compiler for numerical loops and element-wise calculations on vectors and matrices in R.
