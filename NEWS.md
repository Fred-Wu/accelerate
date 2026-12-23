# accelerate 0.0.5

* The compiler can unroll short matrix updates and independent loops over pairs of doubles. It estimates the work and register use of the loop body before choosing one, two or four copies. The SIMD width stays at 128 bits and each output keeps its original arithmetic order.
* The least-squares benchmark now applies Householder QR directly to the design matrix and checks the coefficients against `stats::lm.fit()`.

# accelerate 0.0.4

* Repeated updates such as `a[i, j] <- a[i, j] + x[i, k] * y[j, k]` can now keep several output cells in registers across passes. The compiler specialises the loop for up to four rows and 16 columns, including the `y[k, j]` layout. Each cell retains the original order of multiplication and addition.
* A cached function checks dimensions on every call. It can reuse the same compiled code when the shape or number of passes changes.

# accelerate 0.0.1

This first release introduces `accelerate()`, a just-in-time compiler for numerical loops and element-wise calculations on vectors and matrices in R.
