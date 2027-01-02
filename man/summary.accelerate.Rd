\name{summary.accelerate}
\alias{summary.accelerate}
\alias{print.summary.accelerate}
\title{Inspect planned acceleration of a function}
\usage{
\method{summary}{accelerate}(object, ...)

\method{print}{summary.accelerate}(x, ...)
}
\arguments{
  \item{object}{An ordinary R closure returned by \code{\link{accelerate}()}.}
  \item{x}{A summary returned by this method.}
  \item{...}{Additional arguments, ignored.}
}
\description{
Shows which parts of the function body have a native plan and which
parts R evaluates. You can inspect the plan before the first call.
Inspection does not run the function or compile machine code.
}
\details{
\describe{
  \item{Fully accelerated}{Native plans cover the entire body.}
  \item{Partially accelerated}{Native plans cover part of the body.
  R handles the remaining work, which can include setup, assignments,
  control flow or returning the result.}
  \item{R fallback}{The body has no available native plan.}
}
A \code{Native} label marks an expression or loop that the compiler can
translate to machine code when the inputs and function bindings permit.
When only the arithmetic on an export's result has a native plan, a
note identifies that arithmetic and the inputs appear below it.
An \code{R} label marks work evaluated by R.
For example, if a progress message keeps an outer loop in R, an inner
numerical loop can still have a native plan.

Coverage describes the plan created by \code{accelerate()}. The actual
path can vary between calls. For example, names on a vector can cause
R to evaluate an expression with a native plan. A registered function
argument can select a loop plan at call time. The summary checks
registered defaults supplied through \code{native} or session aliases.
The summary is independent
of previous calls and of the \code{accelerate.showPlan} display option.
}
\value{
A \code{summary.accelerate} list with two components.
\item{coverage}{One of \code{"full"}, \code{"partial"} or \code{"fallback"}.}
\item{parts}{A data frame with the planned evaluator (\code{plan}),
source text (\code{code}), any additional explanation (\code{note})
and indentation level (\code{depth}). Blocks used as assignment or return
values retain their braces. A closing delimiter has an empty \code{plan}
and does not affect coverage.}
The print method returns this list invisibly.
}
\examples{
f <- function(x) {
    y <- rev(x)
    y * 2
}
f_fast <- accelerate(f)
summary(f_fast)
f_fast(1:3)

summary(accelerate(function(x) x * x))
summary(accelerate(function(x) sum(x)))
}
