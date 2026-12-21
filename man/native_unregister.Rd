\name{native_unregister}
\alias{native_unregister}
\title{Remove session registrations for Rcpp and Rust functions}
\usage{
native_unregister(...)
}
\arguments{
  \item{...}{Character strings or vectors of registered names. Omit all
  arguments to clear all user registrations in the current R session.}
}
\description{
Remove mappings created by \code{\link{native_register}} from future
calls to \code{\link{accelerate}}. Supply the alias used in a named mapping
or the individual export names supplied by a scalar provider.
}
\details{
A bare export name also removes all package-qualified entries for that
name. Use \code{"pkg::fun"} to remove only that qualified entry.
Other aliases remain available under their own names. Removing an
override restores the built-in operation. Unknown names are ignored.

Existing accelerated functions retain their bindings and compiled code.
The provider's shared library stays loaded. R can reclaim generated code
after the last reference to its compiled plan is gone. R's byte-code cache
can retain a reference, so garbage collection may release the plan later.
Local mappings passed through \code{native =} require no session cleanup.
}
\value{Invisible \code{NULL}.}
\examples{
\dontrun{
# With the Rcpp and Rust providers from the native_register examples
native_register(cpp_functions)
native_register(rust_functions)
native_register(step = cpp_step)
native_unregister("step")
native_unregister("cpp_step", "rust_step")
}

# Clear all user registrations for the current session.
\dontrun{
native_unregister()
}
}
