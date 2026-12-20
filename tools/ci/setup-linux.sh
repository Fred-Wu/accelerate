#!/usr/bin/env bash
set -euo pipefail

case "$CI_COMPILER" in
  gcc|clang) ;;
  *) echo "Unsupported compiler $CI_COMPILER" >&2; exit 1 ;;
esac

cat /etc/os-release
if command -v apt-get >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y gcc g++ gfortran make perl xz-utils curl ca-certificates pkg-config \
    libcurl4-openssl-dev libssl-dev libxml2-dev libgit2-dev zlib1g-dev
elif command -v dnf >/dev/null; then
  dnf install -y gcc gcc-c++ gcc-gfortran clang make perl xz ca-certificates \
    pkgconf-pkg-config libcurl-devel openssl-devel libxml2-devel libgit2-devel zlib-devel
  command -v curl >/dev/null || dnf install -y curl
else
  echo 'Expected a Debian or Fedora container.' >&2
  exit 1
fi

# The Debian R-hub image ships versioned LLVM executables.
cc=$CI_COMPILER
if [[ $cc == clang ]] && command -v clang-23 >/dev/null; then
  cc=clang-23
fi
"$cc" --version
mkdir -p "$R_LIBS_USER"
printf 'CC = %s\nCFLAGS = -O3 -Wall -pedantic\n' "$cc" > "$R_MAKEVARS_USER"
configured_cc=$(R CMD config CC)
echo "R compiler $configured_cc"
[[ $configured_cc == "$cc" ]]
# Use the selected compiler driver when Cargo links the package library.
if [[ -n ${GITHUB_ENV:-} ]]; then
  printf 'CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=%s\n' "$cc" >> "$GITHUB_ENV"
fi
