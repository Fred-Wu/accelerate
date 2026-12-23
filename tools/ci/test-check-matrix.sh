#!/usr/bin/env bash
set -euo pipefail

# Exercise the release rollover without relying on live R-hub data.
plan() {
  jq -ec --arg description "Depends: R (>= $1)" -f tools/ci/check-matrix.jq
}

versions='[
  {"type":"release","semver":"4.5.3"},
  {"type":"release","semver":"4.6.2"},
  {"type":"release","semver":"4.6.0"},
  {"name":"next","version":"4.6.2"},
  {"name":"devel","version":"4.7.0"}
]'
current=$(plan 4.6.0 <<< "$versions")
jq -e '
  (.include | group_by(.r) | map({key: .[0].r, value: (map(.os) | sort)}) | from_entries) ==
  {"devel": ["windows-latest"], "patched": ["ubuntu-latest"],
   "release": ["macos-15", "macos-15-intel", "ubuntu-latest", "windows-latest"]}
' <<< "$current" >/dev/null

rollover=$(jq '.[3].version = "4.7.0" | .[4].version = "4.8.0" |
  . + [{"type":"release","semver":"4.7.0"}]' <<< "$versions")
plan 4.6 <<< "$rollover" | jq -e --argjson current "$current" '
  (.include | map(select(.r != "oldrel-1"))) == $current.include and
  (.include | map(select(.r == "oldrel-1").os) | sort) ==
    ["macos-15", "macos-15-intel", "windows-latest"]
' >/dev/null

plan 4.6.3 <<< "$versions" | jq -e '.include == [{os:"windows-latest", r:"devel"}]' >/dev/null
if plan 4.8.0 <<< "$versions" >/dev/null 2>&1; then
  echo "Expected failure when no R version meets the minimum" >&2
  exit 1
fi
