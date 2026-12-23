# R-hub publishes releases plus the two moving builds used by setup-r.
# Keep only the newest patch in each major.minor series.
def version:
  if test("^[0-9]+[.][0-9]+([.][0-9]+)?$") then
    (split(".") | map(tonumber) + [0])[:3]
  else error("Invalid R version: \(.)") end;

def build($name):
  (map(select(.name == $name)) | first | .version // error("Missing R-\($name)")) | version;

($description | (capture("(?:^|\\n)Depends:\\s+R\\s*\\(>=\\s*(?<min>[0-9.]+)\\)").min
  // error("Expected a minimum R version in Depends")) | version) as $minimum |
(map(select(.type == "release") | .semver | version) | group_by(.[:2]) | map(max)) as $series |
if ($series | length) < 2 then error("Missing R release history")
elif build("devel") < $minimum then error("R-devel is below the package minimum")
else
  # The four Linux R-devel compiler jobs use their own container matrix.
  ["windows-latest", "macos-15-intel", "macos-15"] as $desktop |
  {include: [
    {os: "windows-latest", r: "devel"},
    (select(build("next") >= $minimum) | {os: "ubuntu-latest", r: "patched"}),
    (select($series[-1] >= $minimum) | {os: (["ubuntu-latest"] + $desktop)[], r: "release"}),
    (select($series[-2] >= $minimum) | {os: $desktop[], r: "oldrel-1"})
  ]}
end
