{ runCommand, lib, jq, package, toolkit, expectedVersion ? null }:

runCommand "seppia-smoke-cuda-${toolkit}" {
  nativeBuildInputs = [ jq ];
} ''
  export HOME="$TMPDIR/home"
  export XDG_CACHE_HOME="$HOME/.cache"
  export CUDA_VISIBLE_DEVICES=""
  mkdir -p "$HOME"
  ${lib.getExe package} --version > version.txt
  cat version.txt
  ${lib.optionalString (expectedVersion != null) ''
    grep -Fx ${lib.escapeShellArg "seppia v${expectedVersion}"} version.txt
  '' }
  ${lib.getExe package} --help > help.txt
  grep -qi 'usage:' help.txt
  rc=0
  ${lib.getExe package} doctor --json > doctor.json || rc=$?
  # A missing GPU is expected in a Nix build sandbox.
  test "$rc" -eq 0 || test "$rc" -eq 1
  jq -e --arg toolkit ${lib.escapeShellArg toolkit} \
    '.build.cuda_toolkit == $toolkit
     and .build.l2_hints == ($toolkit == "13.4")
     and .history.opencode.sqlite == true' doctor.json
  mkdir -p "$out"
  cp version.txt help.txt doctor.json "$out/"
''
