{ pkgs, flakeRef }:

let
  mockCurl = pkgs.writeShellScriptBin "curl" ''
    set -euo pipefail
    printf 'curl %s\n' "$*" >> "$TEST_LOG"
    output=
    while (( $# )); do
      if [[ $1 == --output ]]; then output=$2; shift; fi
      shift
    done
    [[ -n $output ]]
    if [[ ''${TEST_BLOCK_CURL:-0} == 1 ]]; then
      touch "$TEST_LOG.started"
      while [[ ! -e $TEST_LOG.release ]]; do sleep 0.05; done
    fi
    if [[ ''${TEST_CURL_FAIL:-0} == 1 ]]; then
      printf 'fix' > "$output"
      exit 1
    elif [[ ''${TEST_CORRUPT:-0} == 1 ]]; then
      printf 'corrupt\n' > "$output"
    elif [[ -f $output && $(cat "$output") == fix ]]; then
      printf 'ture\n' >> "$output"
    else
      printf 'fixture\n' > "$output"
    fi
  '';
  mockNix = pkgs.writeShellScriptBin "nix" ''
    printf 'nix %s\n' "$*" >> "$TEST_LOG"
  '';
  mockGpu = pkgs.writeShellScriptBin "nvidia-smi" ''
    printf 'nvidia-smi\n' >> "$TEST_LOG"
    printf '%s\n' "''${TEST_DRIVER:-595.112.07}"
  '';
  fixtureHash = builtins.hashString "sha256" "fixture\n";
  launcher = import ./atomic-chat-muse-glimmer.nix {
    inherit pkgs flakeRef;
    curl = mockCurl;
    hashes = { Q3_K_M = fixtureHash; Q4_K_M = fixtureHash; Q5_K_M = fixtureHash; };
  };
in pkgs.runCommand "atomic-chat-muse-glimmer-test" {
  nativeBuildInputs = [ mockNix mockGpu pkgs.util-linux ];
} ''
  set -euo pipefail
  export HOME="$TMPDIR/home" XDG_DATA_HOME="$TMPDIR/data"
  export TEST_LOG="$TMPDIR/calls"
  mkdir -p "$HOME"
  : > "$TEST_LOG"
  app=${pkgs.lib.getExe launcher}
  model_dir="$XDG_DATA_HOME/seppia/models/muse-glimmer-uncensored"
  q4="$model_dir/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
  q3="$model_dir/Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M.gguf"
  q5="$model_dir/Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf"

  "$app" --help | grep -F -- '--ctx'
  for arg in '--quant invalid' '--ctx nope' '--ctx 1' '--port 65536' '--device -1' '--cuda wrong' '--unknown'; do
    # Intentionally split a two-word argument fixture.
    if "$app" $arg; then exit 1; fi
  done
  if "$app" --ctx; then exit 1; fi
  test ! -s "$TEST_LOG"

  "$app"
  test "$(cat "$q4")" = fixture
  grep -F -- ${pkgs.lib.escapeShellArg "${flakeRef}#seppia-bin-cu134 -- doctor --device 0"} "$TEST_LOG"
  grep -F -- "serve $q4 --device 0 --ctx auto:32768 --quant kv=int8 --vision off --drafter none --max-batch 1 --host 127.0.0.1 --port 8003" "$TEST_LOG"
  grep -F -- 'resolve/e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf' "$TEST_LOG"
  : > "$TEST_LOG"
  "$app" --ctx auto:131072
  if grep '^curl ' "$TEST_LOG"; then exit 1; fi
  grep -F -- '--ctx auto:131072' "$TEST_LOG"

  : > "$TEST_LOG"
  TEST_DRIVER=570.124.06 "$app" --quant Q3_K_M --ctx 8192 --device 1 --port 18080
  test "$(cat "$q3")" = fixture
  grep -F -- ${pkgs.lib.escapeShellArg "${flakeRef}#seppia-bin-cu128 -- doctor --device 1"} "$TEST_LOG"
  grep -F -- "serve $q3 --device 1 --ctx 8192" "$TEST_LOG"
  grep -F -- '--port 18080' "$TEST_LOG"

  : > "$TEST_LOG"
  if TEST_DRIVER=550.1 "$app"; then exit 1; fi
  if TEST_DRIVER=570.124 "$app" --cuda cu134; then exit 1; fi
  if grep -E '^(curl|nix) ' "$TEST_LOG"; then exit 1; fi
  "$app" --cuda cu128
  grep -F -- '#seppia-bin-cu128 -- doctor' "$TEST_LOG"

  : > "$TEST_LOG"
  if TEST_CURL_FAIL=1 "$app" --quant Q5_K_M; then exit 1; fi
  test ! -e "$q5"
  test "$(cat "$q5.part")" = fix
  if grep -F ' -- serve ' "$TEST_LOG"; then exit 1; fi
  "$app" --quant Q5_K_M
  grep -F -- '--continue-at -' "$TEST_LOG"
  test "$(cat "$q5")" = fixture

  : > "$TEST_LOG"
  rm -- "$q5"
  if TEST_CORRUPT=1 "$app" --quant Q5_K_M; then exit 1; fi
  test ! -e "$q5"
  test -e "$q5.part"
  if grep -F ' -- serve ' "$TEST_LOG"; then exit 1; fi
  printf 'fixture\n' > "$q5.part"
  : > "$TEST_LOG"
  "$app" --quant Q5_K_M
  if grep '^curl ' "$TEST_LOG"; then exit 1; fi
  test ! -e "$q5.part"
  test -f "$q5"

  : > "$TEST_LOG"
  printf 'corrupt\n' > "$q4"
  if "$app"; then exit 1; fi
  test "$(cat "$q4")" = corrupt
  if grep -E '^curl | -- serve ' "$TEST_LOG"; then exit 1; fi

  # The first launcher holds the real lock while the mock download blocks.
  : > "$TEST_LOG"
  alternate="$TMPDIR/models with spaces"
  TEST_BLOCK_CURL=1 "$app" --model-dir "$alternate" &
  first=$!
  trap 'kill "$first" "''${second:-}" 2>/dev/null || true' EXIT
  for _ in $(seq 200); do
    [[ -e "$TEST_LOG.started" ]] && break
    sleep 0.05
  done
  test -e "$TEST_LOG.started"
  if flock -n "$alternate/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf.lock" true; then exit 1; fi
  "$app" --model-dir "$alternate" &
  second=$!
  touch "$TEST_LOG.release"
  wait "$first"
  wait "$second"
  trap - EXIT
  test "$(grep -c '^curl ' "$TEST_LOG")" = 1
  test "$(grep -c ' -- serve ' "$TEST_LOG")" = 2
  touch "$out"
''
