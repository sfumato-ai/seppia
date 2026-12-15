#!/usr/bin/env bash
set -euo pipefail
export LC_NUMERIC=C

usage() {
  cat >&2 <<EOF
Usage: $0 [build_dir]
       $0 --build-dir <dir>

Run multi-warp GPU compute-sanitizer (--tool synccheck and --tool racecheck)
checks across seppia L0 kernel test binaries.
EOF
}

BUILD_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      if [[ -z "${BUILD_DIR}" ]]; then
        BUILD_DIR="$1"; shift
      else
        echo "error: unexpected argument: $1" >&2
        usage
        exit 2
      fi ;;
  esac
done

if [[ -z "${BUILD_DIR}" ]]; then
  if [[ -d build/sm89 ]]; then
    BUILD_DIR="build/sm89"
  elif [[ -d build/sm86 ]]; then
    BUILD_DIR="build/sm86"
  else
    BUILD_DIR="build"
  fi
fi

SANITIZER="$(command -v compute-sanitizer || true)"
if [[ -z "${SANITIZER}" && -x /usr/local/cuda/bin/compute-sanitizer ]]; then
  SANITIZER="/usr/local/cuda/bin/compute-sanitizer"
fi
if [[ -z "${SANITIZER}" ]]; then
  echo "error: compute-sanitizer not found in PATH or /usr/local/cuda/bin" >&2
  exit 1
fi

TESTS=(
  "test_nn_primitives"
  "test_kernels_dense_gemv"
  "test_kernels_moe_experts"
  "test_kernels_moe_lora"
  "test_kernels_moe_cache"
  "test_kernels_attn_decode"
  "test_kernels_attn_lb"
  "test_kernels_attn_seal"
  "test_kernels_attn_prefill"
  "test_kernels_gqa_qsa"
  "test_kernels_head_sample"
  "test_kernels_pruned_unembed"
  "test_dflash2_kernels"
  "test_kernels_draft_block"
  "test_kernels_vision_vit"
  "test_kernels_qwen4_vision"
  "test_kernels_gdn"
  "test_kernels_exl3"
)

START_S=$(date +%s.%N)
PASSED=0
SKIPPED=0
FAILED=0

for entry in "${TESTS[@]}"; do
  read -r -a parts <<< "${entry}"
  bin="${BUILD_DIR}/${parts[0]}"
  args=("${parts[@]:1}")
  if [[ ! -x "${bin}" ]]; then
    echo "error: missing test binary: ${bin} (build with -DSEPPIA_BUILD_TESTS=ON)" >&2
    exit 1
  fi

  for tool in synccheck racecheck; do
    t0=$(date +%s.%N)
    set +e
    out=$("${SANITIZER}" --tool "${tool}" --error-exitcode 1 "${bin}" "${args[@]}" 2>&1)
    rc=$?
    set -e
    t1=$(date +%s.%N)
    dt=$(awk -v a="${t0}" -v b="${t1}" 'BEGIN { printf "%.2fs", b - a }')
    summary=$(printf "%s\n" "${out}" | grep -E "ERROR SUMMARY|RACECHECK SUMMARY" | tail -n 1 || true)

    if [[ ${rc} -eq 0 ]]; then
      PASSED=$((PASSED + 1))
      printf "PASS  %-34s %-10s %7s  %s\n" "${entry}" "${tool}" "${dt}" "${summary}"
    elif [[ ${rc} -eq 77 ]]; then
      SKIPPED=$((SKIPPED + 1))
      printf "SKIP  %-34s %-10s %7s  %s\n" "${entry}" "${tool}" "${dt}" "${summary}"
    else
      FAILED=$((FAILED + 1))
      printf "FAIL  %-34s %-10s %7s  rc=%d\n" "${entry}" "${tool}" "${dt}" "${rc}" >&2
      printf "%s\n" "${out}" >&2
    fi
  done
done

END_S=$(date +%s.%N)
TOTAL=$(awk -v a="${START_S}" -v b="${END_S}" 'BEGIN { printf "%.2fs", b - a }')
echo ""
echo "racecheck summary: ${PASSED} passed, ${SKIPPED} skipped, ${FAILED} failed in ${TOTAL}"
[[ ${FAILED} -eq 0 ]]
