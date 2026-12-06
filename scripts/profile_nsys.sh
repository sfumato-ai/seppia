#!/usr/bin/env bash
# 1-command NVIDIA Nsight Systems profiler for seppia.
# Usage: scripts/profile_nsys.sh [-o <report_prefix>] -- seppia [args...]
set -euo pipefail

OUT="seppia_profile"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output) OUT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [-o <report_prefix>] [--] <seppia_cmd> [args...]" >&2
      exit 0 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [-o <report_prefix>] [--] <seppia_cmd> [args...]" >&2
  exit 2
fi

NSYS="$(command -v nsys || true)"
if [[ -z "$NSYS" && -x /usr/local/cuda/bin/nsys ]]; then
  NSYS="/usr/local/cuda/bin/nsys"
fi
if [[ -z "$NSYS" ]]; then
  echo "error: nsys not found. Install with: sudo apt install nsight-systems-cli" >&2
  exit 1
fi

echo "==> Capturing Nsight Systems trace to ${OUT}.nsys-rep" >&2
"$NSYS" profile \
  --trace=cuda,nvtx,osrt \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  -o "$OUT" \
  "$@"

echo ""
echo "==> Nsight Systems Summary (top GPU kernels, memory copy stalls, NVTX stage timings)"
"$NSYS" stats \
  --force-export=true \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum \
  "${OUT}.nsys-rep"
echo ""
echo "Trace saved: ${OUT}.nsys-rep (open in Nsight Systems GUI for full timeline)"
