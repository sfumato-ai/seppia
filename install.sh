#!/bin/sh
set -eu

REPO="sfumato-ai/seppia"
VERSION="${SEPPIA_VERSION:-latest}"
INSTALL_DIR="${SEPPIA_INSTALL_DIR:-$HOME/.local}"
[ "$INSTALL_DIR" = "/" ] || INSTALL_DIR="${INSTALL_DIR%/}"
REQUESTED_CUDA="${SEPPIA_CUDA:-}"

fail() {
  printf 'seppia install: %s\n' "$1" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --cuda)
      [ $# -ge 2 ] || fail "missing value for --cuda (expected 'cu134' or 'cu128')"
      REQUESTED_CUDA="$2"
      shift 2
      ;;
    --cuda=*)
      REQUESTED_CUDA="${1#--cuda=}"
      [ -n "$REQUESTED_CUDA" ] || fail "missing value for --cuda (expected 'cu134' or 'cu128')"
      shift
      ;;
    -h|--help)
      printf 'Usage: install.sh [--cuda cu134|cu128]\n'
      printf 'Env:   SEPPIA_CUDA=cu134|cu128  SEPPIA_VERSION=latest|<tag>  SEPPIA_INSTALL_DIR=~/.local\n'
      exit 0
      ;;
    *)
      fail "unknown option '$1' (supported: --cuda cu134|cu128)"
      ;;
  esac
done

os="$(uname -s)"
[ "$os" = "Linux" ] || fail "unsupported OS '$os' (Linux x86_64 only; on Windows run install.ps1)"

arch="$(uname -m)"
case "$arch" in
  x86_64|amd64) ;;
  aarch64|arm64)
    fail "unsupported architecture '$arch' (prebuilts are x86_64 only; build from source on ARM64 / DGX Spark: https://github.com/$REPO#build)"
    ;;
  *) fail "unsupported architecture '$arch' (x86_64 required)" ;;
esac

detect_driver_cuda() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  smi_out="$(nvidia-smi 2>/dev/null || true)"
  cuda_ver="$(printf '%s\n' "$smi_out" | sed -n 's/.*CUDA[[:space:]][[:space:]]*Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p; s/.*CUDA[[:space:]][[:space:]]*UMD[[:space:]][[:space:]]*Version:[[:space:]]*\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
  [ -n "$cuda_ver" ] || return 1
  printf '%s\n' "$cuda_ver"
}

if [ -n "$REQUESTED_CUDA" ]; then
  case "$REQUESTED_CUDA" in
    cu134)
      CUDA_VARIANT="cu134"
      printf 'Using requested CUDA variant: cu134 (L2 hints ON; requires NVIDIA driver CUDA 13.0+)\n'
      ;;
    cu128)
      CUDA_VARIANT="cu128"
      printf 'Using requested CUDA variant: cu128 (CUDA 12.8+ driver)\n'
      ;;
    *)
      fail "invalid CUDA variant '$REQUESTED_CUDA' (expected 'cu134' or 'cu128')"
      ;;
  esac
else
  if driver_cuda="$(detect_driver_cuda)"; then
    driver_major="${driver_cuda%%.*}"
    if [ "$driver_major" -ge 13 ]; then
      CUDA_VARIANT="cu134"
      printf 'Detected NVIDIA driver CUDA %s -> installing cu134 (L2 hints ON)\n' "$driver_cuda"
    else
      CUDA_VARIANT="cu128"
      printf 'Detected NVIDIA driver CUDA %s -> installing cu128 (CUDA 12.x driver fallback)\n' "$driver_cuda"
    fi
  else
    CUDA_VARIANT="cu128"
    printf 'nvidia-smi unavailable -> defaulting to cu128 (override with SEPPIA_CUDA=cu134 or --cuda cu134)\n'
  fi
fi

ASSET="seppia-linux-x86_64-${CUDA_VARIANT}.tar.gz"

command -v tar >/dev/null 2>&1 || fail "tar is required"
command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 || fail "curl or wget is required"

case "$VERSION" in
  latest) url="https://github.com/$REPO/releases/latest/download/$ASSET" ;;
  v*)     url="https://github.com/$REPO/releases/download/$VERSION/$ASSET" ;;
  *)      url="https://github.com/$REPO/releases/download/v$VERSION/$ASSET" ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' HUP INT TERM

archive="$tmp/$ASSET"
printf 'Downloading %s (%s)...\n' "$ASSET" "$VERSION"
if command -v curl >/dev/null 2>&1; then
  curl_flags="-fsSL"
  if [ -t 2 ]; then curl_flags="-fL#"; fi
  curl "$curl_flags" --retry 3 --retry-delay 2 "$url" -o "$archive"
else
  wget -q -O "$archive" "$url"
fi

mkdir -p "$INSTALL_DIR"
rm -f "$INSTALL_DIR/bin/seppia"
tar -xzf "$archive" -C "$INSTALL_DIR"

seppia_bin="$INSTALL_DIR/bin/seppia"
[ -x "$seppia_bin" ] || fail "missing $seppia_bin after extraction"
"$seppia_bin" --help >/dev/null 2>&1 || fail "$seppia_bin failed --help check"

printf 'Installed seppia to %s\n' "$seppia_bin"
"$seppia_bin" doctor || true

case ":${PATH:-}:" in
  *":$INSTALL_DIR/bin:"*) ;;
  *) printf '\nAdd seppia to your PATH:\n  export PATH="%s/bin:$PATH"\n' "$INSTALL_DIR" ;;
esac
