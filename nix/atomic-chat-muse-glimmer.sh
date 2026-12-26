die() { printf 'atomic-chat-muse-glimmer: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'USAGE'
Usage: atomic-chat-muse-glimmer [OPTIONS]

  --quant Q3_K_M|Q4_K_M|Q5_K_M  Model quantization (default Q4_K_M)
  --ctx N|auto|auto:N          Context size (default auto:32768)
  --device N                  CUDA device index (default 0)
  --port N                    Local HTTP port (default 8003)
  --model-dir DIR             Runtime model directory (outside Nix store)
  --cuda auto|cu128|cu134      CUDA release (default auto)
  --help                      Show this help

Text-only, single-user server on 127.0.0.1. No vision or drafter.
USAGE
}

quant=Q4_K_M
ctx=auto:32768
device=0
port=8003
cuda=auto
model_dir=
while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --quant|--ctx|--device|--port|--model-dir|--cuda)
      [[ $# -ge 2 && -n $2 && $2 != --* ]] || die "Missing value for $1"
      case "$1" in
        --quant) quant=$2 ;;
        --ctx) ctx=$2 ;;
        --device) device=$2 ;;
        --port) port=$2 ;;
        --model-dir) model_dir=$2 ;;
        --cuda) cuda=$2 ;;
      esac
      shift 2 ;;
    *) die "Unknown option: $1 (see --help)" ;;
  esac
done

[[ $quant =~ ^Q[345]_K_M$ && -n ${model_hashes[$quant]:-} ]] || die "Unsupported quant: $quant"
if [[ $ctx != auto ]]; then
  if ! [[ $ctx =~ ^(auto:)?[1-9][0-9]{0,6}$ ]] || (( ${ctx##*:} < 16 )); then
    die "Invalid context: $ctx"
  fi
fi
[[ $device =~ ^(0|[1-9][0-9]{0,5})$ ]] || die "Invalid device: $device"
if ! [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then die "Invalid port: $port"; fi
[[ $cuda =~ ^(auto|cu128|cu134)$ ]] || die "Invalid CUDA release: $cuda"
command -v nix >/dev/null || die "Nix is required"
command -v nvidia-smi >/dev/null || die "Configure the host NVIDIA driver first"

driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader) || die "Cannot query NVIDIA driver"
driver=${driver%%$'\n'*}
major=${driver%%.*}
[[ $major =~ ^[1-9][0-9]{2,3}$ ]] || die "Cannot parse NVIDIA driver: $driver"
(( major >= 570 )) || die "NVIDIA driver R570+ required (have $driver)"
if [[ $cuda == auto ]]; then
  if (( major >= 580 )); then cuda=cu134; else cuda=cu128; fi
fi
[[ $cuda != cu134 ]] || (( major >= 580 )) || die "CUDA 13.4 needs NVIDIA driver R580+"

package=seppia-bin-$cuda
seppia=(nix --extra-experimental-features 'nix-command flakes' run --no-update-lock-file "$flake_ref#$package" --)
printf 'Using %s (NVIDIA driver %s)\n' "$package" "$driver"
"${seppia[@]}" doctor --device "$device"

if [[ -z $model_dir ]]; then
  model_dir="${XDG_DATA_HOME:-$HOME/.local/share}/seppia/models/muse-glimmer-uncensored"
fi
mkdir -p -- "$model_dir"
# Use an absolute path even when --model-dir is relative.
model_dir=$(realpath -- "$model_dir")
filename="Muse-Glimmer-1.5-30B-Uncensored-$quant.gguf"
model="$model_dir/$filename"
partial="$model.part"
expected=${model_hashes[$quant]}
verify() {
  local digest
  digest=$(sha256sum < "$1") || return 1
  [[ ${digest%% *} == "$expected" ]]
}

# Hold the lock only for cache verification and download, not inference.
exec 9>"$model.lock"
flock -x 9
if [[ -f $model ]]; then
  printf 'Verifying cached model: %s\n' "$filename"
  verify "$model" || die "SHA-256 mismatch: $model (move it aside and retry)"
else
  if [[ ! -f $partial ]] || ! verify "$partial"; then
    printf 'Downloading %s (resumable)\n' "$filename"
    curl --fail --location --retry 3 --continue-at - --output "$partial" \
      -- "https://huggingface.co/$model_repo/resolve/$model_revision/$filename" \
      || die "Download interrupted; retry to resume $partial"
    verify "$partial" || die "SHA-256 mismatch: $partial (remove corrupt partial and retry)"
  fi
  mv -T -- "$partial" "$model"
fi
flock -u 9
exec 9>&-

printf 'Chat: http://127.0.0.1:%s (after startup)\n' "$port"
exec "${seppia[@]}" serve "$model" --device "$device" --ctx "$ctx" --quant kv=int8 \
  --vision off --drafter none --max-batch 1 --host 127.0.0.1 --port "$port"
