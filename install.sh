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
    --rollback)
      [ $# -eq 1 ] || fail "--rollback takes no other arguments"
      [ -f "$INSTALL_DIR/.seppia-releases/rollback" ] || fail "no managed installation"
      exec python3 "$INSTALL_DIR/.seppia-releases/rollback"
      ;;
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
      printf 'Usage: install.sh [--cuda cu134|cu128] | --rollback\n'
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

detect_native_cu134_cubins_only() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
  [ -n "$caps" ] || return 1
  saw_any=0
  for cap in $caps; do
    cap="$(printf '%s' "$cap" | tr -d ',\r')"
    [ -n "$cap" ] || continue
    saw_any=1
    case "$cap" in
      8.6|8.9|12.0) ;;
      *) return 1 ;;
    esac
  done
  [ "$saw_any" -eq 1 ]
}

select_cuda_variant() {
  ver="$1"
  native_only="$2"
  major="${ver%%.*}"
  minor="${ver#*.}"
  minor="${minor%%.*}"
  if [ "$major" -gt 13 ] || { [ "$major" -eq 13 ] && [ "$minor" -ge 4 ]; }; then
    printf 'cu134\n'
  elif [ "$major" -eq 13 ] && [ "$native_only" = "1" ]; then
    printf 'cu134\n'
  else
    printf 'cu128\n'
  fi
}

if [ -n "$REQUESTED_CUDA" ]; then
  case "$REQUESTED_CUDA" in
    cu134)
      CUDA_VARIANT="cu134"
      printf 'Using requested CUDA variant: cu134 (L2 hints ON; requires NVIDIA driver CUDA 13.4+, or 13.0+ on sm_86/sm_89/sm_120)\n'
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
    native_only="0"
    if detect_native_cu134_cubins_only; then
      native_only="1"
    fi
    CUDA_VARIANT="$(select_cuda_variant "$driver_cuda" "$native_only")"
    if [ "$CUDA_VARIANT" = "cu134" ]; then
      printf 'Detected NVIDIA driver CUDA %s -> installing cu134 (L2 hints ON)\n' "$driver_cuda"
    else
      printf 'Detected NVIDIA driver CUDA %s -> installing cu128 (PTX-safe fallback; cu134 requires driver 13.4+ on non-sm_86/89/120 GPUs)\n' "$driver_cuda"
    fi
  else
    CUDA_VARIANT="cu128"
    printf 'nvidia-smi unavailable -> defaulting to cu128 (override with SEPPIA_CUDA=cu134 or --cuda cu134)\n'
  fi
fi

ASSET="seppia-linux-x86_64-${CUDA_VARIANT}.tar.gz"

command -v python3 >/dev/null 2>&1 || fail "python3 is required for staged installation"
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

# Kept locally so rollback also works after a curl | sh installation with no network.
cat > "$tmp/manager.py" <<'PYTHON'
#!/usr/bin/env python3
import fcntl
import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


MANIFEST = '.bundle-sha256'


def fingerprint(bundle):
    digest = hashlib.sha256()
    for path in sorted(bundle.rglob('*')):
        name = path.relative_to(bundle).as_posix()
        if path.is_symlink():
            raise ValueError('unexpected release symlink: ' + name)
        if path.is_dir() or name == MANIFEST:
            continue
        if not path.is_file():
            raise ValueError('unexpected release member: ' + name)
        member = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                member.update(chunk)
        digest.update(name.encode('utf-8') + b'\0' + member.digest())
    return digest.hexdigest()


def check(bundle):
    actual = fingerprint(bundle)
    manifest = bundle / MANIFEST
    if manifest.exists() and manifest.read_text().strip() != actual:
        raise ValueError('release contents changed: ' + str(bundle))
    subprocess.run([str(bundle / 'bin/seppia'), '--help'], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return actual


def healthy(bundle):
    if bundle is not None:
        try:
            return check(bundle)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print('Ignoring unhealthy rollback candidate: ' + str(error), file=sys.stderr)
    return None


def seal(bundle):
    identity = check(bundle)
    (bundle / MANIFEST).write_text(identity + '\n')
    return identity

def unpack(archive, bundle, cuda):
    seen = set()
    with gzip.open(archive, 'rb') as compressed, tarfile.open(fileobj=compressed, mode='r|') as tar:
        for m in tar:
            name = m.name[2:] if m.name.startswith('./') else m.name
            parts = name.split('/')
            in_lib = (parts[0] == 'lib' and len(parts) > 1 and
                      all(re.fullmatch(r'[A-Za-z0-9_+][A-Za-z0-9_.+-]*', part) for part in parts[1:]))
            if m.isdir() and (name in ('.', 'bin', 'lib') or in_lib):
                continue
            if not m.isfile() or not (in_lib or name in ('bin/seppia', 'LICENSE', 'THIRD_PARTY_NOTICES.txt')):
                raise ValueError('unexpected release member: ' + repr(m.name))
            if name in seen:
                raise ValueError('duplicate release member: ' + repr(name))
            seen.add(name)
            out = bundle / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, out.open('xb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            out.chmod(0o755 if name == 'bin/seppia' else 0o644)
        while compressed.read(1024 * 1024):  # finish the gzip CRC/trailer check
            pass
    major = '13' if cuda == 'cu134' else '12'
    required = {'bin/seppia', 'LICENSE', 'THIRD_PARTY_NOTICES.txt',
                'lib/libcudart.so.' + major, 'lib/libcublasLt.so.' + major}
    if required - seen:
        raise ValueError('incomplete release: missing ' + ', '.join(sorted(required - seen)))
    return seal(bundle)


def main():
    installing = len(sys.argv) == 4
    root = ((Path(sys.argv[1]).resolve() / '.seppia-releases') if installing
            else Path(__file__).resolve().parent)
    if root.is_symlink():
        raise ValueError('managed directory cannot be a symbolic link')
    marker = root / 'layout-v1'
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        if not marker.is_file() or marker.read_text() != 'seppia releases v1\n':
            raise ValueError('refusing to use an unrecognized release store: ' + str(root))
    else:
        marker.write_text('seppia releases v1\n')
    with (root / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entry = root.parent / 'bin' / 'seppia'
        pointer = root / 'selected'
        target = os.path.relpath(root / 'selected/current/bin/seppia', entry.parent.resolve())
        oldpair = None
        if pointer.is_symlink():
            pair_name = os.readlink(pointer)
            if not re.fullmatch(r'pair\.[A-Za-z0-9_-]+', pair_name):
                raise ValueError('invalid managed state')
            oldpair = root / pair_name
            if oldpair.is_symlink() or not oldpair.is_dir():
                raise ValueError('invalid managed state')
        elif pointer.exists():
            raise ValueError('invalid managed state')

        def slot(key):
            if not oldpair:
                return None
            reference = oldpair / key
            if not reference.is_symlink():
                if reference.exists():
                    raise ValueError('invalid release reference')
                return None
            # Accept only the direct relative links created by select(). A
            # missing real bundle is unavailable, not corrupt selector metadata.
            match = re.fullmatch(r'\.\./(release\.[A-Za-z0-9_-]+)', os.readlink(reference))
            if not match:
                raise ValueError('invalid release reference')
            bundle = root / match.group(1)
            if bundle.is_symlink() or (bundle.exists() and not bundle.is_dir()):
                raise ValueError('invalid release reference')
            return bundle if bundle.is_dir() else None
        current, previous = slot('current'), slot('previous')
        scratch = Path(tempfile.mkdtemp(prefix='.stage.', dir=root))
        allocated = []
        def slotdir(prefix):
            path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
            allocated.append(path)
            return path
        def select(new, prior):
            pair = slotdir('pair.')
            (pair / 'current').symlink_to('../' + new.name)
            if prior:
                (pair / 'previous').symlink_to('../' + prior.name)
            pair.chmod(root.stat().st_mode & 0o755)
            link = scratch / 'next'
            link.symlink_to(pair.name)
            os.replace(link, pointer)
            return pair
        try:
            if not installing:
                if not previous:
                    raise ValueError('no previous working release')
                check(previous)
                keep = current if healthy(current) else None
                select(previous, keep)
                if current and not keep:
                    shutil.rmtree(current, ignore_errors=True)
                if oldpair:
                    shutil.rmtree(oldpair, ignore_errors=True)
                print('Rolled back to previous release.')
                return

            managed_entry = entry.is_symlink() and os.readlink(entry) == target
            if entry.is_symlink() and not managed_entry:
                raise ValueError('refusing to replace unmanaged symlink: ' + str(entry))
            candidate = scratch / 'bundle'
            candidate.mkdir()
            identity = unpack(sys.argv[2], candidate, sys.argv[3])
            # Adopt only the historical release's executable and known CUDA libraries.
            prior_pair = oldpair
            if entry.exists() and not managed_entry:
                if not entry.is_file():
                    raise ValueError('conflicting entry point: ' + str(entry))
                legacy = scratch / 'legacy'
                (legacy / 'bin').mkdir(parents=True)
                (legacy / 'lib').mkdir()
                shutil.copy2(entry, legacy / 'bin/seppia')
                for f in (root.parent / 'lib').glob('lib*.so.*'):
                    if re.fullmatch(r'lib(cudart|cublasLt)\.so\.\d+', f.name):
                        shutil.copy2(f, legacy / 'lib' / f.name)
                legacy_id = seal(legacy)
                if current:
                    # Resume first migration only if the public executable
                    # still matches the adopted release selected before interruption.
                    if previous or healthy(current) != legacy_id:
                        raise ValueError('managed installation has a conflicting entry point')
                else:
                    current = slotdir('release.')
                    os.replace(legacy, current)
                    prior_pair = select(current, None)
            active_id = healthy(current)
            shutil.copyfile(__file__, scratch / 'rollback')
            (scratch / 'rollback').chmod(0o755)
            os.replace(scratch / 'rollback', root / 'rollback')
            if active_id == identity:
                new = current
            else:
                new = slotdir('release.')
                os.replace(candidate, new)

            entry.parent.mkdir(parents=True, exist_ok=True)
            if not managed_entry:
                if current is None:
                    prior_id = healthy(previous)
                    keep = previous if prior_id and prior_id != identity else None
                    prior_pair = select(new, keep)
                    if oldpair:
                        shutil.rmtree(oldpair, ignore_errors=True)
                    current = new
                    active_id = identity
                # Publish a link on the same filesystem as the public entry.
                with tempfile.TemporaryDirectory(dir=entry.parent) as bindir:
                    link = Path(bindir) / 'seppia'
                    link.symlink_to(target)
                    os.replace(link, entry)
            if active_id == identity:
                # Genuine duplicate install, or completing the first link.
                print('Requested release already installed.')
                return

            prior_id = healthy(previous) if not active_id else None
            keep = current if active_id else (previous if prior_id and prior_id != identity else None)
            select(new, keep)
            if prior_pair:
                shutil.rmtree(prior_pair, ignore_errors=True)
            for unused in (current, previous):
                if unused is not None and unused != keep and unused != new:
                    shutil.rmtree(unused, ignore_errors=True)
        finally:
            # Clean up this writer's failed promotions, but never its committed roots.
            live = {pointer.resolve(), (pointer / 'current').resolve(), (pointer / 'previous').resolve()}
            for created in allocated:
                if created not in live:
                    shutil.rmtree(created, ignore_errors=True)
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, EOFError, tarfile.TarError, subprocess.CalledProcessError) as e:
        sys.exit('seppia installer: ' + str(e))
PYTHON
python3 "$tmp/manager.py" "$INSTALL_DIR" "$archive" "$CUDA_VARIANT"
seppia_bin="$INSTALL_DIR/bin/seppia"
printf 'Installed seppia to %s\nOffline rollback: %s/.seppia-releases/rollback\n' "$seppia_bin" "$INSTALL_DIR"
"$seppia_bin" doctor || true

case ":${PATH:-}:" in
  *":$INSTALL_DIR/bin:"*) ;;
  *) printf '\nAdd seppia to your PATH:\n  export PATH="%s/bin:$PATH"\n' "$INSTALL_DIR" ;;
esac
