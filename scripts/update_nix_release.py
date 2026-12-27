#!/usr/bin/env python3
"""Update the pinned Nix binary release from the official GitHub release API."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).resolve().parent.parent / "nix" / "release.json"
API_URL = "https://api.github.com/repos/sfumato-ai/seppia/releases/latest"
DOWNLOAD_ROOT = "https://github.com/sfumato-ai/seppia/releases/download"
VARIANTS = ("cu128", "cu134")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA256 = re.compile(r"[0-9a-f]{64}")


def version_key(value: str) -> tuple[int, int, int]:
    match = VERSION.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"invalid stable version: {value!r}")
    return tuple(int(part) for part in match.groups())


def valid_digest(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def validate_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict) or set(manifest) != {"version", "hashes"}:
        raise ValueError("invalid release manifest fields")
    version_key(manifest["version"])
    hashes = manifest["hashes"]
    if not isinstance(hashes, dict) or set(hashes) != set(VARIANTS):
        raise ValueError("manifest must contain exactly both CUDA variants")
    if not all(valid_digest(digest) for digest in hashes.values()):
        raise ValueError("manifest contains an invalid SHA-256")


def fetch_latest_release() -> dict:
    request = Request(API_URL, headers={
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "seppia-nix-release-updater",
    })
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def manifest_from_release(release: dict) -> dict:
    if (not isinstance(release, dict) or release.get("draft") is not False
            or release.get("prerelease") is not False):
        raise ValueError("expected a published stable release")
    tag = release.get("tag_name")
    if not isinstance(tag, str) or not tag.startswith("v"):
        raise ValueError("expected a v-prefixed release tag")
    version = tag[1:]
    version_key(version)
    assets = release.get("assets")
    if not isinstance(assets, list) or not all(isinstance(asset, dict) for asset in assets):
        raise ValueError("invalid release assets")
    hashes = {}
    for variant in VARIANTS:
        name = f"seppia-linux-x86_64-{variant}.tar.gz"
        matches = [asset for asset in assets if asset.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one release asset named {name}")
        asset = matches[0]
        if (asset.get("browser_download_url") != f"{DOWNLOAD_ROOT}/{tag}/{name}"
                or asset.get("state") != "uploaded"
                or type(asset.get("size")) is not int or asset["size"] <= 0):
            raise ValueError(f"invalid or incomplete release asset: {name}")
        digest = asset.get("digest")
        if not isinstance(digest, str) or not digest.startswith("sha256:") or not valid_digest(digest[7:]):
            raise ValueError(f"missing or invalid SHA-256 for {name}")
        hashes[variant] = digest[7:]
    return {"version": version, "hashes": hashes}


def write_manifest(path: Path, manifest: dict) -> None:
    # Replace only after the complete pair is validated; never leave half an update.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False, newline="\n"
        ) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def update_manifest(path: Path) -> bool:
    current = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(current)
    candidate = manifest_from_release(fetch_latest_release())
    if version_key(candidate["version"]) < version_key(current["version"]):
        raise ValueError("upstream latest release is older than the pinned release")
    if candidate["version"] == current["version"]:
        if candidate != current:
            raise ValueError("pinned release assets changed without a version bump")
        return False
    write_manifest(path, candidate)
    return True


def main() -> int:
    try:
        changed = update_manifest(MANIFEST)
    except (OSError, ValueError) as exc:
        print(f"Nix release update failed: {exc}", file=sys.stderr)
        return 1
    print("Updated Nix release manifest" if changed else "Nix release manifest is up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
