#!/usr/bin/env python3
"""Immutable, cryptographically pinned HuggingFace fixture fetcher for Seppia (pure stdlib).

Exit codes:
  0 = all requested fixtures verified and present
  2 = manifest/security/offline/download/checksum failure (fail closed)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "tests" / "golden" / "hf_fixtures.json"
DEFAULT_BASE_URL = "https://huggingface.co/datasets"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
MAX_RETRIES = 3
DEFAULT_TIMEOUT_S = 30.0
CHUNK_BYTES = 1024 * 1024


class FixtureError(RuntimeError):
    """Fail-closed fixture validation or transfer error."""


def default_cache_dir() -> Path:
    override = os.environ.get("SEPPIA_FIXTURE_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "seppia" / "fixtures"


def validate_relpath(relpath: str) -> str:
    if not isinstance(relpath, str) or not relpath:
        raise FixtureError("relpath must be a non-empty string")
    if "\x00" in relpath or "\\" in relpath:
        raise FixtureError(f"illegal character in relpath: {relpath!r}")
    if relpath.startswith("/") or (len(relpath) >= 2 and relpath[1] == ":"):
        raise FixtureError(f"absolute path forbidden in relpath: {relpath!r}")
    parts = relpath.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise FixtureError(f"path traversal or empty segment in relpath: {relpath!r}")
    return "/".join(parts)


def validate_manifest(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise FixtureError("manifest root must be a JSON object")
    if doc.get("schema_version") != 1:
        raise FixtureError(f"unsupported manifest schema_version: {doc.get('schema_version')!r}")
    repo = doc.get("repo")
    if not isinstance(repo, str) or not REPO_RE.fullmatch(repo):
        raise FixtureError(f"invalid HuggingFace dataset repo: {repo!r}")
    revision = doc.get("revision")
    if not isinstance(revision, str) or not HEX40_RE.fullmatch(revision):
        raise FixtureError(
            f"revision must be a strict 40-char lowercase hex commit SHA (got {revision!r})"
        )
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise FixtureError("manifest 'files' must be a non-empty array")

    seen_ids: set[str] = set()
    validated_files: list[dict[str, Any]] = []
    for entry in files:
        if not isinstance(entry, dict):
            raise FixtureError("manifest file entry must be an object")
        fid = entry.get("id")
        family = entry.get("family")
        traits = entry.get("traits")
        relpath = entry.get("relpath")
        size_bytes = entry.get("size_bytes")
        sha256 = entry.get("sha256")
        if not isinstance(fid, str) or not fid or fid in seen_ids:
            raise FixtureError(f"invalid or duplicate fixture id: {fid!r}")
        if not isinstance(family, str) or not family:
            raise FixtureError(f"fixture {fid!r} missing family")
        if not isinstance(traits, list) or not all(isinstance(t, str) and t for t in traits):
            raise FixtureError(f"fixture {fid!r} traits must be a list of strings")
        norm_rel = validate_relpath(str(relpath))
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
            raise FixtureError(f"fixture {fid!r} size_bytes must be a positive integer")
        if not isinstance(sha256, str) or not HEX64_RE.fullmatch(sha256):
            raise FixtureError(f"fixture {fid!r} sha256 must be 64 lowercase hex chars")
        seen_ids.add(fid)
        validated_files.append(
            {
                "id": fid,
                "family": family,
                "traits": list(traits),
                "relpath": norm_rel,
                "size_bytes": size_bytes,
                "sha256": sha256,
            }
        )
    return {
        "schema_version": 1,
        "repo": repo,
        "revision": revision,
        "files": validated_files,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FixtureError(f"cannot read manifest {path}: {exc}") from exc
    return validate_manifest(raw)


def _safe_dest_path(cache_root: Path, revision: str, relpath: str) -> Path:
    norm_rel = validate_relpath(relpath)
    cur = cache_root / revision
    if cur.is_symlink():
        raise FixtureError(f"symlink rejected in fixture cache path: {cur}")
    rev_root = cur.resolve()
    dest = cur / norm_rel
    for part in norm_rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise FixtureError(f"symlink rejected in fixture cache path: {cur}")
    resolved = dest.resolve()
    try:
        resolved.relative_to(rev_root)
    except ValueError as exc:
        raise FixtureError(f"destination escapes cache root: {dest}") from exc
    return dest


def verify_file(path: Path, expected_size: int, expected_sha256: str) -> tuple[bool, str]:
    if path.is_symlink():
        return False, f"refusing symlink: {path}"
    if not path.is_file():
        return False, f"missing file: {path}"
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        return False, f"stat failed for {path}: {exc}"
    if actual_size != expected_size:
        return False, f"size mismatch for {path.name}: got {actual_size}, expected {expected_size}"
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    break
                h.update(chunk)
    except OSError as exc:
        return False, f"read failed for {path}: {exc}"
    digest = h.hexdigest()
    if digest != expected_sha256:
        return False, f"sha256 mismatch for {path.name}: got {digest}, expected {expected_sha256}"
    return True, "ok"


def build_download_url(repo: str, revision: str, relpath: str, base_url: str = DEFAULT_BASE_URL) -> str:
    if not REPO_RE.fullmatch(repo):
        raise FixtureError(f"invalid repo: {repo!r}")
    if not HEX40_RE.fullmatch(revision):
        raise FixtureError(f"invalid revision SHA: {revision!r}")
    norm_rel = validate_relpath(relpath)
    quoted_rel = "/".join(urllib.parse.quote(seg, safe="-_.~") for seg in norm_rel.split("/"))
    return f"{base_url.rstrip('/')}/{repo}/resolve/{revision}/{quoted_rel}"


def _download_atomic(
    url: str,
    dest: Path,
    expected_size: int,
    expected_sha256: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = MAX_RETRIES,
    backoff_base_s: float = 0.5,
    token: str | None = None,
) -> None:
    if max_retries < 1 or max_retries > MAX_RETRIES:
        raise FixtureError(f"max_retries must be in [1, {MAX_RETRIES}], got {max_retries}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f"{dest.name}.tmp.{os.getpid()}"

    headers = {"User-Agent": "seppia-fixture-fetcher/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err = "unknown download error"
    for attempt in range(1, max_retries + 1):
        try:
            if tmp_path.exists() or tmp_path.is_symlink():
                tmp_path.unlink()
            req = urllib.request.Request(url, headers=headers, method="GET")
            h = hashlib.sha256()
            written = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise FixtureError(f"unexpected HTTP status {status} for {url}")
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        written += len(chunk)
                        if written > expected_size:
                            raise FixtureError(
                                f"download exceeded expected size {expected_size} bytes for {dest.name}"
                            )
                    out.flush()
                    os.fsync(out.fileno())
            if written != expected_size:
                raise FixtureError(
                    f"truncated download for {dest.name}: got {written} bytes, expected {expected_size}"
                )
            digest = h.hexdigest()
            if digest != expected_sha256:
                raise FixtureError(
                    f"sha256 mismatch for {dest.name}: got {digest}, expected {expected_sha256}"
                )
            os.replace(tmp_path, dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError, FixtureError) as exc:
            last_err = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            if tmp_path.exists() or tmp_path.is_symlink():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries:
                time.sleep(backoff_base_s * (2 ** (attempt - 1)))
    raise FixtureError(f"failed to fetch {url} after {max_retries} attempt(s): {last_err}")


def fetch_fixtures(
    manifest_path: Path,
    *,
    cache_dir: Path | None = None,
    fixture_ids: list[str] | None = None,
    offline: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = MAX_RETRIES,
    backoff_base_s: float = 0.5,
) -> dict[str, Path]:
    manifest = load_manifest(manifest_path)
    cache_root = (cache_dir or default_cache_dir()).expanduser()
    wanted = {x.strip() for x in (fixture_ids or []) if x.strip()}
    selected = [
        entry for entry in manifest["files"] if not wanted or entry["id"] in wanted
    ]
    if wanted:
        missing_ids = sorted(wanted - {e["id"] for e in selected})
        if missing_ids:
            raise FixtureError(f"unknown fixture id(s): {', '.join(missing_ids)}")

    env_offline = os.environ.get("SEPPIA_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    is_offline = offline or env_offline
    token = os.environ.get("HF_TOKEN", "").strip() or None

    resolved: dict[str, Path] = {}
    for entry in selected:
        dest = _safe_dest_path(cache_root, manifest["revision"], entry["relpath"])
        ok, reason = verify_file(dest, entry["size_bytes"], entry["sha256"])
        if ok:
            resolved[entry["id"]] = dest
            continue
        if is_offline:
            raise FixtureError(f"offline mode: fixture {entry['id']!r} unavailable ({reason})")
        url = build_download_url(
            manifest["repo"], manifest["revision"], entry["relpath"], base_url=base_url
        )
        _download_atomic(
            url,
            dest,
            entry["size_bytes"],
            entry["sha256"],
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            token=token,
        )
        ok_after, reason_after = verify_file(dest, entry["size_bytes"], entry["sha256"])
        if not ok_after:
            raise FixtureError(f"post-download verification failed for {entry['id']!r}: {reason_after}")
        resolved[entry["id"]] = dest
    return resolved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch pinned HuggingFace test fixtures for Seppia")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to hf_fixtures.json")
    ap.add_argument("--cache-dir", default=None, help="Local fixture cache directory")
    ap.add_argument("--id", dest="ids", action="append", default=[], help="Optional fixture ID filter")
    ap.add_argument("--offline", action="store_true", help="Zero network I/O; fail closed if missing/corrupt")
    ap.add_argument("--verify-manifest-only", action="store_true", help="Validate manifest schema only")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Dataset base URL override")
    ap.add_argument("--json", action="store_true", help="Print resolved {id: path} JSON to stdout")
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    try:
        if args.verify_manifest_only:
            manifest = load_manifest(manifest_path)
            if args.json:
                print(json.dumps(manifest, indent=2))
            else:
                print(f"OK: {manifest['repo']}@{manifest['revision'][:12]} ({len(manifest['files'])} files)")
            return 0

        resolved = fetch_fixtures(
            manifest_path,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            fixture_ids=args.ids,
            offline=args.offline,
            base_url=args.base_url,
        )
    except FixtureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({k: str(v) for k, v in resolved.items()}, indent=2))
    else:
        for fid, p in resolved.items():
            print(f"{fid}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
