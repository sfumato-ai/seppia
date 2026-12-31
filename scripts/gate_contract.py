#!/usr/bin/env python3
"""Shared fail-closed verification gate primitives for seppia CI & local gates."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSERVED_CTEST_LABELS: frozenset[str] = frozenset(
    {"cpu", "mt", "l0", "sanitizer_kernel", "sanitizer_lifecycle"}
)
SANITIZER_KERNEL_LABEL = "sanitizer_kernel"
SANITIZER_LIFECYCLE_LABEL = "sanitizer_lifecycle"

VALID_RELEASE_TIERS: tuple[str, ...] = ("quick", "pr", "release")
VALID_SANITIZER_TOOLS: tuple[str, ...] = ("memcheck", "synccheck", "racecheck", "initcheck")
SANITIZER_KERNEL_TOOLS: tuple[str, ...] = ("memcheck", "synccheck", "racecheck", "initcheck")
SANITIZER_LIFECYCLE_TOOLS: tuple[str, ...] = ("memcheck", "initcheck")

SANITIZER_SUMMARY_RE = re.compile(
    r"(?:ERROR SUMMARY|RACECHECK SUMMARY|SYNCCHECK SUMMARY|INITCHECK SUMMARY):.*"
)
SANITIZER_ZERO_ERRORS_RE = re.compile(
    r"(?:ERROR|RACECHECK|SYNCCHECK|INITCHECK)\s+SUMMARY:\s*0\s+(?:errors?|hazards?)\b",
    re.IGNORECASE,
)

LEDGER_ENV_VAR = "SEPPIA_MATRIX_LEDGER_DIR"
LEDGER_FILENAME_RE = re.compile(r"^(?P<test>[A-Za-z0-9_.-]+)\.(?P<pid>\d+)\.jsonl$")
VALID_POSITIVE_ORACLES: frozenset[str] = frozenset(
    {"fp64_oracle", "zero_ulp", "state_conservation", "roundtrip", "golden_wire"}
)
VALID_NEGATIVE_REJECTIONS: frozenset[str] = frozenset(
    {"exception", "http_status", "exit_code", "perf_note"}
)

_RUNTIME_FAMILIES_RE = re.compile(
    r"\bset\s*\(\s*SEPPIA_RUNTIME_FAMILIES\b([^)]*)\)", re.DOTALL
)
_SKIPPED_LOG_RE = re.compile(r"\*\*\*Skipped|Not Run|did not run")
_PASSED_LINE_RE = re.compile(r"   Passed\s+\d")


def fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(
        r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M
    ):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def default_ctest_jobs() -> int:
    return max(1, os.cpu_count() or 1)


def discover_ctest_json(
    build_dir: Path,
    label: str | None = None,
    ctest_bin: str = "ctest",
) -> list[dict]:
    cmd = [ctest_bin, "--test-dir", str(build_dir), *ctest_cfg_flags(build_dir), "--show-only=json-v1"]
    if label:
        cmd += ["-L", label]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"ctest discovery failed (rc={proc.returncode}): {detail}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from ctest --show-only=json-v1: {exc}") from exc
    tests = payload.get("tests")
    if not isinstance(tests, list):
        raise RuntimeError("ctest --show-only=json-v1 returned non-list 'tests'")
    return tests


def verify_ctest_zero_skip_log(
    log: str,
    expected: int,
    repeat: int = 1,
    label: str = "",
) -> tuple[bool, str]:
    if expected <= 0:
        return False, f"expected > 0 '{label}' tests, got {expected}"
    if repeat <= 0:
        return False, f"repeat must be >= 1, got {repeat}"
    lines = log.splitlines()
    passed = sum(1 for ln in lines if _PASSED_LINE_RE.search(ln))
    expected_runs = expected * repeat
    skipped = bool(_SKIPPED_LOG_RE.search(log))
    summary_ok = bool(re.search(rf"100% tests passed(, 0 tests failed)? out of {expected}\b", log))
    if skipped or not summary_ok or passed != expected_runs:
        return (
            False,
            f"expected {expected}/{expected} '{label}' tests passed ({expected_runs} runs) "
            f"with 0 skipped (counted passed={passed}, skipped={skipped}, summary_ok={summary_ok})",
        )
    return True, f"{expected}/{expected} passed ({expected_runs} runs, 0 skipped)"


def ctest_zero_skip(
    build_dir: Path,
    label: str,
    filt: str | None = None,
    repeat: int = 1,
    hide_gpu: bool = False,
    jobs: int | None = None,
    env_extra: dict[str, str] | None = None,
    ctest_bin: str = "ctest",
    cwd: Path | None = None,
) -> None:
    work_dir = cwd or ROOT
    cfg = ctest_cfg_flags(build_dir)
    list_cmd = [ctest_bin, "--test-dir", str(build_dir), *cfg, "-L", label, "-N"]
    if filt:
        list_cmd += ["-R", filt]
    list_proc = subprocess.run(
        list_cmd,
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if list_proc.returncode != 0:
        print(
            f"\nGATE FAILED: ctest -N failed (rc={list_proc.returncode}): "
            f"{list_proc.stderr.strip() or list_proc.stdout.strip()}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    m = re.search(r"Total Tests:\s*(\d+)", list_proc.stdout)
    expected = int(m.group(1)) if m else 0
    if expected <= 0:
        print(
            f"\nGATE FAILED: 0 tests matched label '{label}' (cmd: {fmt_cmd(list_cmd)})",
            file=sys.stderr,
        )
        raise SystemExit(1)

    n_jobs = default_ctest_jobs() if jobs is None else max(1, jobs)
    cmd = [
        ctest_bin,
        "--test-dir",
        str(build_dir),
        *cfg,
        "-L",
        label,
        "--no-tests=error",
        "--output-on-failure",
    ]
    if n_jobs > 1:
        cmd += ["-j", str(n_jobs)]
    if filt:
        cmd += ["-R", filt]
    if repeat > 1:
        cmd += ["--repeat", f"until-fail:{repeat}"]

    env = os.environ.copy()
    env.pop("SEPPIA_SANITIZER_FAST", None)
    if env_extra:
        env.update(env_extra)
    if "LSAN_OPTIONS" in env:
        parts = []
        for token in env["LSAN_OPTIONS"].split(":"):
            if token.startswith("suppressions="):
                raw_path = token[len("suppressions="):]
                p = Path(raw_path)
                if not p.is_absolute() and (work_dir / p).is_file():
                    token = f"suppressions={(work_dir / p).resolve()}"
            parts.append(token)
        env["LSAN_OPTIONS"] = ":".join(parts)
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f'\n==> CUDA_VISIBLE_DEVICES="" {fmt_cmd(cmd)}', flush=True)
    else:
        print(f"\n==> {fmt_cmd(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=work_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)
    if rc != 0:
        print(f"\nGATE FAILED (exit {rc}): {fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)

    ok, detail = verify_ctest_zero_skip_log(log, expected, repeat=repeat, label=label)
    if not ok:
        print(f"\nGATE FAILED: {detail}", file=sys.stderr)
        raise SystemExit(1)


def extract_sanitizer_summary(output: str) -> str:
    matches = SANITIZER_SUMMARY_RE.findall(output)
    return matches[-1].strip() if matches else ""


def verify_sanitizer_output(
    returncode: int,
    output: str,
    skip_return_code: int = 77,
) -> tuple[str, str]:
    summary = extract_sanitizer_summary(output)
    if returncode == 0:
        if not summary or not SANITIZER_ZERO_ERRORS_RE.search(summary):
            return "FAIL", summary or "missing compute-sanitizer 0-error summary"
        return "PASS", summary
    if returncode == skip_return_code:
        return "SKIP", summary or f"process exited with skip code {skip_return_code}"
    return "FAIL", summary or f"non-zero exit code {returncode}"


def evaluate_sanitizer_totals(passed: int, skipped: int, failed: int) -> bool:
    """Fail closed if any sanitizer run failed, skipped, or 0 runs passed."""
    return failed == 0 and skipped == 0 and passed > 0


def parse_runtime_families(cmake_path: Path | None = None) -> tuple[str, ...]:
    path = cmake_path or (ROOT / "CMakeLists.txt")
    if not path.is_file():
        raise RuntimeError(f"CMakeLists.txt not found at {path}")
    raw = path.read_text(encoding="utf-8", errors="replace")
    no_comments = re.sub(r"#[^\n]*", "", raw)
    m = _RUNTIME_FAMILIES_RE.search(no_comments)
    if not m:
        raise RuntimeError(f"set(SEPPIA_RUNTIME_FAMILIES ...) not found in {path}")
    fams = tuple(tok.strip('"') for tok in m.group(1).split() if tok.strip('"'))
    if not fams:
        raise RuntimeError(f"SEPPIA_RUNTIME_FAMILIES is empty in {path}")
    return fams


def reset_matrix_ledger_dir(ledger_dir: Path) -> Path:
    if ledger_dir.exists():
        shutil.rmtree(ledger_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    return ledger_dir


def write_ledger_record(ledger_dir: Path, test_name: str, record: dict) -> Path:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", test_name)
    out_path = ledger_dir / f"{safe_name}.{os.getpid()}.jsonl"
    line = json.dumps(record, sort_keys=True) + "\n"
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return out_path


_CPP_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
)
_STRICT_SEMVER_RE = re.compile(r"\A\d+\.\d+\.\d+\Z")
_STRICT_RELEASE_TAG_RE = re.compile(r"\Av(\d+\.\d+\.\d+)\Z")
_CMAKE_PROJECT_VERSION_RE = re.compile(
    r"\bproject\s*\(\s*seppia\b[^)]*\bVERSION\s+([^\s)]+)",
    re.DOTALL,
)
_HEADER_K_VERSION_RE = re.compile(r'\bk_version\s*=\s*"([^"\n]*)"')


def _strip_cpp_comments(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return tok

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, text)


def verify_project_version(
    repo_root: Path | None = None,
    *,
    expected_tag: str | None = None,
) -> str:
    """Verify exact version parity across CMakeLists.txt, include/seppia/version.h, and an optional release tag."""
    root = repo_root or ROOT
    cmake_path = root / "CMakeLists.txt"
    version_path = root / "include" / "seppia" / "version.h"
    if not cmake_path.is_file():
        raise ValueError(f"CMakeLists.txt not found at {cmake_path}")
    if not version_path.is_file():
        raise ValueError(f"include/seppia/version.h not found at {version_path}")

    cmake_clean = re.sub(r"#[^\n]*", "", cmake_path.read_text(encoding="utf-8", errors="replace"))
    m_cmake = _CMAKE_PROJECT_VERSION_RE.search(cmake_clean)
    if not m_cmake:
        raise ValueError(f"CMakeLists.txt missing project(seppia VERSION X.Y.Z ...): {cmake_path}")
    cmake_ver = m_cmake.group(1)
    if not _STRICT_SEMVER_RE.fullmatch(cmake_ver):
        raise ValueError(f"CMakeLists.txt has invalid VERSION {cmake_ver!r} (expected X.Y.Z)")

    version_clean = _strip_cpp_comments(version_path.read_text(encoding="utf-8", errors="replace"))
    m_hdr = _HEADER_K_VERSION_RE.search(version_clean)
    if not m_hdr:
        raise ValueError(f'include/seppia/version.h missing k_version = "X.Y.Z": {version_path}')
    header_ver = m_hdr.group(1)
    if not _STRICT_SEMVER_RE.fullmatch(header_ver):
        raise ValueError(f"include/seppia/version.h has invalid k_version {header_ver!r} (expected X.Y.Z)")

    if cmake_ver != header_ver:
        raise ValueError(
            f"version mismatch: CMakeLists.txt={cmake_ver!r} vs include/seppia/version.h={header_ver!r}"
        )

    if expected_tag is not None:
        tag = expected_tag[len("refs/tags/"):] if expected_tag.startswith("refs/tags/") else expected_tag
        m_tag = _STRICT_RELEASE_TAG_RE.fullmatch(tag)
        if not m_tag:
            raise ValueError(
                f"invalid release tag {expected_tag!r}: expected strict 'vX.Y.Z' or 'refs/tags/vX.Y.Z'"
            )
        tag_ver = m_tag.group(1)
        if tag_ver != cmake_ver:
            raise ValueError(
                f"release tag mismatch: tag={expected_tag!r} ({tag_ver}) != project version {cmake_ver!r}"
            )

    return cmake_ver
_UNPAREN_MINMAX_RE = re.compile(r"\b(?:min|max)\s*\(")
_CUDA_HEADER_INC_RE = re.compile(r'^\s*#\s*include\s*[<"]cuda', re.IGNORECASE)
_CUDA_ODR_MACRO_RE = re.compile(
    r"\b(?:SEPPIA_HAS_SM\d+\w*|CUDART_VERSION|CUDA_VERSION|SEPPIA_ENABLE_CUDA|SEPPIA_STATIC_CRT|_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)\b"
)
_CUDA_PP_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*\bSEPPIA_HAS_CUDA(?:_RUNTIME)?\b")
_SCOPE_TOKEN_RE = re.compile(r"\b(?:namespace|struct|class|union)\b|[{};]")


def _strip_comments_and_strings(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return '""' if tok.startswith('"') else "''"

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, text)


def scan_public_headers(include_dir: Path) -> list[str]:
    """Audit public SDK headers (include/seppia/*.h) for Windows/CUDA ABI & ODR traps."""
    if not include_dir.is_dir():
        return [f"public header directory missing: {include_dir}"]
    headers = sorted(include_dir.glob("*.h"))
    if not headers:
        return [f"no public headers found in {include_dir}"]

    errors: list[str] = []
    for hdr in headers:
        raw = hdr.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw.splitlines()
        clean = _strip_comments_and_strings(raw)
        brace_stack: list[str] = []
        pending_scope: str | None = None

        for ln, line in enumerate(clean.splitlines(), 1):
            raw_line = raw_lines[ln - 1]
            if _CUDA_HEADER_INC_RE.search(raw_line):
                errors.append(f"{hdr.name}:{ln}: public SDK header must not include CUDA headers")
            m = _CUDA_ODR_MACRO_RE.search(line)
            if m:
                errors.append(
                    f"{hdr.name}:{ln}: CUDA build-macro ({m.group(0)}) "
                    "in public SDK header causes ODR skew"
                )
            if _UNPAREN_MINMAX_RE.search(line):
                errors.append(
                    f"{hdr.name}:{ln}: unparenthesized min/max call breaks <windows.h> without NOMINMAX; "
                    "use (std::min)/(std::max)"
                )
            if _CUDA_PP_GUARD_RE.search(line):
                if "type" in brace_stack:
                    errors.append(
                        f"{hdr.name}:{ln}: SEPPIA_HAS_CUDA guard inside struct/class body; "
                        "allowed strictly on free functions"
                    )
                continue
            if line.lstrip().startswith("#"):
                continue

            scrubbed = re.sub(r"\benum\s+(?:class|struct)\b", "enum", line)
            scrubbed = re.sub(r"\btemplate\s*<[^>]*>", "", scrubbed)
            for tok in _SCOPE_TOKEN_RE.findall(scrubbed):
                if tok == "namespace":
                    pending_scope = "namespace"
                elif tok in ("struct", "class", "union"):
                    pending_scope = "type"
                elif tok == "{":
                    brace_stack.append(pending_scope or "other")
                    pending_scope = None
                elif tok == "}":
                    if brace_stack:
                        brace_stack.pop()
                    pending_scope = None
                elif tok == ";":
                    pending_scope = None

    return errors


def verify_sdk_config_crt_guard(config_path: Path) -> list[str]:
    if not config_path.is_file():
        return [f"SeppiaConfig missing: {config_path}"]
    text = config_path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    if 'SEPPIA_SDK_MSVC_CRT "MD"' not in text:
        errors.append(f'{config_path.name}: missing SEPPIA_SDK_MSVC_CRT "MD" declaration')
    if "CMAKE_MSVC_RUNTIME_LIBRARY" not in text:
        errors.append(f"{config_path.name}: missing CMAKE_MSVC_RUNTIME_LIBRARY CRT guard")
    if "CMAKE_CXX_FLAGS" not in text:
        errors.append(f"{config_path.name}: missing CMAKE_CXX_FLAGS /MT CRT guard")
    if "FATAL_ERROR" not in text:
        errors.append(f"{config_path.name}: missing FATAL_ERROR on CRT mismatch")
    if "LNK2038" not in text:
        errors.append(f"{config_path.name}: missing LNK2038 CRT mismatch diagnostic")
    if re.search(r'set\s*\(\s*SEPPIA_STATIC_CRT\s+"?(?:ON|1|TRUE)"?\s*\)', text, re.IGNORECASE):
        errors.append(f"{config_path.name}: SDK packaged with SEPPIA_STATIC_CRT=ON (/MT)")
    elif not config_path.name.endswith(".in") and not re.search(
        r'set\s*\(\s*SEPPIA_STATIC_CRT\s+"OFF"\s*\)', text
    ):
        errors.append(
            f'{config_path.name}: installed SDK config must declare set(SEPPIA_STATIC_CRT "OFF")'
        )
    return errors


UNSLOP_TRIGGER_LINES, UNSLOP_TRIGGER_SRC_FILES = 250, 5
_UNSLOP_ARCH_PREFIXES: tuple[str, ...] = ("include/seppia/", ".github/workflows/", "src/models/common/")
_AUDIT_SHA_RE = re.compile(r"\bAudit-SHA\*{0,2}:\*{0,2}\s*`?([0-9a-fA-F]{8,40})`?\b", re.IGNORECASE)
_UNSLOP_VERDICT_PREFIX = r"(?:\b(?i:verdict)[*`]{0,3}\s*:[*`]{0,3}\s*|\bBIG_CHIEF_UNSLOP[*`]{0,3}(?:\s*[:—–\-]\s*|\s+))"
_UNSLOP_APPROVE_LINE_RE = re.compile(rf"(?m)^[^\n]*{_UNSLOP_VERDICT_PREFIX}[*`]{{0,3}}APPROVE\b")
_UNSLOP_REJECT_LINE_RE = re.compile(rf"(?m)^[^\n]*{_UNSLOP_VERDICT_PREFIX}[*`]{{0,3}}REQUEST\s+CHANGES\b")


def _git_out(root: Path, *args: str) -> tuple[int, str, str]:
    p = subprocess.run(["git", *args], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


def parse_numstat_z(raw: str) -> list[tuple[str, int]]:
    toks, out, i = raw.split("\0"), [], 0
    while i < len(toks):
        tok, i = toks[i], i + 1
        if not tok:
            continue
        added, deleted, path = tok.split("\t", 2)
        if not path and i + 1 < len(toks):
            path, i = toks[i + 1], i + 2
        out.append((path, (int(added) if added.isdigit() else 0) + (int(deleted) if deleted.isdigit() else 0)))
    return out


def diff_numstat(base_ref: str, repo_root: Path | None = None) -> list[tuple[str, int]]:
    rc, out, err = _git_out(repo_root or ROOT, "diff", "--numstat", "-z", f"{base_ref}...HEAD")
    if rc != 0:
        raise ValueError(f"git diff --numstat {base_ref}...HEAD failed: {err.strip()}")
    return parse_numstat_z(out)


def check_unslop_trigger(base_ref: str, *, repo_root: Path | None = None) -> dict[str, object]:
    root = repo_root or ROOT
    entries = diff_numstat(base_ref, root)
    rc, head_out, err = _git_out(root, "rev-parse", "HEAD")
    if rc != 0:
        raise ValueError(f"git rev-parse HEAD failed: {err.strip()}")
    total_lines = sum(n for _, n in entries)
    touched_src_files = sum(1 for rel, _ in entries if rel.startswith(("src/", "include/")))
    arch_paths = [rel for rel, _ in entries if rel == "CMakeLists.txt" or rel.startswith(_UNSLOP_ARCH_PREFIXES)]
    reasons = [
        *([] if total_lines < UNSLOP_TRIGGER_LINES else [f"total_lines={total_lines} >= {UNSLOP_TRIGGER_LINES}"]),
        *([] if touched_src_files < UNSLOP_TRIGGER_SRC_FILES else [f"touched_src_files={touched_src_files} >= {UNSLOP_TRIGGER_SRC_FILES}"]),
        *([] if not arch_paths else [f"arch/api paths: {', '.join(arch_paths[:5])}"]),
    ]
    return {"triggered": bool(reasons), "reason": "; ".join(reasons), "total_lines": total_lines, "touched_src_files": touched_src_files, "head_sha": head_out.strip()}


def verify_unslop_signoff(bodies: list[str], head_sha: str) -> tuple[bool, str]:
    sha = head_sha.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{8,40}", sha):
        return False, f"invalid head SHA {head_sha!r}"
    for body in bodies:
        if (
            body
            and re.search(r"\bBIG_CHIEF_UNSLOP\b", body)
            and _UNSLOP_APPROVE_LINE_RE.search(body)
            and not _UNSLOP_REJECT_LINE_RE.search(body)
        ):
            for m in _AUDIT_SHA_RE.finditer(body):
                if sha.startswith(m.group(1).lower()):
                    return True, f"BIG_CHIEF_UNSLOP APPROVE verified for Audit-SHA: {m.group(1)}"
    return (
        False,
        f"missing BIG_CHIEF_UNSLOP APPROVE review/comment with Audit-SHA matching {sha[:8]} ({sha}); "
        "submit a PR review (e.g. `gh pr review --comment`) to retrigger automatically",
    )


def _parse_signoff_bodies(raw: str) -> list[str]:
    bodies: list[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            val = json.loads(s)
        except json.JSONDecodeError:
            bodies.append(ln)
        else:
            if isinstance(val, str):
                bodies.append(val)
    return bodies


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared fail-closed verification gate primitives for seppia")
    for flag in ("--check-version", "--check-unslop-trigger", "--verify-unslop-signoff"):
        ap.add_argument(flag, action="store_true")
    for flag in ("--tag", "--base", "--sha"):
        ap.add_argument(flag, default=None)
    args = ap.parse_args(argv)
    try:
        if args.check_version:
            print(verify_project_version(ROOT, expected_tag=args.tag))
            return 0
        if args.check_unslop_trigger:
            if not args.base:
                ap.error("--base is required")
            print(json.dumps(check_unslop_trigger(args.base), sort_keys=True))
            return 0
        if args.verify_unslop_signoff:
            if not args.sha:
                ap.error("--sha is required")
            ok, msg = verify_unslop_signoff(_parse_signoff_bodies(sys.stdin.read()), args.sha)
            print(msg, file=sys.stdout if ok else sys.stderr)
            return 0 if ok else 1
        ap.error("specify --check-version, --check-unslop-trigger, or --verify-unslop-signoff")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
