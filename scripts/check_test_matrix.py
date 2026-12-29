#!/usr/bin/env python3
"""Two-stage portable matrix completeness gate (Stage-1 --static, Stage-2 --verify-ledger)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402

ROOT = gc.ROOT

ALL_KNOWN_AXES: frozenset[str] = frozenset(
    {"M1", "M2", "M3", "M4", "M4_static", "M5", "M6", "M6_draft", "M6_mt", "M7", "M8", "M9", "M10"}
)

CPP_EXTS = frozenset({".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".c"})
_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
)
_STRING_LIT_RE = re.compile(r'^(?:"(?:\\.|[^"\\\n])*"\s*)+$')

# Matches all 5 perf-note APIs:
#   1. perf::state().note(...)
#   2. perf::state().note_engine(...)
#   3. EnginePerf::note_engine(...) / *.note_engine(...)
#   4. record_worker_note(...)
#   5. record_note(...)
_PERF_NOTE_CALL_RE = re.compile(
    r"\b(?:"
    r"(?:perf::state\s*\(\s*\)|[A-Za-z_]\w*)\s*(?:\.|->)\s*(?:note_engine|note|record_worker_note|record_note)"
    r"|EnginePerf::note_engine"
    r"|RequestScope::record_note"
    r"|(?<![.:>])record_worker_note"
    r"|(?<![.:>])record_note"
    r")\s*\("
)

# Exact internal forwarding helpers that accept a const char* tag forwarded from literal call sites.
_PERF_NOTE_FORWARDERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("src/cuda/buffer.cpp", "perf_key"),
        ("src/cuda/graph_cache.h", "fallback_note_tag"),
        ("src/models/common/step.cpp", "telemetry.fallback_note_tag"),
        ("src/weights/host_table.cpp", "clamp_note_key"),
        ("src/weights/host_table.cpp", "alloc_fail_note"),
        ("src/models/inkling2/forward.cpp", "fallback_note"),
    }
)

# Forwarding helper call patterns to also extract their callers' literal perf-note tags.
_FORWARDER_CALL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\breplay_or_emit\s*\("), 4),
    (re.compile(r"\bplan_host_table_cache_bytes\s*\("), 3),
    (re.compile(r"\benable_direct_io\s*\("), 1),
)

_RAW_ADD_TEST_RE = re.compile(r"\badd_test\s*\(")
_SEPPIA_ADD_TEST_RE = re.compile(r"\bseppia_add_test\s*\(([^)]*)\)", re.DOTALL)
_ARCH_FAMILY_ENUM_RE = re.compile(r"enum\s+class\s+ArchFamily\b[^{]*\{([^}]*)\}", re.DOTALL)
_ROUTE_ID_ENUM_RE = re.compile(r"enum\s+class\s+RouteId\b[^{]*\{([^}]*)\}", re.DOTALL)
_ROUTE_ENTRY_RE = re.compile(
    r"\{\s*RouteId::([A-Za-z_]\w*)\s*,\s*\"([^\"]+)\"\s*,\s*PathMatch::([A-Za-z_]\w*)\s*,"
    r"\s*([^,]+),\s*([A-Za-z0-9_| \t\n]+),\s*AuthMode::([A-Za-z_]\w*)\s*,"
    r"\s*ExecLane::([A-Za-z_]\w*)",
    re.DOTALL,
)
_CLI_COMMANDS_RE = re.compile(r"k_commands\s*\{\s*\{([\s\S]*?)\}\s*\}\s*;")
_CLI_CMD_ITEM_RE = re.compile(r'\{\s*"([A-Za-z0-9_-]+)"\s*,')
_STRUCT_OPTIONS_RE = re.compile(r"\bstruct\s+Options\s*\{([\s\S]*?)\n\};")
_OPTION_FIELD_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:=[^;]*|\{[^;]*\})?\s*;")
_LEGACY_ROUTE_HELPERS: tuple[str, ...] = (
    "is_mode_a_public_path",
    "is_mode_b_public_path",
    "is_mode_b_admin_path",
    "is_public_post_path",
    "allowed_public_methods",
    "allowed_admin_methods",
    "public_route_needs_key",
    "is_admin_route",
    "admin_path_needs_key",
    "protocol_for_path",
)
_RAW_ROUTE_CMP_RE = re.compile(r'\b(?:req\.path|req_path|path|p)\s*==\s*"/')
_SEED_LINE_RE = re.compile(r"^[A-Za-z0-9_.-]+\s+0x[0-9a-fA-F]+\s+[A-Za-z0-9_.:=-]+\s+[A-Za-z0-9_#.:/-]+$")
_DEFAULT_LABEL_RE = re.compile(r"\bdefault\s*:")
_GPU_PROFILE_SM_RE = re.compile(r'"(sm_\d+[af]?)"')
_CUPTI_LEDGER_FILENAME_RE = re.compile(r"^cupti(?:_[A-Za-z0-9_.-]+)?\.\d+\.jsonl$")
_REQUIRED_GPU_PROFILE_ARCHS: frozenset[str] = frozenset(
    {"sm_80", "sm_86", "sm_87", "sm_89", "sm_120", "sm_120a", "sm_121"}
)
_LEGACY_L0_HEADERS: tuple[str, ...] = (
    "tests/l0/l0_common.h",
    "tests/l0/test_gpu_utils.h",
    "tests/l0/l0_quant_helpers.h",
)
_FUZZ_TARGET_RE = re.compile(
    r'SEPPIA_FUZZ_TARGET\s*\(\s*([A-Za-z_]\w*)\s*,\s*"([^"]+)"\s*,\s*([A-Za-z_]\w*)\s*\)'
)
_FAULT_POINTS: tuple[str, ...] = (
    "vram_oom",
    "host_pin_oom",
    "disk_enospc",
    "disk_eio",
    "disk_torn_write",
    "disk_eacces_unlink",
    "dma_stream_throw",
    "http_midstream_rst",
    "lora_load_oom",
    "clock_jump",
    "cuda_device_lost",
    "cuda_watchdog_timeout",
)


def strip_cpp_comments_keep_strings(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return tok

    return _COMMENT_OR_STR_RE.sub(_repl, text)


def _split_call_args(text: str, open_paren_end: int) -> tuple[list[str], int]:
    """Parse balanced C++ call arguments starting right after '('."""
    args: list[str] = []
    depth_p = 1
    depth_b = 0
    depth_k = 0
    in_str: str | None = None
    start = open_paren_end
    i = open_paren_end
    n = len(text)
    while i < n and depth_p > 0:
        ch = text[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
            if depth_p == 0:
                args.append(text[start:i].strip())
                return args, i + 1
        elif ch == "{":
            depth_b += 1
        elif ch == "}" and depth_b > 0:
            depth_b -= 1
        elif ch == "[":
            depth_k += 1
        elif ch == "]" and depth_k > 0:
            depth_k -= 1
        elif ch == "," and depth_p == 1 and depth_b == 0 and depth_k == 0:
            args.append(text[start:i].strip())
            start = i + 1
        i += 1
    return args, i


def _extract_string_literal(expr: str) -> str | None:
    s = expr.strip()
    if not _STRING_LIT_RE.match(s):
        return None
    parts = re.findall(r'"((?:\\.|[^"\\\n])*)"', s)
    return "".join(parts) if parts else None


def _is_declaration_prefix(text: str, start: int) -> bool:
    prefix = text[max(0, start - 64) : start].rstrip()
    return bool(re.search(r"\b(?:void|bool|auto|virtual|static|inline|override)\s*$", prefix))


def extract_perf_note_tags_from_text(raw_text: str, rel: str = "") -> tuple[set[str], list[str]]:
    """Extract literal perf-note tags and non-literal violations from one C++ source string."""
    tags: set[str] = set()
    violations: list[str] = []
    clean = strip_cpp_comments_keep_strings(raw_text)

    for m in _PERF_NOTE_CALL_RE.finditer(clean):
        if _is_declaration_prefix(clean, m.start()):
            continue
        args, _ = _split_call_args(clean, m.end())
        if len(args) < 2:
            continue
        tag_arg = args[0].strip()
        lit = _extract_string_literal(tag_arg)
        if lit is not None:
            if not lit:
                ln = clean.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{ln}: empty perf-note tag literal in {m.group(0).strip()}")
            else:
                tags.add(lit)
        elif (rel, tag_arg) in _PERF_NOTE_FORWARDERS:
            continue
        else:
            ln = clean.count("\n", 0, m.start()) + 1
            violations.append(
                f"{rel}:{ln}: non-literal perf-note tag '{tag_arg}' in {m.group(0).strip()}"
            )

    for pat, arg_idx in _FORWARDER_CALL_PATTERNS:
        for m in pat.finditer(clean):
            if _is_declaration_prefix(clean, m.start()):
                continue
            args, _ = _split_call_args(clean, m.end())
            if len(args) > arg_idx:
                lit = _extract_string_literal(args[arg_idx])
                if lit:
                    tags.add(lit)
            elif pat.pattern.startswith(r"\bplan_host_table_cache_bytes") and len(args) == 4:
                lit = _extract_string_literal(args[2])
                if lit:
                    tags.add(lit)

    return tags, violations


def extract_perf_notes(repo_root: Path) -> tuple[set[str], list[str]]:
    """Extract all literal perf-note tags and report any non-literal tag violations."""
    tags: set[str] = set()
    violations: list[str] = []

    for sub in ("src", "include"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in CPP_EXTS:
                continue
            rel = path.relative_to(repo_root).as_posix()
            if rel in ("src/core/perf.h", "src/core/perf.cpp"):
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
            file_tags, file_violations = extract_perf_note_tags_from_text(raw, rel)
            tags.update(file_tags)
            violations.extend(file_violations)

    return tags, violations


def extract_arch_families(repo_root: Path) -> set[str]:
    model_h = repo_root / "src" / "models" / "common" / "model.h"
    if not model_h.is_file():
        return set()
    clean = strip_cpp_comments_keep_strings(model_h.read_text(encoding="utf-8", errors="replace"))
    m = _ARCH_FAMILY_ENUM_RE.search(clean)
    if not m:
        return set()
    out: set[str] = set()
    for raw_item in m.group(1).split(","):
        tok = raw_item.split("=", 1)[0].strip()
        if tok and tok != "unknown":
            out.add(tok)
    return out


def extract_sm_archs(repo_root: Path) -> set[str]:
    presets = repo_root / "CMakePresets.json"
    if not presets.is_file():
        return set()
    doc = json.loads(presets.read_text(encoding="utf-8"))
    archs: set[str] = set()
    for cfg in doc.get("configurePresets", []):
        cv = cfg.get("cacheVariables") or {}
        raw = str(cv.get("CMAKE_CUDA_ARCHITECTURES", ""))
        for tok in raw.split(";"):
            t = tok.strip()
            if t:
                archs.add(f"sm_{t}")
    return archs


def extract_gpu_profile_archs(repo_root: Path) -> set[str]:
    gp = repo_root / "tests" / "common" / "gpu_profiles.h"
    if not gp.is_file():
        return set()
    clean = strip_cpp_comments_keep_strings(gp.read_text(encoding="utf-8", errors="replace"))
    return set(_GPU_PROFILE_SM_RE.findall(clean))


def check_m2_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    enum_header_checks: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "include/seppia/types.h",
            (
                "k_activation_count",
            ),
        ),
        (
            "include/seppia/weights.h",
            (
                "k_quant_format_count",
                "k_dense_format_count",
                "k_expert_format_count",
                "k_vision_format_count",
                "k_dense_layout_count",
                "k_expert_layout_count",
                "k_gate_up_layout_count",
                "k_exl3_codebook_count",
                "QuantCap",
                "format_spec",
            ),
        ),
        ("src/weights/io/wire_type.h", ("k_storage_count",)),
        ("include/seppia/gpu.h", ("is_supported",)),
        ("include/seppia/mem.h", ("parse_vision",)),
        ("include/seppia/kv.h", ("k_format_count",)),
        ("include/seppia/spec.h", ("k_kind_count",)),
    )
    for rel, required_syms in enum_header_checks:
        hp = repo_root / rel
        if not hp.is_file():
            errors.append(f"M2: missing header {rel}")
            continue
        clean = strip_cpp_comments_keep_strings(hp.read_text(encoding="utf-8", errors="replace"))
        if _DEFAULT_LABEL_RE.search(clean):
            errors.append(f"M2: {rel} contains 'default:' label (contract switches must be exhaustive)")
        if "static_assert" not in clean:
            errors.append(f"M2: {rel} missing enum contiguity static_assert")
        for sym in required_syms:
            if sym not in clean:
                errors.append(f"M2: {rel} missing single-source enum symbol '{sym}'")

    gp_archs = extract_gpu_profile_archs(repo_root)
    if not gp_archs:
        errors.append("M2: tests/common/gpu_profiles.h missing or defines 0 SM profiles")
    else:
        missing_req = sorted(_REQUIRED_GPU_PROFILE_ARCHS - gp_archs)
        if missing_req:
            errors.append(f"M2: tests/common/gpu_profiles.h missing required SM profile(s): {missing_req}")
        preset_archs = extract_sm_archs(repo_root)
        missing_presets = sorted(preset_archs - gp_archs)
        if missing_presets:
            errors.append(
                f"M2: tests/common/gpu_profiles.h missing CMakePresets.json SM arch(s): {missing_presets}"
            )

    presets_path = repo_root / "CMakePresets.json"
    if not presets_path.is_file():
        errors.append("M2: CMakePresets.json missing")
    else:
        doc = json.loads(presets_path.read_text(encoding="utf-8"))
        cfg_names = {c.get("name") for c in doc.get("configurePresets", []) if isinstance(c, dict)}
        if "gpu-cov" not in cfg_names:
            errors.append("M2: CMakePresets.json missing 'gpu-cov' configurePreset")

    if not (repo_root / "tools" / "cupti_kernel_ledger.cpp").is_file():
        errors.append("M2: tools/cupti_kernel_ledger.cpp missing")

    cmake_path = repo_root / "CMakeLists.txt"
    if cmake_path.is_file():
        tests = extract_cmake_tests(cmake_path.read_text(encoding="utf-8", errors="replace"))
        host_t = tests.get("weights_quant_contract")
        if not host_t or "cpu" not in host_t["labels"]:
            errors.append("M2: weights_quant_contract (-L cpu) not registered via seppia_add_test")
        kern_t = tests.get("quant_kernel_contract")
        if not kern_t or "l0" not in kern_t["labels"]:
            errors.append("M2: quant_kernel_contract (-L l0) not registered via seppia_add_test")

    if not (repo_root / "tests" / "cpu" / "weights" / "quant_contract.cpp").is_file():
        errors.append("M2: tests/cpu/weights/quant_contract.cpp missing")
    if not (repo_root / "tests" / "l0" / "kernels" / "quant_kernel_contract.cpp").is_file():
        errors.append("M2: tests/l0/kernels/quant_kernel_contract.cpp missing")

    return errors


def check_m6_draft_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    draft_h = repo_root / "include" / "seppia" / "spec.h"
    if not draft_h.is_file():
        return ["M6_draft: include/seppia/spec.h missing"]
    clean = strip_cpp_comments_keep_strings(draft_h.read_text(encoding="utf-8", errors="replace"))
    for sym in ("enum class Kind", "k_kind_names", "k_kind_count"):
        if sym not in clean:
            errors.append(f"M6_draft: include/seppia/spec.h missing '{sym}'")
    host_c = repo_root / "tests" / "cpu" / "weights" / "quant_contract.cpp"
    if not host_c.is_file() or "k_kind_count" not in host_c.read_text(encoding="utf-8", errors="replace"):
        errors.append("M6_draft: tests/cpu/weights/quant_contract.cpp must exhaustively check spec::Kind")
    return errors


def load_cupti_ledger(cupti_dir: Path) -> tuple[dict[str, int], list[str]]:
    errors: list[str] = []
    launched: dict[str, int] = {}
    if not cupti_dir.is_dir():
        return launched, [f"CUPTI ledger directory does not exist: {cupti_dir}"]
    files = sorted(
        p for p in cupti_dir.iterdir() if p.is_file() and _CUPTI_LEDGER_FILENAME_RE.match(p.name)
    )
    if not files:
        return launched, [f"no cupti.<pid>.jsonl files found in {cupti_dir}"]
    for fp in files:
        for idx, raw_ln in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not raw_ln.strip():
                continue
            try:
                obj = json.loads(raw_ln)
            except json.JSONDecodeError as exc:
                errors.append(f"{fp.name}:{idx}: invalid JSON ({exc})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{fp.name}:{idx}: CUPTI entry must be an object")
                continue
            name = obj.get("kernel")
            count = obj.get("launches")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{fp.name}:{idx}: empty/non-string kernel name")
                continue
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                errors.append(f"{fp.name}:{idx}: launches must be int >= 1 (got {count!r})")
                continue
            launched[name] = launched.get(name, 0) + count
    if not launched and not errors:
        errors.append(f"CUPTI ledger directory '{cupti_dir}' recorded 0 launched kernels")
    return launched, errors


def extract_cuobjdump_kernels_for_sm(
    binary_paths: list[Path],
    sm_arch: str,
    cuobjdump_bin: str = "cuobjdump",
) -> set[str]:
    kernels: set[str] = set()
    cur_arch: str | None = None
    arch_re = re.compile(r"^\s*arch\s*=\s*(sm_\d+[af]?)\b")
    fn_re = re.compile(r"^\s*Function\s+([^\s:]+)\s*:")
    for bp in binary_paths:
        proc = subprocess.run(
            [cuobjdump_bin, "--dump-resource-usage", str(bp)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"cuobjdump failed on {bp} (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        cur_arch = None
        for line in proc.stdout.splitlines():
            am = arch_re.match(line)
            if am:
                cur_arch = am.group(1)
                continue
            if cur_arch == sm_arch:
                fm = fn_re.match(line)
                if fm:
                    kernels.add(fm.group(1))
    return kernels


def verify_cupti_ledger(
    cupti_dir: Path,
    reachable_for_sm: set[str],
    sm_arch: str,
) -> tuple[bool, dict, list[str]]:
    launched, errors = load_cupti_ledger(cupti_dir)
    if not reachable_for_sm:
        errors.append(f"CUPTI verification has 0 reachable cuobjdump kernels for {sm_arch}")
    launched_set = set(launched.keys())
    missing = sorted(reachable_for_sm - launched_set)
    for k in missing:
        errors.append(f"CUPTI {sm_arch}: reachable kernel never launched: {k}")
    receipt = {
        "schema_version": 1,
        "mode": "cupti-ledger",
        "sm": sm_arch,
        "status": "PASS" if not errors else "FAIL",
        "reachable_count": len(reachable_for_sm),
        "launched_count": len(launched_set),
        "covered_count": len(reachable_for_sm & launched_set),
        "missing_count": len(missing),
        "missing_kernels": missing,
    }
    return not errors, receipt, errors


def extract_cmake_tests(cmake_text: str) -> dict[str, dict[str, object]]:
    no_comments = re.sub(r"#[^\n]*", "", cmake_text)
    tests: dict[str, dict[str, object]] = {}
    for m in _SEPPIA_ADD_TEST_RE.finditer(no_comments):
        toks = m.group(1).split()
        if len(toks) < 2:
            continue
        label, name = toks[0], toks[1]
        rest = set(toks[2:])
        labels = {label}
        if "MT" in rest:
            labels.add("mt")
        if "SANITIZER_KERNEL" in rest:
            labels.add("sanitizer_kernel")
        if "SANITIZER_LIFECYCLE" in rest:
            labels.add("sanitizer_lifecycle")
        entry = tests.setdefault(name, {"labels": set(), "tokens": []})
        entry["labels"] = set(entry["labels"]) | labels
        entry["tokens"] = [*entry["tokens"], toks]
    return tests


def extract_http_routes(repo_root: Path) -> tuple[list[str], list[dict[str, str]]]:
    routes_h = repo_root / "src" / "serve" / "routes.h"
    if not routes_h.is_file():
        return [], []
    clean = strip_cpp_comments_keep_strings(routes_h.read_text(encoding="utf-8", errors="replace"))
    enum_ids: list[str] = []
    m = _ROUTE_ID_ENUM_RE.search(clean)
    if m:
        for raw_item in m.group(1).split(","):
            tok = raw_item.split("=", 1)[0].strip()
            if tok:
                enum_ids.append(tok)
    entries: list[dict[str, str]] = []
    for rm in _ROUTE_ENTRY_RE.finditer(clean):
        entries.append(
            {
                "id": rm.group(1),
                "pattern": rm.group(2),
                "match": rm.group(3),
                "methods": " ".join(rm.group(4).split()),
                "listeners": " ".join(rm.group(5).split()),
                "auth": rm.group(6),
                "lane": rm.group(7),
            }
        )
    return enum_ids, entries


def extract_cli_commands(repo_root: Path) -> list[str]:
    main_cpp = repo_root / "src" / "cli" / "main.cpp"
    if not main_cpp.is_file():
        return []
    clean = strip_cpp_comments_keep_strings(main_cpp.read_text(encoding="utf-8", errors="replace"))
    m = _CLI_COMMANDS_RE.search(clean)
    if not m:
        return []
    return _CLI_CMD_ITEM_RE.findall(m.group(1))


def extract_options_fields(repo_root: Path) -> list[str]:
    engine_h = repo_root / "include" / "seppia" / "engine.h"
    if not engine_h.is_file():
        return []
    clean = strip_cpp_comments_keep_strings(engine_h.read_text(encoding="utf-8", errors="replace"))
    m = _STRUCT_OPTIONS_RE.search(clean)
    if not m:
        return []
    fields: list[str] = []
    for raw_line in m.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "(" in line:
            continue
        fm = _OPTION_FIELD_RE.search(line)
        if fm:
            fields.append(fm.group(1))
    return fields


def check_m3_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    routes_h = repo_root / "src" / "serve" / "routes.h"
    if not routes_h.is_file():
        errors.append("M3: src/serve/routes.h missing")
    else:
        enum_ids, entries = extract_http_routes(repo_root)
        if not enum_ids or not entries:
            errors.append("M3: src/serve/routes.h has empty RouteId enum or k_http_routes table")
        elif enum_ids != [e["id"] for e in entries]:
            errors.append(
                f"M3: src/serve/routes.h RouteId enum ({len(enum_ids)}) != k_http_routes entries ({len(entries)})"
            )

    for rel in (
        "src/serve/http.cpp",
        "src/serve/admin.cpp",
        "src/serve/auth.h",
        "src/serve/openapi.cpp",
        "src/serve/reactor.cpp",
    ):
        fp = repo_root / rel
        if not fp.is_file():
            continue
        clean = strip_cpp_comments_keep_strings(fp.read_text(encoding="utf-8", errors="replace"))
        if rel in ("src/serve/http.cpp", "src/serve/openapi.cpp", "src/serve/reactor.cpp"):
            if '#include "serve/routes.h"' not in clean:
                errors.append(f"M3: {rel} must #include \"serve/routes.h\"")
        for legacy in _LEGACY_ROUTE_HELPERS:
            if re.search(rf"\b{re.escape(legacy)}\b", clean):
                errors.append(f"M3: {rel} retains legacy route helper '{legacy}' (route via src/serve/routes.h)")
        if rel in ("src/serve/http.cpp", "src/serve/admin.cpp", "src/serve/reactor.cpp"):
            for rm in _RAW_ROUTE_CMP_RE.finditer(clean):
                ln = clean.count("\n", 0, rm.start()) + 1
                errors.append(f"M3: {rel}:{ln} compares route path string directly (switch on RouteId)")

    cmake_path = repo_root / "CMakeLists.txt"
    if cmake_path.is_file():
        cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
        cmake_clean = re.sub(r"#[^\n]*", "", cmake_raw)
        if "seppia_static_library(seppia_cli" not in cmake_clean:
            errors.append("M3: CMakeLists.txt missing pure-CPU seppia_cli library")
        tests = extract_cmake_tests(cmake_raw)
        for req_test in ("serve_route_contract", "cli_flag_contract"):
            info = tests.get(req_test)
            if not info or "cpu" not in info["labels"]:
                errors.append(f"M3: CMakeLists.txt missing seppia_add_test(cpu {req_test} ...)")

    cmds = extract_cli_commands(repo_root)
    args_cpp = repo_root / "src" / "cli" / "args.cpp"
    if not cmds:
        errors.append("M3: src/cli/main.cpp missing k_commands table")
    elif not args_cpp.is_file():
        errors.append("M3: src/cli/args.cpp missing")
    else:
        args_clean = strip_cpp_comments_keep_strings(args_cpp.read_text(encoding="utf-8", errors="replace"))
        if "all_command_schemas(" not in args_clean:
            errors.append("M3: src/cli/args.cpp missing all_command_schemas()")
        for cmd in cmds:
            if f'"{cmd}"' not in args_clean:
                errors.append(f"M3: subcommand '{cmd}' from main.cpp missing from all_command_schemas()")

    opt_fields = extract_options_fields(repo_root)
    flag_contract = repo_root / "tests" / "cpu" / "cli" / "flag_contract.cpp"
    if not flag_contract.is_file():
        errors.append("M3: tests/cpu/cli/flag_contract.cpp missing")
    elif opt_fields:
        fc_clean = strip_cpp_comments_keep_strings(flag_contract.read_text(encoding="utf-8", errors="replace"))
        for fld in opt_fields:
            if f'"{fld}"' not in fc_clean:
                errors.append(
                    f"M3: seppia::Options field '{fld}' is not bound or listed in tests/cpu/cli/flag_contract.cpp"
                )

    route_contract = repo_root / "tests" / "cpu" / "serve" / "route_contract.cpp"
    if not route_contract.is_file():
        errors.append("M3: tests/cpu/serve/route_contract.cpp missing")

    return errors


def check_m7_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    _, entries = extract_http_routes(repo_root)
    if not entries:
        errors.append("M7: cannot verify route AuthMode (src/serve/routes.h empty or missing)")
    else:
        for e in entries:
            if e["auth"] not in ("none", "public_key", "admin_key"):
                errors.append(f"M7: route '{e['pattern']}' has invalid AuthMode '{e['auth']}'")
            if e["listeners"] == "k_admin_mode_b" and e["pattern"] != "/admin" and e["auth"] != "admin_key":
                errors.append(
                    f"M7: admin-only route '{e['pattern']}' must require AuthMode::admin_key (got {e['auth']})"
                )

    admin_cpp = repo_root / "src" / "serve" / "admin.cpp"
    if admin_cpp.is_file():
        adm_text = strip_cpp_comments_keep_strings(admin_cpp.read_text(encoding="utf-8", errors="replace"))
        if "resolve_lora_path(" not in adm_text:
            errors.append("M7: src/serve/admin.cpp missing resolve_lora_path() path-jail")

    route_contract = repo_root / "tests" / "cpu" / "serve" / "route_contract.cpp"
    if not route_contract.is_file():
        errors.append("M7: tests/cpu/serve/route_contract.cpp missing")
    else:
        rc_text = strip_cpp_comments_keep_strings(route_contract.read_text(encoding="utf-8", errors="replace"))
        if "lora_dir_path_jail" not in rc_text or "auth_and_listener" not in rc_text:
            errors.append("M7: tests/cpu/serve/route_contract.cpp missing auth/listener or lora_dir_path_jail checks")

    flag_contract = repo_root / "tests" / "cpu" / "cli" / "flag_contract.cpp"
    if not flag_contract.is_file():
        errors.append("M7: tests/cpu/cli/flag_contract.cpp missing")
    else:
        fc_text = strip_cpp_comments_keep_strings(flag_contract.read_text(encoding="utf-8", errors="replace"))
        if "cache_isolation" not in fc_text:
            errors.append("M7: tests/cpu/cli/flag_contract.cpp missing cache_isolation checks")

    return errors


def build_static_expected_ledger(
    repo_root: Path, axes: set[str]
) -> tuple[set[str] | None, set[tuple[str, str, str]] | None]:
    expected_bins: set[str] = set()
    expected_cells: set[tuple[str, str, str]] = set()
    _, routes = extract_http_routes(repo_root)
    cmds = extract_cli_commands(repo_root)
    opt_fields = extract_options_fields(repo_root)

    if "M3" in axes:
        expected_bins.update({"serve_route_contract", "cli_flag_contract"})
        for r in routes:
            expected_cells.add(("M3", r["pattern"], "mode_a_b_contract"))
        for cmd in cmds:
            expected_cells.add(("M3", f"cmd:{cmd}", "schema_full_sweep"))
        for fld in opt_fields:
            expected_cells.add(("M3", f"option:{fld}", "options_ratchet"))
    if "M7" in axes:
        expected_bins.update({"serve_route_contract", "cli_flag_contract"})
        for r in routes:
            expected_cells.add(("M7", r["pattern"], "auth_and_listener"))
        expected_cells.add(("M7", "/admin/lora/load", "lora_dir_path_jail"))
        expected_cells.add(("M7", "cache_isolation", "off_conflicts_reject"))

    return (expected_bins or None), (expected_cells or None)


def check_m8_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    targets_cmake = repo_root / "cmake" / "SeppiaTargets.cmake"
    if not cmake_path.is_file():
        return ["M8: CMakeLists.txt missing"]
    if not targets_cmake.is_file():
        errors.append("M8: cmake/SeppiaTargets.cmake missing")
        targets_text = ""
    else:
        targets_text = targets_cmake.read_text(encoding="utf-8", errors="replace")
        for kw in ("MT", "SANITIZER_KERNEL", "SANITIZER_LIFECYCLE", "TIMEOUT", "RUN_SERIAL"):
            if kw not in targets_text:
                errors.append(f"M8: cmake/SeppiaTargets.cmake seppia_add_test missing keyword '{kw}'")

    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    cmake_clean = re.sub(r"#[^\n]*", "", cmake_raw)

    # Zero raw add_test() in CMakeLists.txt
    for m in _RAW_ADD_TEST_RE.finditer(cmake_clean):
        ln = cmake_clean.count("\n", 0, m.start()) + 1
        errors.append(f"M8: CMakeLists.txt:{ln} uses raw add_test(); route through seppia_add_test")

    # MSVC /we4062 (CXX + CUDA -Xcompiler) and GCC/Clang -Werror=switch
    if "/we4062" not in cmake_clean:
        errors.append("M8: CMakeLists.txt seppia_apply_warnings missing MSVC /we4062")
    if not re.search(r"-Xcompiler=[^\n\"]*/we4062", cmake_clean):
        errors.append("M8: CMakeLists.txt seppia_apply_warnings missing CUDA -Xcompiler=.../we4062")
    if "-Werror=switch" not in cmake_clean:
        errors.append("M8: CMakeLists.txt seppia_apply_warnings missing -Werror=switch")

    # Runtime families dynamic extraction & 1:1 probe.cpp + ArchFamily check
    try:
        rt_families = gc.parse_runtime_families(cmake_path)
    except RuntimeError as exc:
        errors.append(f"M8: {exc}")
        rt_families = ()
    arch_families = extract_arch_families(repo_root)
    for fam in rt_families:
        probe = repo_root / "src" / "models" / fam / "probe.cpp"
        if not probe.is_file():
            errors.append(f"M8: runtime family '{fam}' missing src/models/{fam}/probe.cpp")
        if arch_families and fam not in arch_families:
            errors.append(f"M8: runtime family '{fam}' missing from ArchFamily enum in model.h")

    # Test relabeling checks (nn_ctx / nn_ctx_exactness_invariants pure-host; core_cuda_memory / tier_auto_pin_note l0)
    tests = extract_cmake_tests(cmake_raw)
    for pure_host_test in ("nn_ctx", "nn_ctx_exactness_invariants"):
        info = tests.get(pure_host_test)
        if not info:
            errors.append(f"M8: test '{pure_host_test}' not registered via seppia_add_test")
        else:
            has_core_host = any(
                ("seppia_core" in toks or "seppia_nn_dispatch" in toks)
                for toks in info["tokens"]
            )
            if not has_core_host or "cpu" not in info["labels"]:
                errors.append(
                    f"M8: test '{pure_host_test}' must have pure-host seppia_core -L cpu registration"
                )
    for l0_relabel in ("core_cuda_memory", "tier_auto_pin_note"):
        info = tests.get(l0_relabel)
        if not info:
            errors.append(f"M8: test '{l0_relabel}' not registered via seppia_add_test")
        elif "l0" not in info["labels"] or "cpu" in info["labels"]:
            errors.append(
                f"M8: test '{l0_relabel}' must be labeled 'l0' (not 'cpu'), got {sorted(info['labels'])}"
            )

    # Single NVCC-free L0 harness + legacy headers deleted
    harness = repo_root / "tests" / "common" / "l0_harness.h"
    if not harness.is_file():
        errors.append("M8: tests/common/l0_harness.h missing")
    else:
        h_text = harness.read_text(encoding="utf-8", errors="replace")
        gpu_sup = repo_root / "tests" / "common" / "gpu_support.h"
        combined_text = h_text + ("\n" + gpu_sup.read_text(encoding="utf-8", errors="replace") if gpu_sup.is_file() else "")
        for sym in ("uninit(", "zeroed(", "guarded(", "require_gpu(", "run_gpu("):
            if sym not in combined_text:
                errors.append(f"M8: tests/common/l0_harness.h (or included gpu_support.h) missing required API '{sym}'")
    for legacy in _LEGACY_L0_HEADERS:
        if (repo_root / legacy).exists():
            errors.append(f"M8: legacy L0 header '{legacy}' still exists (must be folded into l0_harness.h)")

    # Regression seed bank
    seeds = repo_root / "tests" / "regressions" / "seeds.txt"
    if not seeds.is_file():
        errors.append("M8: tests/regressions/seeds.txt missing")
    else:
        valid_seeds = 0
        for idx, line in enumerate(seeds.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not _SEED_LINE_RE.match(s):
                errors.append(f"M8: tests/regressions/seeds.txt:{idx} malformed seed entry: {s!r}")
            else:
                valid_seeds += 1
        if valid_seeds == 0:
            errors.append("M8: tests/regressions/seeds.txt contains 0 regression seed entries")

    # Shared gate_contract.py wiring
    gate_contract_py = repo_root / "scripts" / "gate_contract.py"
    if not gate_contract_py.is_file():
        errors.append("M8: scripts/gate_contract.py missing")
    for consumer in ("scripts/premerge_gate.py", "scripts/check_cuda_sanitizers.py", "scripts/check_sdk_install.py"):
        cp = repo_root / consumer
        if not cp.is_file() or "gate_contract" not in cp.read_text(encoding="utf-8", errors="replace"):
            errors.append(f"M8: {consumer} must import shared scripts/gate_contract.py")

    for hdr_err in gc.scan_public_headers(repo_root / "include" / "seppia"):
        errors.append(f"M8: {hdr_err}")
    for cfg_err in gc.verify_sdk_config_crt_guard(repo_root / "cmake" / "SeppiaConfig.cmake.in"):
        errors.append(f"M8: {cfg_err}")
    for token in (
        "SEPPIA_STATIC_CRT",
        "CMAKE_MSVC_RUNTIME_LIBRARY",
        "CMAKE_CUDA_RUNTIME_LIBRARY",
        "CUDA::cudart_static",
        "_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR",
    ):
        if token not in cmake_clean:
            errors.append(f"M8: CMakeLists.txt missing Windows/SDK ABI token '{token}'")
    if not re.search(
        r"if\s*\(\s*SEPPIA_STATIC_CRT\s*\)\s*add_compile_definitions\s*\(\s*_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR\s*\)",
        cmake_clean,
    ):
        errors.append(
            "M8: CMakeLists.txt must gate _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR strictly under if(SEPPIA_STATIC_CRT)"
        )
    sdk_abi_info = tests.get("sdk_headers_abi")
    if not sdk_abi_info or "cpu" not in sdk_abi_info["labels"]:
        errors.append("M8: test 'sdk_headers_abi' must be registered via seppia_add_test(cpu ...)")
    cuda_wf = repo_root / ".github" / "workflows" / "cuda-compile.yml"
    if not cuda_wf.is_file():
        errors.append("M8: .github/workflows/cuda-compile.yml missing")
    else:
        wf_text = cuda_wf.read_text(encoding="utf-8", errors="replace")
        for token in ("windows-cuda:", "cu134", "SEPPIA_STATIC_CRT", "dumpbin"):
            if token not in wf_text:
                errors.append(
                    f"M8: .github/workflows/cuda-compile.yml missing Windows CUDA CI coverage token '{token}'"
                )

    return errors


def check_m5_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return ["M5: CMakeLists.txt missing"]
    tests = extract_cmake_tests(cmake_path.read_text(encoding="utf-8", errors="replace"))
    for req_test in ("seppia_vopr", "soak_7day_virtual_clock"):
        info = tests.get(req_test)
        if not info or "cpu" not in info["labels"]:
            errors.append(f"M5: test '{req_test}' must be registered via seppia_add_test(cpu ...)")
    cbmc_py = repo_root / "scripts" / "prove_memory_layout.py"
    if not cbmc_py.is_file() or "EXPECTED_CLAIMS" not in cbmc_py.read_text(encoding="utf-8", errors="replace"):
        errors.append("M5: scripts/prove_memory_layout.py missing dynamic EXPECTED_CLAIMS")

    # C3 Stage-1: state enum contiguity static_asserts, C3 perf-note tags, VOPR-KV-01..14.
    kv_state_h = repo_root / "src" / "engine" / "kv_state.h"
    if not kv_state_h.is_file():
        errors.append("M5: src/engine/kv_state.h missing")
    else:
        kv_h = strip_cpp_comments_keep_strings(kv_state_h.read_text(encoding="utf-8", errors="replace"))
        for sym in ("PageState", "BlockState", "ReuseMissReason"):
            if f"static_assert(static_cast<uint8_t>({sym}::" not in kv_h:
                errors.append(f"M5: src/engine/kv_state.h missing contiguity static_assert for {sym}")

    c3_tags = (
        "tier_disk_enospc",
        "tier_disk_io_error",
        "tier_checksum_corrupt",
        "tier_metadata_mismatch",
        "tier_bg_park_oversize",
        "tier_tombstone_quarantined",
        "kv_vmm_shrink_rollback",
    )
    src_tags, _ = extract_perf_notes(repo_root)
    tests_text = ""
    tests_dir = repo_root / "tests"
    if tests_dir.is_dir():
        for tp in sorted(tests_dir.rglob("*.cpp")):
            tests_text += tp.read_text(encoding="utf-8", errors="replace")
    for tag in c3_tags:
        if tag not in src_tags:
            errors.append(f"M5: C3 perf-note tag '{tag}' missing from src/")
        if f'"{tag}"' not in tests_text:
            errors.append(f"M5: C3 perf-note tag '{tag}' is not referenced in tests/")

    vopr_cpp = repo_root / "tests" / "cpu" / "engine" / "seppia_vopr.cpp"
    if vopr_cpp.is_file():
        vopr_text = vopr_cpp.read_text(encoding="utf-8", errors="replace")
        for idx in range(1, 15):
            inv = f"VOPR-KV-{idx:02d}"
            if inv not in vopr_text:
                errors.append(f"M5: tests/cpu/engine/seppia_vopr.cpp missing {inv}")
    soak_cpp = repo_root / "tests" / "cpu" / "engine" / "soak_7day_virtual_clock.cpp"
    if soak_cpp.is_file():
        soak_text = soak_cpp.read_text(encoding="utf-8", errors="replace")
        if "VOPR-KV-13" not in soak_text:
            errors.append("M5: tests/cpu/engine/soak_7day_virtual_clock.cpp missing VOPR-KV-13")
    return errors


def check_m6_mt_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return ["M6_mt: CMakeLists.txt missing"]
    tests = extract_cmake_tests(cmake_path.read_text(encoding="utf-8", errors="replace"))
    info = tests.get("seppia_vopr_mt")
    if not info or "cpu" not in info["labels"] or "mt" not in info["labels"]:
        errors.append("M6_mt: test 'seppia_vopr_mt' must be registered with 'cpu' and 'mt' labels")
    return errors


def check_m9_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    reg = repo_root / "tests" / "fuzz" / "fuzz_registry.inc"
    if not reg.is_file():
        return ["M9: tests/fuzz/fuzz_registry.inc missing"]
    entries = _FUZZ_TARGET_RE.findall(reg.read_text(encoding="utf-8", errors="replace"))
    if len(entries) < 13:
        errors.append(f"M9: tests/fuzz/fuzz_registry.inc has {len(entries)} targets (expected >= 13)")
    seen: set[str] = set()
    for tid, cdir, _ in entries:
        if tid in seen:
            errors.append(f"M9: duplicate fuzz target '{tid}' in fuzz_registry.inc")
        seen.add(tid)
        seed_dir = repo_root / "tests" / "fuzz" / "corpus" / cdir
        if not seed_dir.is_dir():
            errors.append(f"M9: missing corpus directory tests/fuzz/corpus/{cdir} for target '{tid}'")
            continue
        files = [p for p in seed_dir.iterdir() if p.is_file()]
        valid = [p for p in files if p.name.startswith("valid_")]
        adv = [p for p in files if not p.name.startswith("valid_")]
        if len(valid) < 1:
            errors.append(f"M9: fuzz target '{tid}' ({cdir}) needs >= 1 valid_* seed, found {len(valid)}")
        if len(adv) < 3:
            errors.append(f"M9: fuzz target '{tid}' ({cdir}) needs >= 3 adversarial seeds, found {len(adv)}")
    cmake_path = repo_root / "CMakeLists.txt"
    if cmake_path.is_file():
        tests = extract_cmake_tests(cmake_path.read_text(encoding="utf-8", errors="replace"))
        if "fuzz_corpus_replay" not in tests:
            errors.append("M9: test 'fuzz_corpus_replay' not registered via seppia_add_test")
    return errors


def check_m10_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    fault_h = repo_root / "src" / "core" / "fault.h"
    fault_cpp = repo_root / "src" / "core" / "fault.cpp"
    if not fault_h.is_file() or not fault_cpp.is_file():
        errors.append("M10: src/core/fault.{h,cpp} missing")
    else:
        fh = fault_h.read_text(encoding="utf-8", errors="replace")
        if "__CUDA_ARCH__" not in fh:
            errors.append("M10: src/core/fault.h missing host-only __CUDA_ARCH__ guard")
        if "if constexpr" not in fh:
            errors.append("M10: src/core/fault.h missing if constexpr zero-overhead gate")
        if "enum class Kind" not in fh:
            errors.append("M10: src/core/fault.h missing typed enum class Kind")
        for pt in _FAULT_POINTS:
            if pt not in fh:
                errors.append(f"M10: src/core/fault.h missing fault point '{pt}'")
    disk_h = repo_root / "src" / "tier" / "disk.h"
    if disk_h.is_file() and "OpenOptions" in disk_h.read_text(encoding="utf-8", errors="replace"):
        errors.append("M10: ad-hoc disk::OpenOptions still present in src/tier/disk.h")
    kv_tier_src = ""
    for sub in ("src/tier", "src/engine", "src/core/os"):
        d = repo_root / sub
        if d.is_dir():
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in CPP_EXTS:
                    kv_tier_src += fp.read_text(encoding="utf-8", errors="replace")
    for pt in ("vram_oom", "host_pin_oom", "disk_enospc", "disk_eio", "disk_torn_write"):
        if f"fault::Point::{pt}" not in kv_tier_src:
            errors.append(f"M10: fault::Point::{pt} is not wired in src/tier/, src/engine/, or src/core/os/")
    for legacy_fake in ("src/engine/fake.h", "src/engine/fake.cpp"):
        if (repo_root / legacy_fake).exists():
            errors.append(f"M10: legacy simulator '{legacy_fake}' still exists")
    cmake_path = repo_root / "CMakeLists.txt"
    if cmake_path.is_file():
        cm = cmake_path.read_text(encoding="utf-8", errors="replace")
        if "SEPPIA_ENABLE_FAULT_INJECTION" not in cm:
            errors.append("M10: CMakeLists.txt missing PUBLIC SEPPIA_ENABLE_FAULT_INJECTION definition")
    return errors


def check_m1_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return ["M1: CMakeLists.txt missing"]
    cmake_raw = cmake_path.read_text(encoding="utf-8", errors="replace")
    tests = extract_cmake_tests(cmake_raw)

    model_h = repo_root / "src" / "models" / "common" / "model.h"
    if not model_h.is_file():
        errors.append("M1: src/models/common/model.h missing")
    else:
        mh_text = strip_cpp_comments_keep_strings(model_h.read_text(encoding="utf-8", errors="replace"))
        if "struct FamilyCaps" not in mh_text:
            errors.append("M1: struct FamilyCaps must live in src/models/common/model.h")
        if "is_trivially_copyable_v<FamilyCaps>" not in mh_text:
            errors.append("M1: src/models/common/model.h missing static_assert(std::is_trivially_copyable_v<FamilyCaps>)")

    try:
        rt_families = gc.parse_runtime_families(cmake_path)
    except RuntimeError as exc:
        errors.append(f"M1: {exc}")
        rt_families = ()

    for fam in rt_families:
        syn_h = repo_root / "tests" / "common" / "synthetic" / f"{fam}.h"
        syn_cpp = repo_root / "tests" / "common" / "synthetic" / f"{fam}.cpp"
        if not syn_h.is_file():
            errors.append(f"M1: runtime family '{fam}' missing tests/common/synthetic/{fam}.h")
        if not syn_cpp.is_file():
            errors.append(f"M1: runtime family '{fam}' missing tests/common/synthetic/{fam}.cpp")
        else:
            stext = strip_cpp_comments_keep_strings(syn_cpp.read_text(encoding="utf-8", errors="replace"))
            if not re.search(r"\.ready\s*=\s*true\b", stext):
                errors.append(f"M1: tests/common/synthetic/{fam}.cpp must set .ready = true")

        fam_dir = repo_root / "src" / "models" / fam
        fam_hdr_text = ""
        fam_cpp_text = ""
        if fam_dir.is_dir():
            for fp in sorted(fam_dir.glob("*.h")):
                fam_hdr_text += strip_cpp_comments_keep_strings(fp.read_text(encoding="utf-8", errors="replace")) + "\n"
            for fp in sorted(fam_dir.glob("*.cpp")):
                fam_cpp_text += strip_cpp_comments_keep_strings(fp.read_text(encoding="utf-8", errors="replace")) + "\n"
        has_bundle_override = bool(
            re.search(r"\bdescribe_state_bundle\s*\([^;{]*\)\s*const\s+override\b", fam_hdr_text + fam_cpp_text)
            or re.search(r"::describe_state_bundle\s*\(", fam_cpp_text)
        )
        if not has_bundle_override:
            errors.append(
                f"M1: runtime family '{fam}' must override describe_state_bundle(...) in src/models/{fam}/"
            )
        has_meta_override = bool(
            re.search(r"\brestore_slot_state\s*\([^;{]*\)\s*override\b", fam_hdr_text + fam_cpp_text)
            or re.search(r"::restore_slot_state\s*\(", fam_cpp_text)
        )
        if not has_meta_override:
            errors.append(
                f"M1: runtime family '{fam}' must override restore_slot_state(...) in src/models/{fam}/"
            )

    for req_test, req_label in (
        ("family_cpu_contract", "cpu"),
        ("family_contract", "l0"),
        ("real_weight_contract", "l1"),
    ):
        info = tests.get(req_test)
        if not info or req_label not in info["labels"]:
            errors.append(f"M1: test '{req_test}' must be registered via seppia_add_test with label '{req_label}'")

    laws_cpu = repo_root / "tests" / "common" / "family_laws_cpu.cpp"
    if not laws_cpu.is_file():
        errors.append("M1: tests/common/family_laws_cpu.cpp missing")
    else:
        lh = laws_cpu.read_text(encoding="utf-8", errors="replace")
        if "run_sdk_wire_replay_golden" not in lh:
            errors.append("M1: tests/common/family_laws_cpu.cpp missing run_sdk_wire_replay_golden")

    laws_gpu = repo_root / "tests" / "common" / "family_laws.cpp"
    if not laws_gpu.is_file():
        errors.append("M1: tests/common/family_laws.cpp missing")
    else:
        lg = laws_gpu.read_text(encoding="utf-8", errors="replace")
        for sym in (
            "run_u1_solo_batch_graph_parity",
            "run_u2_chunk_reuse_park_parity",
            "run_u3_spec_tree_suffix_scratch",
            "run_u4_grammar_stream_contract",
            "run_u5_lora_tenant_isolation",
            "run_u6_sampling_logprobs_adversarial",
            "run_u7_vision_multimodal",
            "run_u8_lethal_intersection",
            "run_u9_cancel_mid_generation",
        ):
            if sym not in lg:
                errors.append(f"M1: tests/common/family_laws.cpp missing {sym}")

    return errors


def check_m6_static(repo_root: Path) -> list[str]:
    errors: list[str] = []
    cmake_path = repo_root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return ["M6: CMakeLists.txt missing"]
    try:
        rt_families = gc.parse_runtime_families(cmake_path)
    except RuntimeError as exc:
        return [f"M6: {exc}"]

    for fam in rt_families:
        probe = repo_root / "src" / "models" / fam / "probe.cpp"
        if not probe.is_file():
            continue
        ptext = strip_cpp_comments_keep_strings(probe.read_text(encoding="utf-8", errors="replace"))
        if ".supported_drafter_mask" not in ptext:
            errors.append(f"M6: src/models/{fam}/probe.cpp missing FamilyCaps::supported_drafter_mask")
        if ".supported_kv_mask" not in ptext:
            errors.append(f"M6: src/models/{fam}/probe.cpp missing FamilyCaps::supported_kv_mask")

    return errors


def run_static_check(repo_root: Path, axes: set[str]) -> tuple[bool, dict, list[str]]:
    errors: list[str] = []
    tags: set[str] = set()
    if "M1" in axes:
        errors.extend(check_m1_static(repo_root))
    if "M2" in axes:
        errors.extend(check_m2_static(repo_root))
    if "M3" in axes:
        errors.extend(check_m3_static(repo_root))
    if "M4_static" in axes or "M4" in axes:
        tags, m4_errs = extract_perf_notes(repo_root)
        errors.extend(f"M4_static: {e}" for e in m4_errs)
    if "M5" in axes:
        errors.extend(check_m5_static(repo_root))
    if "M6" in axes:
        errors.extend(check_m6_static(repo_root))
    if "M6_mt" in axes or "M6" in axes:
        errors.extend(check_m6_mt_static(repo_root))
    if "M6_draft" in axes or "M6" in axes:
        errors.extend(check_m6_draft_static(repo_root))
    if "M7" in axes:
        errors.extend(check_m7_static(repo_root))
    if "M8" in axes:
        errors.extend(check_m8_static(repo_root))
    if "M9" in axes:
        errors.extend(check_m9_static(repo_root))
    if "M10" in axes:
        errors.extend(check_m10_static(repo_root))
    _, routes = extract_http_routes(repo_root)
    cmds = extract_cli_commands(repo_root)
    summary = {
        "mode": "static",
        "axes": sorted(axes),
        "runtime_families": list(gc.parse_runtime_families(repo_root / "CMakeLists.txt"))
        if (repo_root / "CMakeLists.txt").is_file()
        else [],
        "http_routes_count": len(routes),
        "cli_commands_count": len(cmds),
        "perf_note_tags_count": len(tags),
        "sm_archs": sorted(extract_sm_archs(repo_root)),
        "gpu_profile_archs": sorted(extract_gpu_profile_archs(repo_root)),
        "error_count": len(errors),
        "status": "PASS" if not errors else "FAIL",
    }
    return not errors, summary, errors


def validate_ledger_entry(entry: object, source_desc: str) -> tuple[bool, str]:
    if not isinstance(entry, dict):
        return False, f"{source_desc}: JSONL entry must be an object"
    for key in ("axis", "item", "cell", "mode", "assertions_passed"):
        if key not in entry:
            return False, f"{source_desc}: missing required field '{key}'"
    axis = entry["axis"]
    if not isinstance(axis, str) or axis not in ALL_KNOWN_AXES:
        return False, f"{source_desc}: invalid axis {axis!r}"
    if not isinstance(entry["item"], str) or not entry["item"].strip():
        return False, f"{source_desc}: empty/non-string item"
    if not isinstance(entry["cell"], str) or not entry["cell"].strip():
        return False, f"{source_desc}: empty/non-string cell"
    ap = entry["assertions_passed"]
    if isinstance(ap, bool) or not isinstance(ap, int) or ap < 1:
        return False, f"{source_desc}: assertions_passed must be int >= 1 (got {ap!r})"
    mode = entry["mode"]
    if mode == "positive":
        okind = entry.get("oracle_kind")
        if okind not in gc.VALID_POSITIVE_ORACLES:
            return (
                False,
                f"{source_desc}: mode=positive requires oracle_kind in {sorted(gc.VALID_POSITIVE_ORACLES)} (got {okind!r})",
            )
    elif mode == "negative":
        rkind = entry.get("rejection_kind")
        if rkind not in gc.VALID_NEGATIVE_REJECTIONS:
            return (
                False,
                f"{source_desc}: mode=negative requires rejection_kind in {sorted(gc.VALID_NEGATIVE_REJECTIONS)} (got {rkind!r})",
            )
    else:
        return False, f"{source_desc}: invalid mode {mode!r} (expected 'positive' or 'negative')"
    return True, ""


def verify_ledger(
    ledger_dir: Path,
    *,
    expected_binaries: set[str] | None = None,
    expected_cells: set[tuple[str, str, str]] | None = None,
    axes: set[str] | None = None,
) -> tuple[bool, dict, list[str]]:
    errors: list[str] = []
    if not ledger_dir.is_dir():
        err = f"ledger directory does not exist: {ledger_dir}"
        return (
            False,
            {
                "schema_version": 1,
                "mode": "verify-ledger",
                "status": "FAIL",
                "axes": sorted(axes or ()),
                "binaries_checked": 0,
                "missing_binaries": sorted(expected_binaries or ()),
                "cells_checked": 0,
                "missing_cells": len(expected_cells or ()),
                "invalid_entries": 1,
            },
            [err],
        )

    files = sorted(p for p in ledger_dir.iterdir() if p.is_file())
    seen_binaries: set[str] = set()
    executed_cells: set[tuple[str, str, str]] = set()
    invalid_entries = 0
    total_entries = 0

    for fp in files:
        m = gc.LEDGER_FILENAME_RE.match(fp.name)
        if not m:
            invalid_entries += 1
            errors.append(f"unexpected ledger filename '{fp.name}' (expected <test_name>.<pid>.jsonl)")
            continue
        test_name = m.group("test")
        seen_binaries.add(test_name)
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        non_empty = [ln for ln in lines if ln.strip()]
        if not non_empty:
            invalid_entries += 1
            errors.append(f"{fp.name}: empty ledger file")
            continue
        for idx, raw_ln in enumerate(lines, 1):
            if not raw_ln.strip():
                continue
            total_entries += 1
            try:
                obj = json.loads(raw_ln)
            except json.JSONDecodeError as exc:
                invalid_entries += 1
                errors.append(f"{fp.name}:{idx}: invalid JSON ({exc})")
                continue
            ok, msg = validate_ledger_entry(obj, f"{fp.name}:{idx}")
            if not ok:
                invalid_entries += 1
                errors.append(msg)
                continue
            executed_cells.add((obj["axis"], obj["item"], obj["cell"]))

    if total_entries == 0:
        errors.append(f"ledger directory '{ledger_dir}' contains 0 verified records")

    missing_bins: list[str] = []
    if expected_binaries is not None:
        missing_bins = sorted(expected_binaries - seen_binaries)
        for b in missing_bins:
            errors.append(f"missing ledger file for expected test binary '{b}'")

    missing_cells_list: list[tuple[str, str, str]] = []
    if expected_cells is not None:
        req = {c for c in expected_cells if not axes or c[0] in axes}
        missing_cells_list = sorted(req - executed_cells)
        for ax, it, cl in missing_cells_list:
            errors.append(f"missing required matrix cell ({ax}, {it}, {cl})")

    receipt = {
        "schema_version": 1,
        "mode": "verify-ledger",
        "status": "PASS" if not errors else "FAIL",
        "axes": sorted(axes or ()),
        "binaries_checked": len(seen_binaries),
        "missing_binaries": missing_bins,
        "cells_checked": len(executed_cells),
        "missing_cells": len(missing_cells_list),
        "invalid_entries": invalid_entries,
        "total_entries": total_entries,
    }
    return not errors, receipt, errors


def validate_matrix_receipt(path: Path) -> tuple[bool, list[str]]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"cannot read matrix receipt '{path}': {exc}"]
    if not isinstance(doc, dict):
        return False, [f"matrix receipt '{path}' is not a JSON object"]
    errs: list[str] = []
    if doc.get("status") != "PASS":
        errs.append(f"matrix receipt status is {doc.get('status')!r} (expected 'PASS')")
    if doc.get("missing_cells", 1) != 0:
        errs.append(f"matrix receipt has missing_cells={doc.get('missing_cells')}")
    if doc.get("missing_binaries"):
        errs.append(f"matrix receipt has missing_binaries={doc.get('missing_binaries')}")
    if doc.get("invalid_entries", 1) != 0:
        errs.append(f"matrix receipt has invalid_entries={doc.get('invalid_entries')}")
    if int(doc.get("total_entries", 0)) <= 0:
        errs.append("matrix receipt has 0 total_entries")
    return not errs, errs


def _load_expected_binaries(
    build_dir: Path | None,
    label: str | None,
    expected_bins_path: Path | None,
) -> set[str] | None:
    if expected_bins_path is not None:
        raw = json.loads(expected_bins_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("--expected-binaries JSON must be a list of test names")
        return {str(x) for x in raw}
    if build_dir is not None:
        tests = gc.discover_ctest_json(build_dir, label=label)
        return {str(t["name"]) for t in tests if isinstance(t, dict) and t.get("name")}
    return None


def _load_surface_cells(surface_path: Path | None) -> set[tuple[str, str, str]] | None:
    if surface_path is None:
        return None
    raw = json.loads(surface_path.read_text(encoding="utf-8"))
    cells_raw = raw.get("cells") if isinstance(raw, dict) else raw
    if not isinstance(cells_raw, list):
        raise ValueError("--surface JSON must contain a 'cells' list")
    out: set[tuple[str, str, str]] = set()
    for item in cells_raw:
        if isinstance(item, dict):
            out.add((str(item["axis"]), str(item["item"]), str(item["cell"])))
        elif isinstance(item, list) and len(item) == 3:
            out.add((str(item[0]), str(item[1]), str(item[2])))
        else:
            raise ValueError(f"invalid surface cell entry: {item!r}")
    return out


def _parse_axes(raw: str | None) -> set[str]:
    if not raw:
        return set(ALL_KNOWN_AXES)
    axes = {tok.strip() for tok in raw.split(",") if tok.strip()}
    bad = sorted(axes - ALL_KNOWN_AXES)
    if bad:
        raise ValueError(f"unknown matrix axis(es): {bad}; valid: {sorted(ALL_KNOWN_AXES)}")
    return axes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-stage portable test matrix completeness gate")
    ap.add_argument("--repo", default=str(ROOT), help="Repository root directory")
    ap.add_argument("--static", action="store_true", help="Run Stage-1 build-free static checks")
    ap.add_argument("--verify-ledger", action="store_true", help="Run Stage-2 per-run ledger verification")
    ap.add_argument("--strict", action="store_true", help="Fail closed (exit 1) on any violation")
    ap.add_argument("--axes", default=None, help="Comma-separated axes (default: all M1..M10 axes)")
    ap.add_argument("--ledger-dir", default=None, help=f"Ledger directory (default: ${gc.LEDGER_ENV_VAR})")
    ap.add_argument("--build", default=None, help="CMake build dir to cross-check expected CTest binaries")
    ap.add_argument("--label", default=None, help="Optional CTest label filter when using --build")
    ap.add_argument("--expected-binaries", default=None, help="JSON list of expected test names")
    ap.add_argument("--surface", default=None, help="JSON surface cells file to enforce 100%% execution")
    ap.add_argument("--cupti-ledger-dir", default=None, help="Optional CUPTI cupti.<pid>.jsonl directory")
    ap.add_argument("--cupti-sm", default=None, help="Target SM arch for CUPTI check (e.g. sm_89)")
    ap.add_argument("--cuobjdump-kernels", default=None, help="JSON list of reachable kernels for --cupti-sm")
    ap.add_argument("--cuobjdump-bin", action="append", default=[], help="CUDA binary/object to query via cuobjdump")
    ap.add_argument("--receipt-out", default=None, help="Optional JSON receipt output path")
    args = ap.parse_args(argv)

    if not args.static and not args.verify_ledger and not args.cupti_ledger_dir:
        args.static = True

    try:
        axes = _parse_axes(args.axes)
    except ValueError as exc:
        print(f"check_test_matrix error: {exc}", file=sys.stderr)
        return 2

    repo_root = Path(args.repo).resolve()
    all_ok = True
    receipt: dict = {}

    if args.static:
        ok, summary, errs = run_static_check(repo_root, axes)
        receipt = summary
        if ok:
            print(
                f"check_test_matrix --static OK (axes={','.join(summary['axes'])}, "
                f"families={len(summary['runtime_families'])}, "
                f"perf_tags={summary['perf_note_tags_count']})"
            )
        else:
            all_ok = False
            print(f"check_test_matrix --static FAILED ({len(errs)} violation(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)

    if args.verify_ledger:
        raw_dir = args.ledger_dir or os.environ.get(gc.LEDGER_ENV_VAR, "").strip()
        if not raw_dir:
            print(f"check_test_matrix error: --verify-ledger requires --ledger-dir or ${gc.LEDGER_ENV_VAR}", file=sys.stderr)
            return 2
        try:
            exp_bins = _load_expected_binaries(
                Path(args.build) if args.build else None,
                args.label,
                Path(args.expected_binaries) if args.expected_binaries else None,
            )
            exp_cells = _load_surface_cells(Path(args.surface) if args.surface else None)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            print(f"check_test_matrix error: {exc}", file=sys.stderr)
            return 2

        if exp_bins is None and exp_cells is None and (axes & {"M3", "M7"}):
            exp_bins, exp_cells = build_static_expected_ledger(repo_root, axes)

        ok, ledger_receipt, errs = verify_ledger(
            Path(raw_dir),
            expected_binaries=exp_bins,
            expected_cells=exp_cells,
            axes=axes,
        )
        receipt = ledger_receipt
        if ok:
            print(
                f"check_test_matrix --verify-ledger OK (binaries={ledger_receipt['binaries_checked']}, "
                f"cells={ledger_receipt['cells_checked']}, entries={ledger_receipt['total_entries']})"
            )
        else:
            all_ok = False
            print(f"check_test_matrix --verify-ledger FAILED ({len(errs)} violation(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)

    if args.cupti_ledger_dir:
        sm_arch = args.cupti_sm or "sm_89"
        try:
            if args.cuobjdump_kernels:
                raw_k = json.loads(Path(args.cuobjdump_kernels).read_text(encoding="utf-8"))
                if not isinstance(raw_k, list):
                    raise ValueError("--cuobjdump-kernels JSON must be a list of kernel names")
                reachable = {str(x) for x in raw_k}
            elif args.cuobjdump_bin:
                reachable = extract_cuobjdump_kernels_for_sm(
                    [Path(p) for p in args.cuobjdump_bin], sm_arch
                )
            else:
                raise ValueError("--cupti-ledger-dir requires --cuobjdump-kernels or --cuobjdump-bin")
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            print(f"check_test_matrix error: {exc}", file=sys.stderr)
            return 2

        ok, cupti_receipt, errs = verify_cupti_ledger(Path(args.cupti_ledger_dir), reachable, sm_arch)
        receipt = cupti_receipt
        if ok:
            print(
                f"check_test_matrix --cupti-ledger OK (sm={sm_arch}, "
                f"covered={cupti_receipt['covered_count']}/{cupti_receipt['reachable_count']})"
            )
        else:
            all_ok = False
            print(f"check_test_matrix --cupti-ledger FAILED ({len(errs)} violation(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)

    if args.receipt_out:
        out_p = Path(args.receipt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return 0 if (all_ok or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
