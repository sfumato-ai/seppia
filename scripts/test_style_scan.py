#!/usr/bin/env python3
"""Regression tests for scripts/style_scan.py; no compiler, CUDA toolkit or GPU required."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE = Path(__file__).resolve().parent / "style_scan.py"

CLEAN_CU = """\
#include <cstdint>

namespace seppia {

int add(int a, int b) {
    return a + b;
}

}  // namespace seppia
"""


@dataclass(frozen=True)
class Case:
    cid: str
    layout: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]


CASES = (
    Case("empty-strict", "empty", ("--strict",), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("empty-no-strict", "empty", (), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("empty-markdown-strict", "empty", ("--strict", "--markdown"), 1, ("SELF-CHECK FAILED",)),
    Case("empty-json-strict", "empty", ("--strict", "--json", "{json}"), 1, ("SELF-CHECK FAILED",)),
    Case("missing-path-strict", "missing", ("--strict",), 1, ("SELF-CHECK FAILED", "scanned 0 files")),
    Case("third-party-only-strict", "thirdparty", ("--strict",), 1, ("SELF-CHECK FAILED",)),
    Case("clean-strict", "clean", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("dirty-strict", "dirty", ("--strict",), 1, ("marker", "1 /   1 dirty files")),
    Case("builds-parent-dir", "builds_parent", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("bare-cuda-arch-bad", "bare_cuda_arch", ("--strict",), 1, ("bare_cuda_arch",)),
    Case("defined-cuda-arch-ok", "defined_cuda_arch", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("dead-header-strict", "dead_header", ("--strict",), 1, ("Unincluded internal headers", "orphan.cuh")),
    Case("dead-source-strict", "dead_source", ("--strict",), 1, ("Uncompiled source files", "orphan.cpp")),
    Case("reachable-all-ok", "reachable_all", ("--strict",), 0, ("1_kernels", "0 /   2 dirty files")),
    Case("canonical-filenames-ok", "canonical_ok", ("--strict",), 0, ("2_models_nn_text", "0 /   7 dirty files")),
    Case("canonical-model-bad", "canonical_model_bad", ("--strict",), 1, ("canonical_filename",)),
    Case("canonical-serve-bad", "canonical_serve_bad", ("--strict",), 1, ("canonical_filename",)),
    Case("canonical-native-bad", "canonical_native_bad", ("--strict",), 1, ("canonical_filename",)),
)


def make_repo(root: Path, layout: str) -> Path:
    if layout == "missing":
        return root / "does-not-exist"
    if layout == "empty":
        root.mkdir(parents=True, exist_ok=True)
        return root
    if layout == "thirdparty":
        vendor = root / "third_party" / "vendor"
        vendor.mkdir(parents=True, exist_ok=True)
        (vendor / "x.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout in ("clean", "dirty"):
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        body = CLEAN_CU if layout == "clean" else CLEAN_CU + "\n// T" + "ODO: tighten this kernel\n"
        (kernels / ("ok.cu" if layout == "clean" else "bad.cu")).write_text(body, encoding="utf-8")
        return root
    if layout == "builds_parent":
        repo = root / "builds" / "seppia"
        kernels = repo / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        (kernels / "ok.cu").write_text(CLEAN_CU, encoding="utf-8")
        return repo
    if layout == "bare_cuda_arch":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        body = CLEAN_CU + "\n#if __CUDA_ARCH__ >= 890\n#endif\n"
        (kernels / "bad.cu").write_text(body, encoding="utf-8")
        return root
    if layout == "defined_cuda_arch":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        body = CLEAN_CU + "\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n#endif\n"
        (kernels / "ok.cu").write_text(body, encoding="utf-8")
        return root
    if layout == "dead_header":
        kernels = root / "src" / "kernels"
        kernels.mkdir(parents=True, exist_ok=True)
        (kernels / "ok.cu").write_text(CLEAN_CU, encoding="utf-8")
        (kernels / "orphan.cuh").write_text("#pragma once\n", encoding="utf-8")
        return root
    if layout == "dead_source":
        core = root / "src" / "core"
        core.mkdir(parents=True, exist_ok=True)
        (core / "used.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (core / "orphan.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text("add_library(t STATIC src/core/used.cpp)\n", encoding="utf-8")
        return root
    if layout == "reachable_all":
        kernels = root / "src" / "kernels"
        pub = root / "include" / "seppia"
        kernels.mkdir(parents=True, exist_ok=True)
        pub.mkdir(parents=True, exist_ok=True)
        (pub / "public_api.h").write_text("#pragma once\n", encoding="utf-8")
        (kernels / "helper.cuh").write_text("#pragma once\n", encoding="utf-8")
        (kernels / "ok.cu").write_text('#include "kernels/helper.cuh"\n' + CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text("seppia_library(seppia_k src/kernels)\n", encoding="utf-8")
        return root
    if layout == "canonical_ok":
        fam = root / "src" / "models" / "alpha"
        srv = root / "src" / "serve"
        fam.mkdir(parents=True, exist_ok=True)
        srv.mkdir(parents=True, exist_ok=True)
        (fam / "load_host.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "engram_host.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "mtp_window.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "load_host.cpp").write_text('#include "models/alpha/load_host.h"\n' + CLEAN_CU, encoding="utf-8")
        (fam / "engram_host.cpp").write_text(
            '#include "models/alpha/engram_host.h"\n#include "models/alpha/mtp_window.h"\n' + CLEAN_CU,
            encoding="utf-8",
        )
        (fam / "load.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (fam / "state.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (srv / "reactor.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (srv / "history.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "add_library(t STATIC\n"
            "  src/models/alpha/load_host.cpp\n"
            "  src/models/alpha/engram_host.cpp\n"
            "  src/models/alpha/load.cpp\n"
            "  src/models/alpha/state.cpp\n"
            "  src/serve/reactor.cpp\n"
            "  src/serve/history.cpp\n"
            ")\n",
            encoding="utf-8",
        )
        return root
    if layout == "canonical_model_bad":
        fam = root / "src" / "models" / "alpha"
        fam.mkdir(parents=True, exist_ok=True)
        for fname in (
            "weights.h", "weights.cpp", "gguf_load.h", "gguf_load.cpp",
            "batch_pool.h", "batch_pool.cpp", "runtime_internal.h",
            "prompt_format.h", "prompt_format.cpp", "name_map.h", "name_map.cpp",
            "dspark_load.h", "dspark_load.cpp",
        ):
            body = "#pragma once\n" if fname.endswith(".h") else CLEAN_CU
            (fam / fname).write_text(body, encoding="utf-8")
        return root
    if layout == "canonical_serve_bad":
        srv = root / "src" / "serve"
        srv.mkdir(parents=True, exist_ok=True)
        for fname in ("async_server.h", "async_server.cpp", "stats_history.h", "stats_history.cpp"):
            body = "#pragma once\n" if fname.endswith(".h") else CLEAN_CU
            (srv / fname).write_text(body, encoding="utf-8")
        return root
    if layout == "canonical_native_bad":
        fam = root / "native" / "src" / "models" / "alpha"
        fam.mkdir(parents=True, exist_ok=True)
        (fam / "weights.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    raise AssertionError(f"unknown layout {layout}")


def run_gate(repo: Path, flags: tuple[str, ...], json_path: Path) -> tuple[int, str]:
    argv = [sys.executable, str(GATE), str(repo)]
    for flag in flags:
        argv.append(str(json_path) if flag == "{json}" else flag)
    proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.returncode, f"{proc.stdout}\n{proc.stderr}"


def main() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for case in CASES:
            checks += 1
            repo = make_repo(base / case.cid, case.layout)
            json_path = base / f"{case.cid}.json"
            rc, out = run_gate(repo, case.flags, json_path)
            missing = [e for e in case.expect if e not in out]
            json_ok = (not json_path.is_file()) if "--json" in case.flags else True
            ok = rc == case.rc and not missing and json_ok
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} json_ok={json_ok}\n  out={out[:400]}")

        for cid, layout, expected_hits in (
            ("canonical-model-bad-count", "canonical_model_bad", 13),
            ("canonical-serve-bad-count", "canonical_serve_bad", 4),
        ):
            checks += 1
            repo = make_repo(base / cid, layout)
            json_path = base / f"{cid}.json"
            rc, out = run_gate(repo, ("--strict", "--json", "{json}"), json_path)
            report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
            got = report.get("rule_counts", {}).get("canonical_filename", 0)
            ok = rc == 1 and got == expected_hits
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} canonical_filename={got} expected={expected_hits}")
            if not ok:
                failures += 1
                print(f"  out={out[:400]}")

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
