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
    Case("slop-filename-bad", "slop_filename_bad", ("--strict",), 1, ("slop_filename",)),
    Case("slop-filename-ok", "slop_filename_ok", ("--strict",), 0, ("1_kernels", "0 /   1 dirty files")),
    Case("shared-family-bad", "shared_family_bad", ("--strict",), 1, ("shared_family_filename",)),
    Case("shared-family-ok", "shared_family_ok", ("--strict",), 0, ("2_models_nn_text", "0 /   3 dirty files")),
    Case("model-subdir-bad", "model_subdir_bad", ("--strict",), 1, ("model_family_allowlist",)),
    Case("model-subdir-ok", "model_subdir_ok", ("--strict",), 0, ("2_models_nn_text", "0 /   6 dirty files")),
    Case("large-file-advisory-ok", "large_file_advisory", ("--strict",), 0, ("Large files (advisory only",)),
    Case("ctest-labels-ok", "ctest_labels_ok", ("--strict",), 0, ("4_tests_build_docs",)),
    Case("ctest-missing-mt-bad", "ctest_missing_mt_bad", ("--strict",), 1, ("ctest_missing_mt",)),
    Case("ctest-missing-sfast-bad", "ctest_missing_sfast_bad", ("--strict",), 1, ("ctest_missing_sanitizer_fast",)),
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
    if layout == "slop_filename_bad":
        for rel in (
            "src/models/common/foo_helpers.cpp",
            "src/nn/math_utils.cpp",
            "src/core/junk_misc.cpp",
            "src/kernels/moe/bar_helper.cu",
            "src/models/common/bar_common.cpp",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "slop_filename_ok":
        attn = root / "src" / "kernels" / "attn"
        attn.mkdir(parents=True, exist_ok=True)
        (attn / "gqa_common.cu").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "shared_family_bad":
        for rel in (
            "src/models/common/qwen4_ops.cpp",
            "src/models/common/muse_attn.cpp",
            "src/nn/deepseek_norm.cpp",
            "src/kernels/moe/nemochonk_route.cu",
            "src/lora/inkling_keys.cpp",
            "src/edit/llama_edit.cpp",
            "src/text/gemma_chat.cpp",
            "src/models/common/dspark_cache.cpp",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "shared_family_ok":
        common = root / "src" / "models" / "common"
        fam = root / "src" / "models" / "qwen4"
        common.mkdir(parents=True, exist_ok=True)
        fam.mkdir(parents=True, exist_ok=True)
        (common / "dflash2_ops.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (common / "museum_ops.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (fam / "qwen4.cpp").write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "model_subdir_bad":
        for rel in (
            "src/models/alpha/mtp_load.cpp",
            "src/models/alpha/mtp_slots.cpp",
            "src/models/alpha/dspark_slots.cpp",
            "src/models/alpha/misc/foo.cpp",
            "src/models/alpha/mtp/mtp_load.cpp",
            "src/models/alpha/dspark/sub/foo.cpp",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "model_subdir_ok":
        for rel in (
            "src/models/alpha/mtp/load.cpp",
            "src/models/alpha/mtp/forward.cpp",
            "src/models/alpha/mtp/slots.cpp",
            "src/models/alpha/dspark/load.cpp",
            "src/models/alpha/dspark/forward.cpp",
            "src/models/alpha/kernels/ops.cu",
        ):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CLEAN_CU, encoding="utf-8")
        return root
    if layout == "large_file_advisory":
        fam = root / "src" / "models" / "alpha"
        kdir = root / "src" / "kernels" / "dense"
        fam.mkdir(parents=True, exist_ok=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (fam / "big.cpp").write_text("namespace seppia {\n" + "\n" * 999 + "}\n", encoding="utf-8")
        (kdir / "big.cu").write_text("namespace seppia {\n" + "\n" * 1499 + "}\n", encoding="utf-8")
        return root
    if layout == "stale_allowlist_bad":
        cli = root / "src" / "cli"
        cli.mkdir(parents=True, exist_ok=True)
        (cli / "args.cpp").write_text("namespace seppia {\n}\n", encoding="utf-8")
        return root
    if layout == "ctest_labels_ok":
        (root / "tests" / "cpu").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "l0").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "cpu" / "t_thr.cpp").write_text("std::thread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_pt.cpp").write_text("pthread_create(nullptr, nullptr, nullptr, nullptr);\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_srv.cpp").write_text("serve::Server s;\n", encoding="utf-8")
        (root / "tests" / "l0" / "t_gpu.cpp").write_text('bool f = (arg == "--fast");\n', encoding="utf-8")
        (root / "tests" / "l0" / "t_gpu_comment.cpp").write_text('// mentions "--fast" only in comment\n', encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "# leading comment line\n"
            "seppia_add_test(cpu t_thr tests/cpu/t_thr.cpp)\n"
            "seppia_add_test(cpu t_pt tests/cpu/t_pt.cpp)\n"
            "seppia_add_test(cpu t_srv tests/cpu/t_srv.cpp)\n"
            "seppia_add_test(l0 t_gpu tests/l0/t_gpu.cpp)\n"
            "seppia_add_test(l0 t_gpu_comment tests/l0/t_gpu_comment.cpp)\n"
            'set_tests_properties(t_thr t_pt t_srv PROPERTIES LABELS "cpu;mt")\n'
            'set_tests_properties(t_gpu PROPERTIES LABELS "l0;sanitizer_fast")\n',
            encoding="utf-8",
        )
        return root
    if layout == "ctest_missing_mt_bad":
        (root / "tests" / "cpu").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "cpu" / "t_thr.cpp").write_text("std::thread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_pt.cpp").write_text("pthread_create(nullptr, nullptr, nullptr, nullptr);\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_srv.cpp").write_text("serve::Server s;\n", encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "seppia_add_test(cpu t_thr tests/cpu/t_thr.cpp)\n"
            "seppia_add_test(cpu t_pt tests/cpu/t_pt.cpp)\n"
            "seppia_add_test(cpu t_srv tests/cpu/t_srv.cpp)\n",
            encoding="utf-8",
        )
        return root
    if layout == "ctest_missing_sfast_bad":
        (root / "tests" / "l0").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "l0" / "t_gpu.cpp").write_text('bool f = (arg == "--fast");\n', encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "# a long leading comment to verify line numbers survive comment stripping\n"
            "seppia_add_test(l0 t_gpu tests/l0/t_gpu.cpp)\n",
            encoding="utf-8",
        )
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

        for cid, layout, rule, expected_hits in (
            ("canonical-model-bad-count", "canonical_model_bad", "canonical_filename", 13),
            ("canonical-serve-bad-count", "canonical_serve_bad", "canonical_filename", 4),
            ("slop-filename-bad-count", "slop_filename_bad", "slop_filename", 5),
            ("shared-family-bad-count", "shared_family_bad", "shared_family_filename", 8),
            ("model-subdir-canonical-count", "model_subdir_bad", "canonical_filename", 3),
            ("model-subdir-allowlist-count", "model_subdir_bad", "model_family_allowlist", 3),
            ("ctest-missing-mt-count", "ctest_missing_mt_bad", "ctest_missing_mt", 3),
            ("ctest-missing-sfast-count", "ctest_missing_sfast_bad", "ctest_missing_sanitizer_fast", 1),
        ):
            checks += 1
            repo = make_repo(base / cid, layout)
            json_path = base / f"{cid}.json"
            rc, out = run_gate(repo, ("--strict", "--json", "{json}"), json_path)
            report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
            got = report.get("rule_counts", {}).get(rule, 0)
            line_ok = True
            if cid == "ctest-missing-sfast-count":
                hits = [
                    h
                    for sl in report.get("slices", {}).values()
                    for f in sl
                    for h in f.get("hits", [])
                    if h.get("rule") == rule
                ]
                line_ok = len(hits) == 1 and hits[0].get("line") == 2
            ok = rc == 1 and got == expected_hits and line_ok
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} {rule}={got} expected={expected_hits}")
            if not ok:
                failures += 1
                print(f"  out={out[:400]}")

        checks += 1
        repo = make_repo(base / "large-file-advisory-json", "large_file_advisory")
        json_path = base / "large-file-advisory-json.json"
        rc, out = run_gate(repo, ("--strict", "--json", "{json}"), json_path)
        report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        lf_files = {lf["file"] for lf in report.get("large_files", [])}
        ok = rc == 0 and lf_files == {"src/models/alpha/big.cpp", "src/kernels/dense/big.cu"}
        print(f"{'PASS' if ok else 'FAIL'} large-file-advisory-json: rc={rc} files={sorted(lf_files)}")
        if not ok:
            failures += 1
            print(f"  out={out[:400]}")

        sys.path.insert(0, str(GATE.parent))
        import style_scan as ss  # noqa: E402

        checks += 1
        repo = make_repo(base / "stale-missing-detail", "stale_allowlist_bad")
        orig_allow = ss.SLOP_FILENAME_ALLOWLIST
        try:
            ss.SLOP_FILENAME_ALLOWLIST = frozenset({"src/models/common/ghost_helpers.h"})
            report = ss.scan_repo(repo, check_stale_allowlists=True)
        finally:
            ss.SLOP_FILENAME_ALLOWLIST = orig_allow
        has_missing = any(
            h["rule"] == "stale_allowlist" and "missing/deleted" in h["detail"]
            for files in report.get("slices", {}).values()
            for entry in files
            for h in entry["hits"]
        )
        ok = report.get("rule_counts", {}).get("stale_allowlist", 0) == 1 and has_missing
        print(f"{'PASS' if ok else 'FAIL'} stale-allowlist-missing: missing={has_missing}")
        if not ok:
            failures += 1
            print(f"  report={report.get('rule_counts')}")

        checks += 1
        win_hits = ss.check_src_guardrails(r"src\models\alpha\weights.cpp", 10)
        win_ok = any(h["rule"] == "canonical_filename" for h in win_hits)
        win_sub = ss.check_src_guardrails(r"src\models\alpha\misc\foo.cpp", 10)
        win_sub_ok = any(h["rule"] == "model_family_allowlist" for h in win_sub)
        ok = win_ok and win_sub_ok
        print(f"{'PASS' if ok else 'FAIL'} windows-backslash-paths: canonical={win_ok} subdir={win_sub_ok}")
        if not ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
