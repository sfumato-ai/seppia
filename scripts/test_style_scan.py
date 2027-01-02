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
    Case("model-subdir-ok", "model_subdir_ok", ("--strict",), 0, ("2_models_nn_text", "0 /   5 dirty files")),
    Case("large-file-advisory-ok", "large_file_advisory", ("--strict",), 0, ("Large files (advisory only",)),
    Case("ctest-labels-ok", "ctest_labels_ok", ("--strict",), 0, ("4_tests_build_docs",)),
    Case("ctest-missing-mt-bad", "ctest_missing_mt_bad", ("--strict",), 1, ("ctest_missing_mt",)),
    Case("ctest-missing-sfast-bad", "ctest_missing_sfast_bad", ("--strict",), 1, ("ctest_missing_sanitizer_fast",)),
    Case("l0-fast-skips-budget-bad", "l0_fast_skips_budget_bad", ("--strict",), 1, ("l0_fast_skips_budget_oom",)),
    Case("l0-fast-budget-ok", "l0_fast_budget_ok", ("--strict",), 0, ("4_tests_build_docs",)),
    Case("java-slop-name-bad", "java_slop_name_bad", ("--strict",), 1, ("java_slop_name",)),
    Case("java-slop-name-ok", "java_slop_name_ok", ("--include-tests", "--strict"), 0, ("3_core_engine_cli", "0 /   3 dirty files")),
    Case("perf-lint-allow-bad", "perf_lint_allow_bad", ("--strict",), 1, ("lint_pragma",)),
    Case("perf-lint-allow-bench-ok", "perf_lint_allow_bench_ok", ("--strict",), 0, ("3_core_engine_cli", "0 /   1 dirty files")),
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
    if layout in ("perf_lint_allow_bad", "perf_lint_allow_bench_ok"):
        sub = root / ("src/kernels/bad.cu" if layout == "perf_lint_allow_bad" else "src/cli/bench.cpp")
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.write_text(CLEAN_CU + "\n// perf-lint: allow (bypass)\n", encoding="utf-8")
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
        (fam / "probe.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "engram_table.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "mtp_window.h").write_text("#pragma once\n", encoding="utf-8")
        (fam / "probe.cpp").write_text('#include "models/alpha/probe.h"\n' + CLEAN_CU, encoding="utf-8")
        (fam / "engram_table.cpp").write_text(
            '#include "models/alpha/engram_table.h"\n#include "models/alpha/mtp_window.h"\n' + CLEAN_CU,
            encoding="utf-8",
        )
        (fam / "load.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (fam / "state.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (srv / "reactor.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (srv / "history.cpp").write_text(CLEAN_CU, encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "add_library(t STATIC\n"
            "  src/models/alpha/probe.cpp\n"
            "  src/models/alpha/engram_table.cpp\n"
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
            "src/weights/llama_edit.cpp",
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
        (root / "tests" / "l0" / "cuda").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "cpu" / "t_thr.cpp").write_text("std::thread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_jthr.cpp").write_text("std::jthread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_async.cpp").write_text("auto f = std::async([]{ return 1; });\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_pt.cpp").write_text("pthread_create(nullptr, nullptr, nullptr, nullptr);\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_srv.cpp").write_text("serve::Server s;\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_loop.cpp").write_text("engine::Loop loop;\n", encoding="utf-8")
        (root / "tests" / "l0" / "cuda" / "t_gpu.cpp").write_text('bool f = (arg == "--fast");\n', encoding="utf-8")
        (root / "tests" / "l0" / "cuda" / "t_gpu_comment.cpp").write_text('// mentions "--fast" only in comment\n', encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "# leading comment line\n"
            "seppia_add_test(cpu t_thr tests/cpu/t_thr.cpp)\n"
            "seppia_add_test(cpu t_jthr tests/cpu/t_jthr.cpp)\n"
            "seppia_add_test(cpu t_async tests/cpu/t_async.cpp)\n"
            "seppia_add_test(cpu t_pt tests/cpu/t_pt.cpp)\n"
            "seppia_add_test(cpu t_srv tests/cpu/t_srv.cpp)\n"
            "seppia_add_test(cpu t_loop tests/cpu/t_loop.cpp)\n"
            "seppia_add_test(l0 t_gpu tests/l0/cuda/t_gpu.cpp)\n"
            "seppia_add_test(l0 t_gpu_comment tests/l0/cuda/t_gpu_comment.cpp)\n"
            'set_tests_properties(t_thr t_jthr t_async t_pt t_srv t_loop PROPERTIES LABELS "cpu;mt")\n'
            'set_tests_properties(t_gpu PROPERTIES LABELS "l0;sanitizer_fast")\n',
            encoding="utf-8",
        )
        return root
    if layout == "ctest_missing_mt_bad":
        (root / "tests" / "cpu").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "cpu" / "t_thr.cpp").write_text("std::thread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_jthr.cpp").write_text("std::jthread t([]{});\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_async.cpp").write_text("auto f = std::async([]{ return 1; });\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_pt.cpp").write_text("pthread_create(nullptr, nullptr, nullptr, nullptr);\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_srv.cpp").write_text("serve::Server s;\n", encoding="utf-8")
        (root / "tests" / "cpu" / "t_loop.cpp").write_text("engine::Loop loop;\n", encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "seppia_add_test(cpu t_thr tests/cpu/t_thr.cpp)\n"
            "seppia_add_test(cpu t_jthr tests/cpu/t_jthr.cpp)\n"
            "seppia_add_test(cpu t_async tests/cpu/t_async.cpp)\n"
            "seppia_add_test(cpu t_pt tests/cpu/t_pt.cpp)\n"
            "seppia_add_test(cpu t_srv tests/cpu/t_srv.cpp)\n"
            "seppia_add_test(cpu t_loop tests/cpu/t_loop.cpp)\n",
            encoding="utf-8",
        )
        return root
    if layout == "ctest_missing_sfast_bad":
        (root / "tests" / "l0" / "cuda").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "l0" / "cuda" / "t_gpu.cpp").write_text('bool f = (arg == "--fast");\n', encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "# a long leading comment to verify line numbers survive comment stripping\n"
            "seppia_add_test(l0 t_gpu tests/l0/cuda/t_gpu.cpp)\n",
            encoding="utf-8",
        )
        return root
    if layout == "l0_fast_skips_budget_bad":
        (root / "tests" / "l0" / "cuda").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "l0" / "cuda" / "t_bad.cpp").write_text(
            "void test_oom_helper(bool skip_oom) {\n"
            "    if (skip_oom) return;\n"
            "    admission::Ledger::Budget cap(ledger, {});\n"
            "}\n"
            "void test_direct_oom() {\n"
            "    admission::Ledger::Budget cap(ledger, {});\n"
            "}\n"
            "int main(int argc, char** argv) {\n"
            "    bool fast_mode = false;\n"
            '    for (int i = 1; i < argc; ++i) { if (std::string_view(argv[i]) == "--fast") fast_mode = true; }\n'
            "    test_oom_helper(fast_mode);\n"
            "    if (!fast_mode) test_direct_oom();\n"
            "    if (!fast_mode) {\n"
            "        admission::Ledger::Budget inline_cap(ledger, {});\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "CMakeLists.txt").write_text(
            "seppia_add_test(l0 t_bad tests/l0/cuda/t_bad.cpp)\n"
            'set_tests_properties(t_bad PROPERTIES LABELS "l0;sanitizer_fast")\n',
            encoding="utf-8",
        )
        return root
    if layout == "l0_fast_budget_ok":
        (root / "tests" / "l0" / "cuda").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "l0" / "cuda" / "t_ok.cpp").write_text(
            "void test_budget_always(bool skip_oom_inject) {\n"
            "    const int iters = skip_oom_inject ? 2 : 8;\n"
            "    admission::Ledger::Budget cap(ledger, {});\n"
            "    if (!skip_oom_inject) {\n"
            "        raw_physical_oom(iters);\n"
            "    }\n"
            "}\n"
            "int main(int argc, char** argv) {\n"
            "    bool fast_mode = false;\n"
            '    for (int i = 1; i < argc; ++i) { if (std::string_view(argv[i]) == "--fast") fast_mode = true; }\n'
            "    test_budget_always(fast_mode);\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "CMakeLists.txt").write_text(
            "seppia_add_test(l0 t_ok tests/l0/cuda/t_ok.cpp)\n"
            'set_tests_properties(t_ok PROPERTIES LABELS "l0;sanitizer_fast")\n',
            encoding="utf-8",
        )
        return root
    if layout == "java_slop_name_bad":
        (root / "src" / "core").mkdir(parents=True, exist_ok=True)
        (root / "include" / "seppia").mkdir(parents=True, exist_ok=True)
        (root / "include" / "seppia" / "bad_api.h").write_text(
            "#pragma once\n"
            "namespace seppia {\n"
            "struct PublicManager { int x = 0; };\n"
            "}  // namespace seppia\n",
            encoding="utf-8",
        )
        (root / "src" / "core" / "slop.cpp").write_text(
            "namespace seppia {\n"
            "class CacheManager { int a = 0; };\n"
            "struct VmmController { int a = 0; };\n"
            "struct ArgCoercer { int a = 0; };\n"
            "enum class EvictPolicy { lru, fifo };\n"
            "struct SpecPolicyConfig { int a = 0; };\n"
            "struct TileBase { int a = 0; };\n"
            "struct alignas(16) LayerDesc { int a = 0; };\n"
            "struct StateMachine { int a = 0; };\n"
            "using ModelFactory = int (*)();\n"
            "class ChatService { int a = 0; };\n"
            "struct WeightProvider { int a = 0; };\n"
            "class Outer {\n"
            "  public:\n"
            "    class [[nodiscard]] Lease { int a = 0; };\n"
            "};\n"
            "struct PersistRegistry { int a = 0; };\n"
            "struct StreamHandler { int a = 0; };\n"
            "enum NormStrategy { a, b };\n"
            "struct HudTracker { int a = 0; };\n"
            "struct SseSubscriber { int a = 0; };\n"
            "struct CacheBank { int a = 0; };\n"
            "struct CacheBankSnapshot { int a = 0; };\n"
            "struct ConvBanks { int a = 0; };\n"
            "struct DiskTx { int a = 0; };\n"
            "class GrammarEngine { int a = 0; };\n"
            "template <typename T>\n"
            "using CallbackHandler = void (*)(T);\n"
            "}  // namespace seppia\n",
            encoding="utf-8",
        )
        (root / "CMakeLists.txt").write_text("add_library(core STATIC src/core/slop.cpp)\n", encoding="utf-8")
        return root
    if layout == "java_slop_name_ok":
        (root / "src" / "core").mkdir(parents=True, exist_ok=True)
        (root / "include" / "seppia").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "cpu").mkdir(parents=True, exist_ok=True)
        (root / "include" / "seppia" / "api.h").write_text(
            "#pragma once\n"
            "namespace seppia {\n"
            "class Engine { int a = 0; };\n"
            "class LiveEngine { int a = 0; };\n"
            "class FakeEngine { int a = 0; };\n"
            "struct Policy { int a = 0; };\n"
            "enum class ResizePolicy { grow, shrink };\n"
            "}  // namespace seppia\n",
            encoding="utf-8",
        )
        (root / "src" / "core" / "clean.h").write_text(
            "#pragma once\n"
            "struct ExternalManager;\n"
            "class ThirdPartyEngine;\n"
            "namespace seppia {\n"
            "enum class EffortMode { low, high };\n"
            "struct LaunchConfig { int a = 0; };\n"
            "struct alignas(16) CommitLayerArgs { int a = 0; };\n"
            "struct ExpertPlaneSpec { int a = 0; };\n"
            "struct VisionLayerOffsets { int a = 0; };\n"
            "struct SseStreamOps { void (*fn)() = nullptr; };\n"
            "using ModelLoaderFn = int (*)();\n"
            "class [[nodiscard]] ModelPin {\n"
            "    friend class ExternalController;\n"
            "    int a = 0;\n"
            "};\n"
            "struct MoeCache { int a = 0; };\n"
            "struct SpecGate { int a = 0; };\n"
            "struct GrammarCache { int a = 0; };\n"
            "struct ChatDispatcher {\n"
            "    struct Impl;\n"
            "};\n"
            "}  // namespace seppia\n",
            encoding="utf-8",
        )
        (root / "src" / "core" / "clean.cpp").write_text(
            '#include "core/clean.h"\n'
            "namespace seppia {\n"
            "struct ChatDispatcher::Impl { int x = 0; };\n"
            "int use_names() {\n"
            '    const char* s = "class FakeManager {}; struct BadPolicy {};";\n'
            "    return s[0] != 0 ? 1 : 0;\n"
            "}\n"
            "}  // namespace seppia\n",
            encoding="utf-8",
        )
        (root / "tests" / "cpu" / "t_ok.cpp").write_text(
            "struct TestHandler { int a = 0; };\n"
            "class MockManager { int a = 0; };\n",
            encoding="utf-8",
        )
        (root / "CMakeLists.txt").write_text(
            "add_library(core STATIC src/core/clean.cpp)\n"
            "seppia_add_test(cpu t_ok tests/cpu/t_ok.cpp)\n",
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


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _write_files(repo: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _init_git_repo(repo: Path, base_files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Seppia Test")
    _git(repo, "config", "user.email", "test@seppia.local")
    _git(repo, "config", "commit.gpgsign", "false")
    _write_files(repo, base_files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


def _commit_files(repo: Path, files: dict[str, str], msg: str = "feat") -> str:
    _write_files(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _base_cpp_repo() -> dict[str, str]:
    return {
        "CMakeLists.txt": (
            "add_library(core STATIC src/core/calc.cpp src/core/main.cpp)\n"
        ),
        "src/core/calc.h": (
            "#pragma once\n\n"
            "namespace seppia {\n\n"
            "struct Calc {\n"
            "    int base_val = 0;\n"
            "    int eval(int x) const;\n"
            "};\n\n"
            "int add_one(int x);\n\n"
            "}  // namespace seppia\n"
        ),
        "src/core/calc.cpp": (
            '#include "core/calc.h"\n\n'
            "namespace seppia {\n\n"
            "int Calc::eval(int x) const {\n"
            "    return x + base_val;\n"
            "}\n\n"
            "int add_one(int x) {\n"
            "    return x + 1;\n"
            "}\n\n"
            "}  // namespace seppia\n"
        ),
        "src/core/main.cpp": (
            '#include "core/calc.h"\n\n'
            "int main() {\n"
            "    seppia::Calc c;\n"
            "    return c.eval(seppia::add_one(1));\n"
            "}\n"
        ),
    }


def _run_dead_wiring_tests(base: Path) -> tuple[int, int]:
    checks = 0
    failures = 0

    def run_dw(
        cid: str,
        base_files: dict[str, str],
        delta_files: dict[str, str],
        expected_rc: int,
        expected_names: set[str],
        flags_tpl: tuple[str, ...] = ("--include-tests", "--strict", "--check-dead-wiring", "{base}", "--json", "{json}"),
        commit_delta: bool = True,
        untracked_files: dict[str, str] | None = None,
    ) -> None:
        nonlocal checks, failures
        checks += 1
        repo = base / f"dw-{cid}"
        base_sha = _init_git_repo(repo, base_files)
        if delta_files:
            if commit_delta:
                _commit_files(repo, delta_files, "change")
            else:
                _write_files(repo, delta_files)
        if untracked_files:
            _write_files(repo, untracked_files)
        json_path = base / f"dw-{cid}.json"
        flags = tuple(base_sha if f == "{base}" else f for f in flags_tpl)
        rc, out = run_gate(repo, flags, json_path)
        report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        got_names = {item["qualified_name"] for item in report.get("dead_wiring", [])}
        got_rule = report.get("rule_counts", {}).get("dead_wiring", 0)
        ok = rc == expected_rc and got_names == expected_names and got_rule == len(expected_names)
        print(f"{'PASS' if ok else 'FAIL'} dw-{cid}: rc={rc} expected={expected_rc} dead={sorted(got_names)}")
        if not ok:
            failures += 1
            print(f"  expected_names={sorted(expected_names)} got_rule={got_rule}\n  out={out[:500]}")

    pr532_files = {
        "src/core/calc.h": (
            "#pragma once\n\n"
            "namespace seppia {\n\n"
            "struct Calc {\n"
            "    int base_val = 0;\n"
            "    int eval(int x) const;\n"
            "};\n\n"
            "int add_one(int x);\n"
            "int pr532_orphan_helper(int x, int y);\n\n"
            "}  // namespace seppia\n"
        ),
        "src/core/calc.cpp": (
            '#include "core/calc.h"\n\n'
            "namespace seppia {\n\n"
            "int Calc::eval(int x) const {\n"
            "    return x + base_val;\n"
            "}\n\n"
            "int add_one(int x) {\n"
            "    return x + 1;\n"
            "}\n\n"
            "int pr532_orphan_helper(int x, int y) {\n"
            "    return x * 3 + y;\n"
            "}\n\n"
            "}  // namespace seppia\n"
        ),
        "tests/cpu/core/calc.cpp": (
            '#include "core/calc.h"\n\n'
            "int test_pr532() {\n"
            "    return seppia::pr532_orphan_helper(2, 5);\n"
            "}\n"
        ),
        "CMakeLists.txt": (
            "add_library(core STATIC src/core/calc.cpp src/core/main.cpp)\n"
            "add_executable(test_calc tests/cpu/core/calc.cpp)\n"
        ),
    }
    run_dw("pr532-helper-only-in-tests", _base_cpp_repo(), pr532_files, 1, {"pr532_orphan_helper"})

    run_dw(
        "dead-inline-header-helper",
        _base_cpp_repo(),
        {
            "src/core/calc.h": (
                _base_cpp_repo()["src/core/calc.h"].replace(
                    "int add_one(int x);",
                    "int add_one(int x);\nconstexpr int dead_inline_fn(int v) noexcept { return v * 2; }",
                )
            ),
            "tests/cpu/core/calc.cpp": (
                '#include "core/calc.h"\nint run_t() { return seppia::dead_inline_fn(4); }\n'
            ),
            "CMakeLists.txt": (
                "add_library(core STATIC src/core/calc.cpp src/core/main.cpp)\n"
                "add_executable(test_calc tests/cpu/core/calc.cpp)\n"
            ),
        },
        1,
        {"dead_inline_fn"},
    )

    run_dw(
        "dead-member-method-hdr-and-cpp",
        _base_cpp_repo(),
        {
            "src/core/calc.h": (
                _base_cpp_repo()["src/core/calc.h"].replace(
                    "int eval(int x) const;",
                    "int eval(int x) const;\n    int unused_scale(int k) const;",
                )
            ),
            "src/core/calc.cpp": (
                _base_cpp_repo()["src/core/calc.cpp"]
                + "\nint seppia::Calc::unused_scale(int k) const {\n    return base_val * k;\n}\n"
            ),
            "tests/cpu/core/calc.cpp": (
                '#include "core/calc.h"\nint run_t() { seppia::Calc c; return c.unused_scale(3); }\n'
            ),
            "CMakeLists.txt": (
                "add_library(core STATIC src/core/calc.cpp src/core/main.cpp)\n"
                "add_executable(test_calc tests/cpu/core/calc.cpp)\n"
            ),
        },
        1,
        {"Calc::unused_scale"},
    )

    run_dw(
        "dead-struct-field-only-in-tests",
        _base_cpp_repo(),
        {
            "src/core/calc.h": (
                _base_cpp_repo()["src/core/calc.h"].replace(
                    "int base_val = 0;",
                    "int base_val = 0;\n    bool enable_turbo_flux = false;",
                )
            ),
            "tests/cpu/core/calc.cpp": (
                '#include "core/calc.h"\nbool run_t() { seppia::Calc c; c.enable_turbo_flux = true; return c.enable_turbo_flux; }\n'
            ),
            "CMakeLists.txt": (
                "add_library(core STATIC src/core/calc.cpp src/core/main.cpp)\n"
                "add_executable(test_calc tests/cpu/core/calc.cpp)\n"
            ),
        },
        1,
        {"Calc::enable_turbo_flux"},
    )

    run_dw(
        "dead-struct-field-variants",
        _base_cpp_repo(),
        {
            "src/core/calc.h": (
                _base_cpp_repo()["src/core/calc.h"].replace(
                    "int base_val = 0;",
                    "int base_val = 0;\n"
                    "    int bucket_id{0};\n"
                    "    unsigned char mask_arr[4]{};\n"
                    "    int multi_a = 1, multi_b = 2;\n"
                    "    void (*dead_cb)(int) = nullptr;",
                )
            ),
        },
        1,
        {"Calc::bucket_id", "Calc::mask_arr", "Calc::multi_a", "Calc::multi_b", "Calc::dead_cb"},
    )

    base_two_tu = _base_cpp_repo()
    base_two_tu["CMakeLists.txt"] = "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/other.cpp)\n"
    base_two_tu["src/core/other.cpp"] = (
        "namespace seppia {\n"
        "int reset_cache() { return 0; }\n"
        "int use_other() { return reset_cache(); }\n"
        "}  // namespace seppia\n"
    )
    run_dw(
        "dead-static-internal-name-collision",
        base_two_tu,
        {
            "src/core/calc.cpp": (
                base_two_tu["src/core/calc.cpp"].replace(
                    "namespace seppia {\n",
                    "namespace seppia {\n\nstatic int reset_cache() { return 42; }\n",
                )
            ),
        },
        1,
        {"reset_cache"},
    )

    run_dw(
        "dead-anon-ns-helper-and-field",
        _base_cpp_repo(),
        {
            "src/core/calc.cpp": (
                _base_cpp_repo()["src/core/calc.cpp"].replace(
                    "namespace seppia {\n",
                    "namespace seppia {\n"
                    "namespace {\n"
                    "struct LocalCfg {\n"
                    "    int dead_limit = 8;\n"
                    "};\n"
                    "int dead_local_fn(int x) { return x + 7; }\n"
                    "}\n",
                )
            ),
        },
        1,
        {"LocalCfg::dead_limit", "dead_local_fn"},
    )

    run_dw(
        "dead-recursive-and-chain",
        _base_cpp_repo(),
        {
            "src/core/calc.cpp": (
                _base_cpp_repo()["src/core/calc.cpp"].replace(
                    "namespace seppia {\n",
                    "namespace seppia {\n"
                    "static int dead_fib(int n) { return n <= 1 ? n : dead_fib(n - 1) + dead_fib(n - 2); }\n"
                    "static int dead_inner(int x) { return x * 5; }\n"
                    "static int dead_outer(int x) { return dead_inner(x) + 1; }\n",
                )
            ),
        },
        1,
        {"dead_fib", "dead_inner", "dead_outer"},
    )

    run_dw(
        "dead-cuda-global-kernel",
        _base_cpp_repo(),
        {
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/kernels/ops.cu)\n",
            "src/kernels/ops.cu": (
                "namespace seppia {\n\n"
                "__global__ void __launch_bounds__(256, 2) dead_warp_kernel(float* dst) {\n"
                "    dst[0] = 1.0f;\n"
                "}\n\n"
                "}  // namespace seppia\n"
            ),
        },
        1,
        {"dead_warp_kernel"},
    )

    run_dw(
        "dead-untracked-new-file-and-base-flag",
        _base_cpp_repo(),
        {},
        1,
        {"untracked_dead_fn"},
        flags_tpl=("--include-tests", "--strict", "--base", "{base}", "--json", "{json}"),
        untracked_files={
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/extra.cpp)\n",
            "src/core/extra.cpp": (
                "namespace seppia {\n\n"
                "int untracked_dead_fn(int v) {\n"
                "    return v + 9;\n"
                "}\n\n"
                "}  // namespace seppia\n"
            ),
        },
    )

    run_dw(
        "comments-and-strings-do-not-mask-dead",
        _base_cpp_repo(),
        {
            "src/core/calc.cpp": (
                _base_cpp_repo()["src/core/calc.cpp"].replace(
                    "return x + 1;",
                    'const char* tag = "masked_dead_fn";\n    return x + (tag[0] != 0 ? 1 : 0);',
                )
                + "\nstatic int masked_dead_fn(int v) { return v; }\n"
            ),
        },
        1,
        {"masked_dead_fn"},
    )

    run_dw(
        "dead-wiring-ok-empty-reason-rejected",
        _base_cpp_repo(),
        {
            "src/core/calc.cpp": (
                _base_cpp_repo()["src/core/calc.cpp"]
                + "\nstatic int empty_ok_fn(int v) { return v; }  // dead-wiring-ok:\n"
            ),
        },
        1,
        {"empty_ok_fn"},
    )

    checks += 1
    bad_repo = base / "dw-invalid-ref"
    _init_git_repo(bad_repo, _base_cpp_repo())
    rc, out = run_gate(bad_repo, ("--strict", "--check-dead-wiring", "nonexistent-ref-xyz"), base / "dw-bad.json")
    ok = rc == 1 and "unable to resolve git base ref" in out
    print(f"{'PASS' if ok else 'FAIL'} dw-invalid-ref-fails-closed: rc={rc}")
    if not ok:
        failures += 1
        print(f"  out={out[:400]}")

    run_dw(
        "live-wired-helper-field-and-cuda",
        _base_cpp_repo(),
        {
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/kernels/ops.cu)\n",
            "src/core/calc.h": (
                "#pragma once\n\n"
                "namespace seppia {\n\n"
                "struct Calc {\n"
                "    int base_val = 0;\n"
                "    int scale_factor = 2;\n"
                "    int eval(int x) const;\n"
                "};\n\n"
                "int add_one(int x);\n"
                "int wired_helper(int x);\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/calc.cpp": (
                '#include "core/calc.h"\n\n'
                "namespace seppia {\n\n"
                "int Calc::eval(int x) const {\n"
                "    return (x + base_val) * scale_factor;\n"
                "}\n\n"
                "int add_one(int x) {\n"
                "    return x + 1;\n"
                "}\n\n"
                "int wired_helper(int x) {\n"
                "    return x * 2;\n"
                "}\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/main.cpp": (
                '#include "core/calc.h"\n\n'
                "int main() {\n"
                "    seppia::Calc c;\n"
                "    return c.eval(seppia::wired_helper(seppia::add_one(1)));\n"
                "}\n"
            ),
            "src/kernels/ops.cu": (
                "namespace seppia {\n\n"
                "__global__ void __launch_bounds__(256) live_warp_kernel(float* dst) {\n"
                "    dst[0] = 1.0f;\n"
                "}\n\n"
                "void launch_ops(float* dst) {\n"
                "    live_warp_kernel<<<1, 32>>>(dst);\n"
                "}\n\n"
                "int run_ops_entry(float* p) { launch_ops(p); return 0; }\n"
                "static const int k_ops_hook = run_ops_entry(nullptr);\n\n"
                "}  // namespace seppia\n"
            ),
        },
        0,
        set(),
    )

    run_dw(
        "exempt-ctor-dtor-op-virtual-override-main",
        _base_cpp_repo(),
        {
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/poly.cpp)\n",
            "src/core/poly.h": (
                "#pragma once\n\n"
                "namespace seppia {\n\n"
                "struct BaseOp {\n"
                "    virtual ~BaseOp() = default;\n"
                "    virtual int run_step(int x) const = 0;\n"
                "    virtual void flush() {}\n"
                "};\n\n"
                "struct DerivedOp final : BaseOp {\n"
                "    int bias_ = 0;\n"
                "    int scale_ = 1;\n"
                "    explicit DerivedOp(int b);\n"
                "    DerivedOp(const DerivedOp&) = delete;\n"
                "    ~DerivedOp() override = default;\n"
                "    int run_step(int x) const override;\n"
                "    void flush() final {}\n"
                "    bool operator==(const DerivedOp& o) const noexcept { return bias_ == o.bias_ && scale_ == o.scale_; }\n"
                "    int operator()(int x) const noexcept { return x * scale_ + bias_; }\n"
                "    explicit operator bool() const noexcept { return scale_ != 0; }\n"
                "};\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/poly.cpp": (
                '#include "core/poly.h"\n\n'
                "namespace seppia {\n\n"
                "DerivedOp::DerivedOp(int b) : bias_(b), scale_{2} {}\n\n"
                "int DerivedOp::run_step(int x) const {\n"
                "    return x * scale_ + bias_;\n"
                "}\n\n"
                "}  // namespace seppia\n"
            ),
        },
        0,
        set(),
    )

    run_dw(
        "exempt-reg-abi-maybe-unused-padding-protocol",
        _base_cpp_repo(),
        {
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/hooks.cpp)\n",
            "include/seppia/pub_api.h": (
                "#pragma once\n\n"
                "namespace seppia {\n"
                "int public_abi_entry(int x);\n"
                "struct PublicStruct {\n"
                "    int public_unused_field = 0;\n"
                "};\n"
                "}  // namespace seppia\n"
            ),
            "src/core/hooks.h": (
                "#pragma once\n\n"
                "namespace seppia {\n\n"
                "struct LayoutPacket {\n"
                "    int active = 0;\n"
                "    unsigned int pad0 = 0;\n"
                "    unsigned char reserved[4]{};\n"
                "    unsigned int : 4;\n"
                "    [[maybe_unused]] int opt_out_field = 0;\n"
                "    int* begin() noexcept { return &active; }\n"
                "    int* end() noexcept { return &active + 1; }\n"
                "};\n\n"
                "[[maybe_unused]] int maybe_unused_decl_fn(int x);\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/hooks.cpp": (
                '#include "core/hooks.h"\n'
                '#include "seppia/pub_api.h"\n\n'
                "namespace seppia {\n\n"
                "int public_abi_entry(int x) {\n"
                "    LayoutPacket p;\n"
                "    p.active = x;\n"
                "    return p.active;\n"
                "}\n\n"
                "int maybe_unused_decl_fn(int x) {\n"
                "    return x + 1;\n"
                "}\n\n"
                'extern "C" int seppia_c_hook(int x) {\n'
                "    return x;\n"
                "}\n\n"
                "__attribute__((constructor)) static void ctor_hook() {}\n\n"
                "static int dead_ok_hook(int x) { return x; }  // dead-wiring-ok: invoked via dlsym\n\n"
                "namespace {\n"
                "struct Registrar {\n"
                "    Registrar(const char*, int (*)(int)) {}\n"
                "};\n"
                "int registered_backend(int x) { return x + 2; }\n"
                'const Registrar k_reg("demo", registered_backend);\n'
                "}\n\n"
                "}  // namespace seppia\n"
            ),
        },
        0,
        set(),
    )

    pre_dead = _base_cpp_repo()
    pre_dead["src/core/calc.h"] = pre_dead["src/core/calc.h"].replace(
        "int base_val = 0;",
        "int base_val = 0;\n    int legacy_unused_field = 0;",
    )
    pre_dead["src/core/calc.cpp"] = (
        pre_dead["src/core/calc.cpp"] + "\nstatic int legacy_dead_fn(int x) { return x; }\n"
    )
    run_dw(
        "preexisting-dead-edited-not-flagged",
        pre_dead,
        {
            "src/core/calc.h": pre_dead["src/core/calc.h"].replace(
                "int legacy_unused_field = 0;",
                "int legacy_unused_field = 7;",
            ),
            "src/core/calc.cpp": pre_dead["src/core/calc.cpp"].replace(
                "static int legacy_dead_fn(int x) { return x; }",
                "static int legacy_dead_fn(int x, int y = 0) { return x + y; }",
            ),
        },
        0,
        set(),
    )

    checks += 1
    ren_repo = base / "dw-renamed-file-and-class"
    ren_base_files = _base_cpp_repo()
    ren_base_files["CMakeLists.txt"] = "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/old_tier.cpp)\n"
    ren_base_files["src/core/old_tier.h"] = (
        "#pragma once\n\n"
        "namespace seppia {\n\n"
        "class OldTier {\n"
        "  public:\n"
        "    int pre_dead(int x) const;\n"
        "    int live_fn(int x) const;\n"
        "    int scale_a = 1;\n"
        "    int scale_b = 2;\n"
        "    int scale_c = 3;\n"
        "};\n\n"
        "}  // namespace seppia\n"
    )
    ren_base_files["src/core/old_tier.cpp"] = (
        '#include "core/old_tier.h"\n\n'
        "namespace seppia {\n\n"
        "int OldTier::pre_dead(int x) const {\n"
        "    int v = x + scale_a;\n"
        "    v += scale_b;\n"
        "    v += scale_c;\n"
        "    return v;\n"
        "}\n\n"
        "int OldTier::live_fn(int x) const {\n"
        "    int v = x * scale_a;\n"
        "    v += scale_b;\n"
        "    v += scale_c;\n"
        "    return v;\n"
        "}\n\n"
        "}  // namespace seppia\n"
    )
    ren_base_files["src/core/main.cpp"] = (
        '#include "core/calc.h"\n'
        '#include "core/old_tier.h"\n\n'
        "int main() {\n"
        "    seppia::Calc c;\n"
        "    seppia::OldTier t;\n"
        "    return c.eval(seppia::add_one(t.live_fn(1)));\n"
        "}\n"
    )
    ren_base_sha = _init_git_repo(ren_repo, ren_base_files)
    _git(ren_repo, "mv", "src/core/old_tier.h", "src/core/new_tier.h")
    _git(ren_repo, "mv", "src/core/old_tier.cpp", "src/core/new_tier.cpp")
    _commit_files(
        ren_repo,
        {
            "CMakeLists.txt": "add_library(core STATIC src/core/calc.cpp src/core/main.cpp src/core/new_tier.cpp)\n",
            "src/core/new_tier.h": (
                "#pragma once\n\n"
                "namespace seppia {\n\n"
                "class NewTier {\n"
                "  public:\n"
                "    int pre_dead(int x) const;\n"
                "    int brand_new_dead(int x) const;\n"
                "    int live_fn(int x) const;\n"
                "    int scale_a = 1;\n"
                "    int scale_b = 2;\n"
                "    int scale_c = 3;\n"
                "};\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/new_tier.cpp": (
                '#include "core/new_tier.h"\n\n'
                "namespace seppia {\n\n"
                "int NewTier::pre_dead(int x) const {\n"
                "    int v = x + scale_a;\n"
                "    v += scale_b;\n"
                "    v += scale_c;\n"
                "    return v;\n"
                "}\n\n"
                "int NewTier::brand_new_dead(int x) const { return x + 9; }\n\n"
                "int NewTier::live_fn(int x) const {\n"
                "    int v = x * scale_a;\n"
                "    v += scale_b;\n"
                "    v += scale_c;\n"
                "    return v;\n"
                "}\n\n"
                "}  // namespace seppia\n"
            ),
            "src/core/main.cpp": (
                '#include "core/calc.h"\n'
                '#include "core/new_tier.h"\n\n'
                "int main() {\n"
                "    seppia::Calc c;\n"
                "    seppia::NewTier t;\n"
                "    return c.eval(seppia::add_one(t.live_fn(1)));\n"
                "}\n"
            ),
        },
        "rename-tier",
    )
    ren_json = base / "dw-renamed-file-and-class.json"
    rc_ren, out_ren = run_gate(
        ren_repo,
        ("--include-tests", "--strict", "--check-dead-wiring", ren_base_sha, "--json", "{json}"),
        ren_json,
    )
    ren_rep = json.loads(ren_json.read_text(encoding="utf-8")) if ren_json.is_file() else {}
    ren_names = {item["qualified_name"] for item in ren_rep.get("dead_wiring", [])}
    ok_ren = rc_ren == 1 and ren_names == {"NewTier::brand_new_dead"}
    print(f"{'PASS' if ok_ren else 'FAIL'} dw-renamed-file-and-class: rc={rc_ren} dead={sorted(ren_names)}")
    if not ok_ren:
        failures += 1
        print(f"  out={out_ren[:400]}")

    run_dw("clean-no-diff", _base_cpp_repo(), {}, 0, set())

    checks += 1
    md_repo = base / "dw-markdown-and-dedup"
    md_base = _init_git_repo(md_repo, _base_cpp_repo())
    _commit_files(md_repo, pr532_files, "pr532")
    md_json = base / "dw-markdown-and-dedup.json"
    rc_md, out_md = run_gate(
        md_repo,
        ("--include-tests", "--strict", "--markdown", "--check-dead-wiring", md_base, "--json", "{json}"),
        md_json,
    )
    md_rep = json.loads(md_json.read_text(encoding="utf-8")) if md_json.is_file() else {}
    dw_list = md_rep.get("dead_wiring", [])
    ok_md = (
        rc_md == 1
        and len(dw_list) == 1
        and dw_list[0]["file"] == "src/core/calc.cpp"
        and "dead_wiring" in out_md
        and "pr532_orphan_helper" in out_md
    )
    print(f"{'PASS' if ok_md else 'FAIL'} dw-markdown-and-dedup-prefers-def: rc={rc_md} file={dw_list[0]['file'] if dw_list else None}")
    if not ok_md:
        failures += 1
        print(f"  dw_list={dw_list}\n  out={out_md[:400]}")

    run_dw(
        "template-out-of-line-and-digit-separators",
        _base_cpp_repo(),
        {
            "src/core/calc.h": (
                _base_cpp_repo()["src/core/calc.h"].replace(
                    "int add_one(int x);",
                    "int add_one(int x);\n"
                    "template <typename T>\n"
                    "struct Ring {\n"
                    "    static constexpr int k_cap = 1'000;\n"
                    "    int live_size() const { return k_cap; }\n"
                    "    int dead_push(T v);\n"
                    "};\n"
                    "template <typename T>\n"
                    "int Ring<T>::dead_push(T v) { return static_cast<int>(v) + 1'000; }\n",
                )
            ),
            "src/core/main.cpp": (
                '#include "core/calc.h"\n\n'
                "int main() {\n"
                "    seppia::Calc c;\n"
                "    seppia::Ring<int> r;\n"
                "    return c.eval(seppia::add_one(r.live_size()));\n"
                "}\n"
            ),
        },
        1,
        {"Ring::dead_push"},
    )

    checks += 1
    sys.path.insert(0, str(GATE.parent))
    import premerge_gate as pg  # noqa: E402

    pg_repo = base / "dw-premerge-autodetect"
    pg_base = _init_git_repo(pg_repo, _base_cpp_repo())
    _git(pg_repo, "update-ref", "refs/remotes/origin/main", pg_base)
    orig_root = pg.ROOT
    try:
        pg.ROOT = pg_repo
        clean_det = pg._detect_dead_wiring_base()
        _write_files(pg_repo, {"src/core/calc.cpp": _base_cpp_repo()["src/core/calc.cpp"] + "\n"})
        dirty_det = pg._detect_dead_wiring_base()
        _git(pg_repo, "checkout", "--", "src/core/calc.cpp")
        _commit_files(pg_repo, {"README.md": "hello\n"}, "diverge")
        diverged_det = pg._detect_dead_wiring_base()
    finally:
        pg.ROOT = orig_root
    ok_pg = clean_det is None and dirty_det == pg_base and diverged_det == pg_base
    print(f"{'PASS' if ok_pg else 'FAIL'} dw-premerge-autodetect: clean={clean_det} dirty={dirty_det == pg_base} diverged={diverged_det == pg_base}")
    if not ok_pg:
        failures += 1

    return checks, failures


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
            ("ctest-missing-mt-count", "ctest_missing_mt_bad", "ctest_missing_mt", 6),
            ("ctest-missing-sfast-count", "ctest_missing_sfast_bad", "ctest_missing_sanitizer_fast", 1),
            ("l0-fast-skips-budget-count", "l0_fast_skips_budget_bad", "l0_fast_skips_budget_oom", 3),
            ("java-slop-name-bad-count", "java_slop_name_bad", "java_slop_name", 24),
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

        dw_checks, dw_failures = _run_dead_wiring_tests(base)
        checks += dw_checks
        failures += dw_failures

        # T0 rules: dynamic SEPPIA_RUNTIME_FAMILIES, skip_gpu_return_zero, fake_model_in_src, inline seppia_add_test keywords
        checks += 1
        t0_repo = base / "t0-rules"
        (t0_repo / "src" / "nn").mkdir(parents=True, exist_ok=True)
        (t0_repo / "src" / "engine").mkdir(parents=True, exist_ok=True)
        (t0_repo / "tests" / "l0").mkdir(parents=True, exist_ok=True)
        (t0_repo / "tests" / "cpu").mkdir(parents=True, exist_ok=True)
        (t0_repo / "CMakeLists.txt").write_text(
            "set(SEPPIA_RUNTIME_FAMILIES zebra)\n"
            "seppia_add_test(cpu thr tests/cpu/thr.cpp MT)\n"
            "seppia_add_test(l0 gpu_t tests/l0/gpu_t.cpp SANITIZER_KERNEL)\n",
            encoding="utf-8",
        )
        (t0_repo / "src" / "nn" / "zebra_layer.cpp").write_text("namespace seppia {}\n", encoding="utf-8")
        (t0_repo / "src" / "engine" / "bad.cpp").write_text("struct FakeModel {};\n", encoding="utf-8")
        (t0_repo / "tests" / "cpu" / "bad_fake.cpp").write_text("struct FakeEngine {};\n", encoding="utf-8")
        (t0_repo / "tests" / "cpu" / "thr.cpp").write_text("std::thread t([]{});\n", encoding="utf-8")
        (t0_repo / "tests" / "l0" / "gpu_t.cpp").write_text(
            'bool f = (arg == "--fast");\n'
            "int a() { if (skip_without_gpu()) return 77; return 0; }\n"
            "int b() { if (!require_gpu()) return 0; return 0; }\n",
            encoding="utf-8",
        )
        t0_rep = ss.scan_repo(t0_repo, include_tests=True)
        rc_map = t0_rep.get("rule_counts", {})
        ok = (
            rc_map.get("shared_family_filename", 0) == 1
            and rc_map.get("skip_gpu_return_zero", 0) == 2
            and rc_map.get("fake_model_in_src", 0) == 2
            and rc_map.get("ctest_missing_mt", 0) == 0
            and rc_map.get("ctest_missing_sanitizer_fast", 0) == 0
        )
        print(f"{'PASS' if ok else 'FAIL'} t0-dynamic-families-and-rules: rules={rc_map}")
        if not ok:
            failures += 1

        # Wave C1-A ratchets: family_duplicate_boilerplate, family_direct_head_launch, probe_hardcoded_graph_bytes
        checks += 1
        c1a_repo = base / "c1a-ratchets"
        (c1a_repo / "src" / "models" / "zebra").mkdir(parents=True, exist_ok=True)
        (c1a_repo / "CMakeLists.txt").write_text(
            "set(SEPPIA_RUNTIME_FAMILIES zebra)\n"
            "add_library(z STATIC src/models/zebra/bad.cpp src/models/zebra/probe.cpp src/models/zebra/ok.cpp)\n",
            encoding="utf-8",
        )
        (c1a_repo / "src" / "models" / "zebra" / "bad.cpp").write_text(
            "struct StepGraphKey { int r; };\n"
            "struct StepIoBuffer { int x; };\n"
            "class Loader {};\n"
            "void repack_moe_s8tc_layer() {}\n"
            "void run_zebra_elastic_kv() {}\n"
            "void f() {\n"
            "    kernels::head::pruned::argmax();\n"
            "    kernels::dense::s8tc_q6k_topk();\n"
            "}\n",
            encoding="utf-8",
        )
        (c1a_repo / "src" / "models" / "zebra" / "probe.cpp").write_text(
            "constexpr std::size_t k_slot_graph_bytes = 64u << 20;\n"
            "void p() {\n"
            "    for (std::size_t i = 0; i < kv::k_format_count; ++i) {}\n"
            "}\n",
            encoding="utf-8",
        )
        (c1a_repo / "src" / "models" / "zebra" / "ok.cpp").write_text(
            "void ok() {\n"
            "    models::repack_moe_s8tc_layer();\n"
            "    nn::LmHead head{};\n"
            "    (void)head;\n"
            "}\n",
            encoding="utf-8",
        )
        c1a_rep = ss.scan_repo(c1a_repo)
        c1a_rc = c1a_rep.get("rule_counts", {})
        c1a_files = {
            e["file"]: [h["rule"] for h in e["hits"]]
            for files in c1a_rep.get("slices", {}).values()
            for e in files
        }
        c1a_ok = (
            c1a_rc.get("family_duplicate_boilerplate", 0) == 5
            and c1a_rc.get("family_direct_head_launch", 0) == 2
            and c1a_rc.get("probe_hardcoded_graph_bytes", 0) == 2
            and "src/models/zebra/ok.cpp" not in c1a_files
        )
        print(f"{'PASS' if c1a_ok else 'FAIL'} c1a-family-ratchets: rules={c1a_rc}")
        if not c1a_ok:
            failures += 1

        # Wave C1-B ratchets: no_family_mtp_slots_file, family_solo_sampler_fork, family_spec_batch_ceiling
        checks += 1
        c1b_repo = base / "c1b-ratchets"
        (c1b_repo / "src" / "models" / "zebra" / "mtp").mkdir(parents=True, exist_ok=True)
        (c1b_repo / "CMakeLists.txt").write_text(
            "set(SEPPIA_RUNTIME_FAMILIES zebra)\n"
            "add_library(z STATIC src/models/zebra/bad.cpp src/models/zebra/big.cpp "
            "src/models/zebra/ok.cpp src/models/zebra/mtp/slots.cpp)\n",
            encoding="utf-8",
        )
        (c1b_repo / "src" / "models" / "zebra" / "mtp" / "slots.cpp").write_text(
            "namespace seppia::zebra {\n}\n",
            encoding="utf-8",
        )
        (c1b_repo / "src" / "models" / "zebra" / "bad.cpp").write_text(
            "struct TreeModeResetGuard {};\n"
            "struct PendingGdnState {};\n"
            "class ZebraHybridMtpDrafter {};\n"
            "void f() {\n"
            "    models::LogitModifier m{};\n"
            "    (void)sample_token_host();\n"
            "    (void)m;\n"
            "}\n",
            encoding="utf-8",
        )
        big_lines = "\n".join("    x += 1;" for _ in range(125))
        (c1b_repo / "src" / "models" / "zebra" / "big.cpp").write_text(
            "void Model::run_spec_decode(int x) {\n"
            f"{big_lines}\n"
            "}\n"
            "void Model::step_batch(int x) {\n"
            f"{big_lines}\n"
            "}\n",
            encoding="utf-8",
        )
        (c1b_repo / "src" / "models" / "zebra" / "ok.cpp").write_text(
            "void Model::run_spec_decode(int x) {\n"
            "    (void)x;\n"
            "}\n"
            "void Model::step_batch(int x) {\n"
            "    (void)x;\n"
            "}\n",
            encoding="utf-8",
        )
        c1b_rep = ss.scan_repo(c1b_repo)
        c1b_rc = c1b_rep.get("rule_counts", {})
        c1b_files = {
            e["file"]: [h["rule"] for h in e["hits"]]
            for files in c1b_rep.get("slices", {}).values()
            for e in files
        }
        c1b_ok = (
            c1b_rc.get("no_family_mtp_slots_file", 0) == 1
            and c1b_rc.get("family_solo_sampler_fork", 0) == 5
            and c1b_rc.get("family_spec_batch_ceiling", 0) == 0
            and c1b_rc.get("long_func", 0) == 0
            and "src/models/zebra/ok.cpp" not in c1b_files
            and "src/models/zebra/big.cpp" not in c1b_files
        )
        print(f"{'PASS' if c1b_ok else 'FAIL'} c1b-family-ratchets: rules={c1b_rc}")
        if not c1b_ok:
            failures += 1

        # Wave 4B permanent anti-slop ratchets
        checks += 1
        w4_repo = base / "wave4b-ratchets"
        (w4_repo / "src" / "engine").mkdir(parents=True, exist_ok=True)
        (w4_repo / "src" / "spec").mkdir(parents=True, exist_ok=True)
        (w4_repo / "include" / "seppia").mkdir(parents=True, exist_ok=True)
        (w4_repo / "tests" / "cpu" / "engine").mkdir(parents=True, exist_ok=True)
        (w4_repo / "src" / "engine" / "foo_host.cpp").write_text("namespace seppia::engine {}\n", encoding="utf-8")
        (w4_repo / "tests" / "cpu" / "engine" / "bar_core.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
        (w4_repo / "src" / "engine" / "bag.h").write_text(
            "#pragma once\n"
            "#include <functional>\n"
            "namespace seppia::engine {\n"
            "struct BadOps {\n"
            "    std::function<void()> a;\n"
            "    std::function<int(int)> b;\n"
            "    std::function<bool()> c;\n"
            "};\n"
            "}  // namespace seppia::engine\n",
            encoding="utf-8",
        )
        (w4_repo / "src" / "spec" / "bad_cuda.h").write_text(
            "#pragma once\n"
            "#ifdef SEPPIA_HAS_CUDA\n"
            "int x();\n"
            "#endif\n",
            encoding="utf-8",
        )
        (w4_repo / "include" / "seppia" / "legacy.h").write_text(
            "#pragma once\n"
            "namespace seppia::image {}\n"
            "namespace seppia::model {}\n"
            "using A = seppia::admission::v084::Foo;\n"
            "using B = seppia::gpu::v084::Bar;\n",
            encoding="utf-8",
        )
        w4_rep = ss.scan_repo(w4_repo, include_tests=True)
        w4_rc = w4_rep.get("rule_counts", {})
        w4_ok = (
            w4_rc.get("host_split_filename", 0) == 3
            and w4_rc.get("callback_bag_struct", 0) == 1
            and w4_rc.get("cuda_ifdef_in_shared_header", 0) == 1
            and w4_rc.get("banned_legacy_namespace", 0) == 4
        )
        print(f"{'PASS' if w4_ok else 'FAIL'} wave4b-anti-slop-ratchets: rules={w4_rc}")
        if not w4_ok:
            failures += 1

        # Wave 5F-2 permanent Pillar-5 ratchets (positive + negative self-tests)
        # 1. folder_namespace_law (positive + negative)
        checks += 2
        w5_ns_bad = base / "w5-ns-bad"
        for rel, body in (
            ("src/spec/a.cpp", "namespace seppia::draft { int x = 0; }\n"),
            ("src/cuda/b.cpp", "namespace seppia::dma { int x = 0; }\n"),
            ("src/moe/c.cpp", "namespace seppia::spill { int x = 0; }\n"),
            ("src/mem/d.cpp", "namespace seppia::gpu { int x = 0; }\n"),
            ("src/models/common/e.cpp", "namespace seppia::kv { int x = 0; }\n"),
            ("src/core/f.cpp", "namespace seppia::stray_ns { int x = 0; }\n"),
        ):
            p = w5_ns_bad / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        r_ns_bad = ss.scan_repo(w5_ns_bad).get("rule_counts", {})
        ok_ns_bad = r_ns_bad.get("folder_namespace_law", 0) == 6
        print(f"{'PASS' if ok_ns_bad else 'FAIL'} w5-folder-namespace-law-pos: rules={r_ns_bad}")
        if not ok_ns_bad:
            failures += 1

        w5_ns_ok = base / "w5-ns-ok"
        for rel, body in (
            ("include/seppia/gpu.h", "#pragma once\nnamespace seppia::gpu { struct Facts {}; }\n"),
            ("include/seppia/kv.h", "#pragma once\nnamespace seppia::kv { enum class Format { bf16 }; }\n"),
            ("src/cuda/device.cpp", "namespace seppia::gpu { int probe() { return 0; } }\n"),
            ("src/moe/cache.cpp", "namespace seppia::moe { struct Cache {}; }\n"),
        ):
            p = w5_ns_ok / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        r_ns_ok = ss.scan_repo(w5_ns_ok).get("rule_counts", {})
        ok_ns_ok = r_ns_ok.get("folder_namespace_law", 0) == 0
        print(f"{'PASS' if ok_ns_ok else 'FAIL'} w5-folder-namespace-law-neg: rules={r_ns_ok}")
        if not ok_ns_ok:
            failures += 1

        # 2. no_host_or_cpu_twin_cmake_target (positive + negative)
        checks += 2
        w5_cm_bad = base / "w5-cmake-bad"
        (w5_cm_bad / "src" / "tier").mkdir(parents=True, exist_ok=True)
        (w5_cm_bad / "src" / "tier" / "slab.cpp").write_text("namespace seppia::tier {}\n", encoding="utf-8")
        (w5_cm_bad / "CMakeLists.txt").write_text(
            "seppia_static_library(seppia_tier_host src/tier/slab.cpp)\n"
            "add_library(seppia_vision_cpu STATIC src/tier/slab.cpp)\n",
            encoding="utf-8",
        )
        r_cm_bad = ss.scan_repo(w5_cm_bad).get("rule_counts", {})
        ok_cm_bad = r_cm_bad.get("no_host_or_cpu_twin_cmake_target", 0) == 2
        print(f"{'PASS' if ok_cm_bad else 'FAIL'} w5-cmake-twin-pos: rules={r_cm_bad}")
        if not ok_cm_bad:
            failures += 1

        w5_cm_ok = base / "w5-cmake-ok"
        (w5_cm_ok / "src" / "tier").mkdir(parents=True, exist_ok=True)
        (w5_cm_ok / "src" / "tier" / "slab.cpp").write_text("namespace seppia::tier {}\n", encoding="utf-8")
        (w5_cm_ok / "CMakeLists.txt").write_text(
            "seppia_static_library(seppia_tier_slab src/tier/slab.cpp)\n"
            "seppia_static_library(seppia_kernels_cpu_moe src/tier/slab.cpp)\n"
            "seppia_static_library(seppia_models_probe src/tier/slab.cpp)\n",
            encoding="utf-8",
        )
        r_cm_ok = ss.scan_repo(w5_cm_ok).get("rule_counts", {})
        ok_cm_ok = r_cm_ok.get("no_host_or_cpu_twin_cmake_target", 0) == 0
        print(f"{'PASS' if ok_cm_ok else 'FAIL'} w5-cmake-twin-neg: rules={r_cm_ok}")
        if not ok_cm_ok:
            failures += 1

        # 3. tests_l0_mirrored_layout (positive + negative)
        checks += 2
        w5_l0_bad = base / "w5-l0-bad"
        for rel in (
            "tests/l0/root_stray.cpp",
            "tests/l0/kernels/kernels_foo.cpp",
            "tests/l0/cuda/core_bar.cpp",
            "tests/l0/models/models_baz.cpp",
            "tests/l0/tier/tier_qux.cpp",
            "tests/l0/nn/nn_layers.cpp",
        ):
            p = w5_l0_bad / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("int main() { return 0; }\n", encoding="utf-8")
        r_l0_bad = ss.scan_repo(w5_l0_bad, include_tests=True).get("rule_counts", {})
        ok_l0_bad = r_l0_bad.get("tests_l0_mirrored_layout", 0) == 6
        print(f"{'PASS' if ok_l0_bad else 'FAIL'} w5-tests-l0-layout-pos: rules={r_l0_bad}")
        if not ok_l0_bad:
            failures += 1

        w5_l0_ok = base / "w5-l0-ok"
        for rel in (
            "tests/l0/kernels/attn_decode.cpp",
            "tests/l0/cuda/cuda_memory.cpp",
            "tests/l0/models/family_contract.cpp",
            "tests/l0/tier/disk_pinned.cpp",
            "tests/l0/nn/layers.cpp",
        ):
            p = w5_l0_ok / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("int main() { return 0; }\n", encoding="utf-8")
        r_l0_ok = ss.scan_repo(w5_l0_ok, include_tests=True).get("rule_counts", {})
        ok_l0_ok = r_l0_ok.get("tests_l0_mirrored_layout", 0) == 0
        print(f"{'PASS' if ok_l0_ok else 'FAIL'} w5-tests-l0-layout-neg: rules={r_l0_ok}")
        if not ok_l0_ok:
            failures += 1

        # 4. cuda_ifdef_in_shared_header extended dirs (positive + negative)
        checks += 2
        w5_ci_bad = base / "w5-ci-bad"
        for rel, body in (
            ("include/seppia/a.h", "#pragma once\n#if SEPPIA_HAS_CUDA\nint a();\n#endif\n"),
            ("src/moe/b.h", "#pragma once\n#ifdef SEPPIA_HAS_CUDA\nint b();\n#endif\n"),
            ("src/lora/c.h", "#pragma once\n#ifndef SEPPIA_HAS_CUDA\nint c();\n#endif\n"),
        ):
            p = w5_ci_bad / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        r_ci_bad = ss.scan_repo(w5_ci_bad).get("rule_counts", {})
        ok_ci_bad = r_ci_bad.get("cuda_ifdef_in_shared_header", 0) == 3
        print(f"{'PASS' if ok_ci_bad else 'FAIL'} w5-shared-cuda-ifdef-pos: rules={r_ci_bad}")
        if not ok_ci_bad:
            failures += 1

        w5_ci_ok = base / "w5-ci-ok"
        for rel in ("include/seppia/a.h", "src/moe/b.h", "src/lora/c.h"):
            p = w5_ci_ok / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("#pragma once\nnamespace seppia { int ok(); }\n", encoding="utf-8")
        r_ci_ok = ss.scan_repo(w5_ci_ok).get("rule_counts", {})
        ok_ci_ok = r_ci_ok.get("cuda_ifdef_in_shared_header", 0) == 0
        print(f"{'PASS' if ok_ci_ok else 'FAIL'} w5-shared-cuda-ifdef-neg: rules={r_ci_ok}")
        if not ok_ci_ok:
            failures += 1

        # 5. single_public_quant_enum (positive + negative)
        checks += 2
        w5_qe_bad = base / "w5-qe-bad"
        (w5_qe_bad / "include" / "seppia").mkdir(parents=True, exist_ok=True)
        (w5_qe_bad / "src" / "nn").mkdir(parents=True, exist_ok=True)
        (w5_qe_bad / "include" / "seppia" / "bad_q.h").write_text(
            "#pragma once\nnamespace seppia::weights { enum class Storage { bf16 }; }\n",
            encoding="utf-8",
        )
        (w5_qe_bad / "src" / "nn" / "dup_q.cpp").write_text(
            "namespace seppia::nn {\n"
            "int my_block_bytes(weights::QuantFormat f) {\n"
            "    switch (f) { case weights::QuantFormat::q4_k: return 144; default: return 0; }\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        r_qe_bad = ss.scan_repo(w5_qe_bad).get("rule_counts", {})
        ok_qe_bad = r_qe_bad.get("single_public_quant_enum", 0) == 2
        print(f"{'PASS' if ok_qe_bad else 'FAIL'} w5-single-quant-enum-pos: rules={r_qe_bad}")
        if not ok_qe_bad:
            failures += 1

        w5_qe_ok = base / "w5-qe-ok"
        (w5_qe_ok / "src" / "weights").mkdir(parents=True, exist_ok=True)
        (w5_qe_ok / "src" / "kernels" / "attn").mkdir(parents=True, exist_ok=True)
        (w5_qe_ok / "src" / "weights" / "wire.h").write_text(
            "#pragma once\nnamespace seppia::weights { enum class Storage { bf16 }; }\n",
            encoding="utf-8",
        )
        (w5_qe_ok / "src" / "kernels" / "attn" / "kv_sz.h").write_text(
            "#pragma once\nnamespace seppia::kernels { inline int kv_block_bytes(kv::Format f) {\n"
            "    switch (f) { case kv::Format::bf16: return 32; default: return 0; }\n"
            "} }\n",
            encoding="utf-8",
        )
        r_qe_ok = ss.scan_repo(w5_qe_ok).get("rule_counts", {})
        ok_qe_ok = r_qe_ok.get("single_public_quant_enum", 0) == 0
        print(f"{'PASS' if ok_qe_ok else 'FAIL'} w5-single-quant-enum-neg: rules={r_qe_ok}")
        if not ok_qe_ok:
            failures += 1

        # 6. namespace_stutter (positive + negative)
        checks += 2
        w5_st_bad = base / "w5-stutter-bad"
        for rel, body in (
            ("src/moe/a.h", "#pragma once\nnamespace seppia::moe { struct MoeCache {}; class SpillMoe {}; void report_moe_stats(); }\n"),
            ("src/mem/b.h", "#pragma once\nnamespace seppia::mem { struct MemPlan {}; }\n"),
            ("src/cuda/c.h", "#pragma once\nnamespace seppia::cuda { struct CudaGraph {}; }\n"),
            ("src/spec/d.h", "#pragma once\nnamespace seppia::spec { class SpecVerifyRun {}; }\n"),
        ):
            p = w5_st_bad / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        r_st_bad = ss.scan_repo(w5_st_bad).get("rule_counts", {})
        ok_st_bad = r_st_bad.get("namespace_stutter", 0) == 6
        print(f"{'PASS' if ok_st_bad else 'FAIL'} w5-namespace-stutter-pos: rules={r_st_bad}")
        if not ok_st_bad:
            failures += 1

        w5_st_ok = base / "w5-stutter-ok"
        for rel, body in (
            ("src/moe/a.h", "#pragma once\nnamespace seppia::moe { struct Cache {}; class Spill {}; void report_cache_stats(); }\n"),
            ("src/mem/b.h", "#pragma once\nnamespace seppia::mem { struct Plan {}; }\n"),
            ("src/cuda/c.h", "#pragma once\nnamespace seppia::cuda { struct Graph {}; }\n"),
            ("src/spec/d.h", "#pragma once\nnamespace seppia::spec { class VerifyRun {}; }\n"),
        ):
            p = w5_st_ok / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        r_st_ok = ss.scan_repo(w5_st_ok).get("rule_counts", {})
        ok_st_ok = r_st_ok.get("namespace_stutter", 0) == 0
        print(f"{'PASS' if ok_st_ok else 'FAIL'} w5-namespace-stutter-neg: rules={r_st_ok}")
        if not ok_st_ok:
            failures += 1

        # 7. drafter_dynamic_cast (positive + negative)
        checks += 2
        s3_dc_bad = base / "s3-dc-bad"
        (s3_dc_bad / "src" / "spec").mkdir(parents=True, exist_ok=True)
        (s3_dc_bad / "src" / "spec" / "cast_bad.cpp").write_text(
            "namespace seppia::spec {\n"
            "void f(Drafter* d) { auto* m = dynamic_cast<MtpDrafter*>(d); (void)m; }\n"
            "}\n",
            encoding="utf-8",
        )
        r_dc_bad = ss.scan_repo(s3_dc_bad).get("rule_counts", {})
        ok_dc_bad = r_dc_bad.get("drafter_dynamic_cast", 0) == 1
        print(f"{'PASS' if ok_dc_bad else 'FAIL'} s3-drafter-dynamic-cast-pos: rules={r_dc_bad}")
        if not ok_dc_bad:
            failures += 1

        s3_dc_ok = base / "s3-dc-ok"
        (s3_dc_ok / "src" / "spec").mkdir(parents=True, exist_ok=True)
        (s3_dc_ok / "src" / "spec" / "cast_ok.cpp").write_text(
            "namespace seppia::spec {\n"
            "void f(Drafter* d) { auto* b = d->batch(); (void)b; }\n"
            "}\n",
            encoding="utf-8",
        )
        r_dc_ok = ss.scan_repo(s3_dc_ok).get("rule_counts", {})
        ok_dc_ok = r_dc_ok.get("drafter_dynamic_cast", 0) == 0
        print(f"{'PASS' if ok_dc_ok else 'FAIL'} s3-drafter-dynamic-cast-neg: rules={r_dc_ok}")
        if not ok_dc_ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
