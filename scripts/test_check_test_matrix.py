#!/usr/bin/env python3
"""Unit self-tests for scripts/check_test_matrix.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import check_test_matrix as mod  # noqa: E402


def _make_minimal_valid_repo(root: Path) -> None:
    (root / "cmake").mkdir(parents=True, exist_ok=True)
    (root / "cmake" / "SeppiaTargets.cmake").write_text(
        "function(seppia_add_test label name)\n"
        "  cmake_parse_arguments(ARG \"MT;SANITIZER_KERNEL;SANITIZER_LIFECYCLE;RUN_SERIAL\" \"TIMEOUT;PROCESSORS\" \"COMMAND;ENVIRONMENT;DEPENDS\" ${ARGN})\n"
        "endfunction()\n",
        encoding="utf-8",
    )
    (root / "cmake" / "SeppiaConfig.cmake.in").write_text(
        'set(SEPPIA_STATIC_CRT "@SEPPIA_STATIC_CRT@")\n'
        'set(SEPPIA_SDK_MSVC_CRT "MD")\n'
        "if(MSVC AND DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)\n"
        '  message(FATAL_ERROR "LNK2038")\n'
        "endif()\n"
        "foreach(_v IN ITEMS CMAKE_CXX_FLAGS)\n"
        "endforeach()\n",
        encoding="utf-8",
    )
    (root / "CMakeLists.txt").write_text(
        "option(SEPPIA_STATIC_CRT \"\" OFF)\n"
        "set(CMAKE_MSVC_RUNTIME_LIBRARY \"MultiThreadedDLL\")\n"
        "set(CMAKE_CUDA_RUNTIME_LIBRARY Static)\n"
        "set(_cudart CUDA::cudart_static)\n"
        "if(SEPPIA_STATIC_CRT)\n"
        "  add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)\n"
        "endif()\n"
        "set(SEPPIA_RUNTIME_FAMILIES alpha)\n"
        "set(_msvc_flags /W4 /we4062)\n"
        "set(_cxx_flags -Wall -Werror=switch)\n"
        "\"-Xcompiler=/utf-8,/we4062\"\n"
        "seppia_static_library(seppia_cli src/cli/args.cpp)\n"
        "seppia_add_test(cpu sdk_headers_abi tests/cpu/core/sdk_headers_abi.cpp seppia::sdk)\n"
        "target_compile_definitions(seppia_core PUBLIC SEPPIA_ENABLE_FAULT_INJECTION=1)\n"
        "seppia_add_test(cpu nn_ctx tests/cpu/nn/ctx.cpp seppia_core MT)\n"
        "seppia_add_test(cpu nn_ctx_exactness_invariants tests/cpu/nn/ctx_exactness_invariants.cpp seppia_core MT)\n"
        "seppia_add_test(cpu serve_route_contract tests/cpu/serve/route_contract.cpp seppia_serve MT)\n"
        "seppia_add_test(cpu cli_flag_contract tests/cpu/cli/flag_contract.cpp seppia_cli MT)\n"
        "seppia_add_test(cpu seppia_vopr tests/cpu/engine/seppia_vopr.cpp seppia_core)\n"
        "seppia_add_test(cpu seppia_vopr_mt tests/cpu/engine/seppia_vopr_mt.cpp seppia_core MT)\n"
        "seppia_add_test(cpu soak_7day_virtual_clock tests/cpu/engine/soak_7day_virtual_clock.cpp seppia_core MT)\n"
        "seppia_add_test(cpu fuzz_corpus_replay tests/fuzz/fuzz_corpus_replay.cpp seppia_core MT)\n"
        "seppia_add_test(cpu weights_quant_contract tests/cpu/weights/quant_contract.cpp seppia_mem MT)\n"
        "seppia_add_test(l0 quant_kernel_contract tests/l0/kernels/quant_kernel_contract.cpp seppia_nn SANITIZER_KERNEL)\n"
        "seppia_add_test(cpu family_cpu_contract tests/cpu/models/family_contract.cpp seppia_test_family_laws_contract)\n"
        "seppia_add_test(l0 family_contract tests/l0/models/family_contract.cpp seppia_test_family_laws SANITIZER_LIFECYCLE)\n"
        "seppia_add_test(l1 real_weight_contract tests/l1/real_weight_contract.cpp seppia_test_family_laws)\n"
        "seppia_add_test(l0 core_cuda_memory tests/l0/cuda/cuda_memory.cpp seppia_cuda SANITIZER_LIFECYCLE)\n"
        "seppia_add_test(l0 tier_auto_pin_note tests/l0/tier/auto_pin_note.cpp seppia_tier SANITIZER_LIFECYCLE)\n",
        encoding="utf-8",
    )
    (root / "CMakePresets.json").write_text(
        json.dumps(
            {
                "configurePresets": [
                    {"name": "sm89", "cacheVariables": {"CMAKE_CUDA_ARCHITECTURES": "89"}},
                    {"name": "gpu-cov", "cacheVariables": {"CMAKE_CUDA_ARCHITECTURES": "86;89;120"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "include" / "seppia").mkdir(parents=True, exist_ok=True)
    (root / "include" / "seppia" / "engine.h").write_text(
        "struct Options {\n"
        "    int device_index = 0;\n"
        "};\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "types.h").write_text(
        "#pragma once\n"
        "namespace seppia { constexpr int clamp_lo(int a, int b) { return (std::min)(a, b); } }\n",
        encoding="utf-8",
    )
    (root / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
    (root / ".github" / "workflows" / "cuda-compile.yml").write_text(
        "jobs:\n"
        "  windows-cuda:\n"
        "    runs-on: windows-2022\n"
        "    # cu134 SEPPIA_STATIC_CRT dumpbin\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "types.h").write_text(
        "static_assert(true);\n"
        "inline constexpr std::size_t k_activation_count = 3;\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "weights.h").write_text(
        "static_assert(true);\n"
        "inline constexpr std::size_t k_quant_format_count = 40;\n"
        "inline constexpr std::size_t k_dense_format_count = 30;\n"
        "inline constexpr std::size_t k_expert_format_count = 29;\n"
        "inline constexpr std::size_t k_vision_format_count = 7;\n"
        "inline constexpr std::size_t k_dense_layout_count = 2;\n"
        "inline constexpr std::size_t k_expert_layout_count = 3;\n"
        "inline constexpr std::size_t k_gate_up_layout_count = 3;\n"
        "inline constexpr std::size_t k_exl3_codebook_count = 3;\n"
        "enum class QuantCap : uint32_t { dense = 1u };\n"
        "constexpr int format_spec(int) { return 0; }\n",
        encoding="utf-8",
    )
    (root / "src" / "weights" / "io").mkdir(parents=True, exist_ok=True)
    (root / "src" / "weights" / "io" / "wire_type.h").write_text(
        "static_assert(true);\n"
        "inline constexpr std::size_t k_storage_count = 34;\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "gpu.h").write_text(
        "static_assert(true);\n"
        "constexpr bool is_supported() { return true; }\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "mem.h").write_text(
        "static_assert(true);\n"
        "constexpr void parse_vision() {}\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "kv.h").write_text(
        "static_assert(true);\ninline constexpr std::size_t k_format_count = 12;\n",
        encoding="utf-8",
    )
    (root / "include" / "seppia" / "spec.h").write_text(
        "static_assert(true);\n"
        "enum class Kind : uint8_t { none };\n"
        "inline constexpr int k_kind_names = 1;\n"
        "inline constexpr std::size_t k_kind_count = 6;\n",
        encoding="utf-8",
    )
    (root / "src" / "serve").mkdir(parents=True, exist_ok=True)
    (root / "src" / "serve" / "routes.h").write_text(
        "enum class RouteId : uint8_t { livez = 0, admin_drain };\n"
        "inline constexpr std::array<RouteSpec, 2> k_http_routes{{\n"
        "    {RouteId::livez, \"/livez\", PathMatch::exact, k_method_get, k_public_only, AuthMode::none, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},\n"
        "    {RouteId::admin_drain, \"/admin/drain\", PathMatch::exact, k_method_post, k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions, 65536, true, true, true},\n"
        "}};\n",
        encoding="utf-8",
    )
    (root / "src" / "serve" / "http.cpp").write_text('#include "serve/routes.h"\n', encoding="utf-8")
    (root / "src" / "serve" / "admin.cpp").write_text(
        '#include "serve/admin.h"\nbool resolve_lora_path() { return true; }\n', encoding="utf-8"
    )
    (root / "src" / "serve" / "auth.h").write_text("inline bool keys_match() { return true; }\n", encoding="utf-8")
    (root / "src" / "serve" / "openapi.cpp").write_text('#include "serve/routes.h"\n', encoding="utf-8")
    (root / "src" / "serve" / "reactor.cpp").write_text('#include "serve/reactor.h"\n', encoding="utf-8")
    (root / "src" / "cli").mkdir(parents=True, exist_ok=True)
    (root / "src" / "cli" / "main.cpp").write_text(
        'constexpr std::array<std::pair<std::string_view, Command>, 1> k_commands{{{"serve", fn}}};\n',
        encoding="utf-8",
    )
    (root / "src" / "cli" / "args.cpp").write_text(
        'std::vector<CommandSchema> all_command_schemas() { return {"serve"}; }\n',
        encoding="utf-8",
    )
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "cupti_kernel_ledger.cpp").write_text("// cupti\n", encoding="utf-8")
    (root / "tests" / "cpu" / "serve").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "cpu" / "serve" / "route_contract.cpp").write_text(
        'const char* a = "auth_and_listener"; const char* b = "lora_dir_path_jail";\n',
        encoding="utf-8",
    )
    (root / "tests" / "cpu" / "cli").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "cpu" / "cli" / "flag_contract.cpp").write_text(
        'const char* f = "device_index"; const char* ci = "cache_isolation";\n',
        encoding="utf-8",
    )
    (root / "src" / "core").mkdir(parents=True, exist_ok=True)
    (root / "src" / "core" / "fault.h").write_text(
        "#ifndef __CUDA_ARCH__\n"
        "enum class Kind { Recoverable, Fatal };\n"
        "void f() { if constexpr (true) {} }\n"
        "vram_oom host_pin_oom disk_enospc disk_eio disk_torn_write disk_eacces_unlink "
        "dma_stream_throw http_midstream_rst lora_load_oom clock_jump cuda_device_lost cuda_watchdog_timeout\n"
        "#endif\n",
        encoding="utf-8",
    )
    (root / "src" / "core" / "fault.cpp").write_text("// fault\n", encoding="utf-8")
    (root / "src" / "tier").mkdir(parents=True, exist_ok=True)
    (root / "src" / "tier" / "disk.h").write_text("namespace seppia::tier::disk {}\n", encoding="utf-8")
    (root / "src" / "tier" / "disk.cpp").write_text(
        'void f() {\n'
        '  perf::state().note("tier_disk_enospc", "d");\n'
        '  perf::state().note("tier_disk_io_error", "d");\n'
        '  perf::state().note("tier_checksum_corrupt", "d");\n'
        '  perf::state().note("tier_tombstone_quarantined", "d");\n'
        '  (void)fault::should_fail(fault::Point::vram_oom);\n'
        '  (void)fault::should_fail(fault::Point::host_pin_oom);\n'
        '  (void)fault::should_fail(fault::Point::disk_enospc);\n'
        '  (void)fault::should_fail(fault::Point::disk_eio);\n'
        '  (void)fault::should_fail(fault::Point::disk_torn_write);\n'
        '}\n',
        encoding="utf-8",
    )
    (root / "src" / "engine").mkdir(parents=True, exist_ok=True)
    (root / "src" / "engine" / "kv_state.h").write_text(
        "static_assert(static_cast<uint8_t>(PageState::unmapped) == 0);\n"
        "static_assert(static_cast<uint8_t>(BlockState::Empty) == 0);\n"
        "static_assert(static_cast<uint8_t>(ReuseMissReason::none_cold) == 0);\n",
        encoding="utf-8",
    )
    (root / "src" / "engine" / "kv_state.cpp").write_text(
        'void g() {\n'
        '  perf::state().note("tier_metadata_mismatch", "d");\n'
        '  perf::state().note("tier_bg_park_oversize", "d");\n'
        '  perf::state().note("kv_vmm_shrink_rollback", "d");\n'
        '}\n',
        encoding="utf-8",
    )
    (root / "tests" / "cpu" / "engine").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "cpu" / "engine" / "seppia_vopr.cpp").write_text(
        "\n".join(f'const char* v{i} = "VOPR-KV-{i:02d}";' for i in range(1, 15))
        + "\n"
        + 'const char* t[] = {"tier_disk_enospc","tier_disk_io_error","tier_checksum_corrupt",'
        + '"tier_metadata_mismatch","tier_bg_park_oversize","tier_tombstone_quarantined","kv_vmm_shrink_rollback"};\n',
        encoding="utf-8",
    )
    (root / "tests" / "cpu" / "engine" / "soak_7day_virtual_clock.cpp").write_text(
        'const char* s = "VOPR-KV-13";\n',
        encoding="utf-8",
    )
    (root / "tests" / "fuzz").mkdir(parents=True, exist_ok=True)
    reg_lines = []
    for idx in range(13):
        tname = f"t{idx}"
        reg_lines.append(f'SEPPIA_FUZZ_TARGET({tname}, "{tname}", fn_{tname})\n')
        cdir = root / "tests" / "fuzz" / "corpus" / tname
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "valid_0.bin").write_text("ok", encoding="utf-8")
        for j in range(3):
            (cdir / f"corrupt_{j}.bin").write_text("bad", encoding="utf-8")
    (root / "tests" / "fuzz" / "fuzz_registry.inc").write_text("".join(reg_lines), encoding="utf-8")
    (root / "tests" / "cpu" / "weights").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "cpu" / "weights" / "quant_contract.cpp").write_text(
        "// uses draft::k_kind_count\n", encoding="utf-8"
    )
    (root / "tests" / "l0").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "l0" / "kernels").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "l0" / "kernels" / "quant_kernel_contract.cpp").write_text("// l0\n", encoding="utf-8")
    (root / "src" / "models" / "common").mkdir(parents=True, exist_ok=True)
    (root / "src" / "models" / "common" / "model.h").write_text(
        "enum class ArchFamily : uint8_t { unknown = 0, alpha };\n"
        "struct FamilyCaps { bool has_runtime = false; };\n"
        "static_assert(std::is_trivially_copyable_v<FamilyCaps>);\n",
        encoding="utf-8",
    )
    (root / "src" / "models" / "alpha").mkdir(parents=True, exist_ok=True)
    (root / "src" / "models" / "alpha" / "probe.cpp").write_text(
        'const FamilyCaps c{.supported_kv_mask = 1, .supported_drafter_mask = 1};\n'
        'void f() { perf::state().note("alpha_fallback", "reason"); }\n',
        encoding="utf-8",
    )
    (root / "src" / "models" / "alpha" / "state.cpp").write_text(
        "bool AlphaRuntime::describe_state_bundle(std::span<const int32_t>, std::optional<SlotRef>, StateBundle&, Stream) { return false; }\n"
        "bool AlphaRuntime::restore_slot_state(SlotRef, std::span<const int32_t> m, Stream) { return m.empty(); }\n",
        encoding="utf-8",
    )
    (root / "tests" / "common" / "synthetic").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "common" / "synthetic" / "alpha.h").write_text("#pragma once\n", encoding="utf-8")
    (root / "tests" / "common" / "synthetic" / "alpha.cpp").write_text(
        "const SyntheticFamily f{.ready = true};\n", encoding="utf-8"
    )
    (root / "tests" / "common" / "family_laws_cpu.cpp").write_text(
        "void run_sdk_wire_replay_golden() {}\n", encoding="utf-8"
    )
    (root / "tests" / "common" / "family_laws.cpp").write_text(
        "void run_u1_solo_batch_graph_parity(){}\n"
        "void run_u2_chunk_reuse_park_parity(){}\n"
        "void run_u3_spec_tree_suffix_scratch(){}\n"
        "void run_u4_grammar_stream_contract(){}\n"
        "void run_u5_lora_tenant_isolation(){}\n"
        "void run_u6_sampling_logprobs_adversarial(){}\n"
        "void run_u7_vision_multimodal(){}\n"
        "void run_u8_lethal_intersection(){}\n"
        "void run_u9_cancel_mid_generation(){}\n",
        encoding="utf-8",
    )
    (root / "tests" / "common").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "common" / "gpu_profiles.h").write_text(
        'inline constexpr const char* k_gpu_profile_archs[] = {"sm_80","sm_86","sm_87","sm_89","sm_120","sm_120a","sm_121"};\n',
        encoding="utf-8",
    )
    (root / "tests" / "common" / "l0_harness.h").write_text(
        "uninit( zeroed( guarded( require_gpu( run_gpu(\n",
        encoding="utf-8",
    )
    (root / "tests" / "regressions").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "regressions" / "seeds.txt").write_text(
        "# format: <runner> <seed_hex> <ticks_or_case> <issue_or_bug_id>\n"
        "vopr 0xdeadbeef 256 issue-604\n",
        encoding="utf-8",
    )
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "gate_contract.py").write_text("# contract\n", encoding="utf-8")
    (root / "scripts" / "premerge_gate.py").write_text("import gate_contract\n", encoding="utf-8")
    (root / "scripts" / "check_cuda_sanitizers.py").write_text("import gate_contract\n", encoding="utf-8")
    (root / "scripts" / "check_sdk_install.py").write_text("import gate_contract\n", encoding="utf-8")
    (root / "scripts" / "prove_memory_layout.py").write_text("EXPECTED_CLAIMS = 11\n", encoding="utf-8")


class CheckTestMatrixTest(unittest.TestCase):
    def test_static_passes_on_valid_fixture_and_fails_on_non_literal_perf_notes(self) -> None:
        self.assertFalse(hasattr(mod, "PHASE_A_AXES"))
        self.assertEqual(mod._parse_axes(None), set(mod.ALL_KNOWN_AXES))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict"]), 0)

            bad_calls = [
                'perf::state().note(dyn_tag, "reason");',
                'perf::state().note_engine(dyn_tag, "reason");',
                'EnginePerf::note_engine(dyn_tag, "reason");',
                'record_worker_note(dyn_tag, "reason");',
                'sc.record_note(dyn_tag, "reason");',
                'perf::state().note(cond ? "a" : "b", "reason");',
            ]
            for idx, snippet in enumerate(bad_calls):
                probe = root / "src" / "models" / "alpha" / "probe.cpp"
                probe.write_text(f"void f(const char* dyn_tag, bool cond) {{ {snippet} }}\n", encoding="utf-8")
                rc = mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M4_static"])
                self.assertNotEqual(rc, 0, f"expected non-zero exit for non-literal API case {idx}: {snippet}")

    def test_static_m8_fails_on_raw_add_test_missing_we4062_or_legacy_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            cm = root / "CMakeLists.txt"
            orig = cm.read_text(encoding="utf-8")

            cm.write_text(orig + "\nadd_test(NAME rogue COMMAND rogue)\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

            cm.write_text(orig.replace("/we4062", ""), encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

            cm.write_text(
                orig.replace(
                    "if(SEPPIA_STATIC_CRT)\n  add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)\nendif()\n",
                    "add_compile_definitions(_CRT_SECURE_NO_WARNINGS _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)\n",
                ),
                encoding="utf-8",
            )
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

            cm.write_text(orig, encoding="utf-8")
            (root / "tests" / "l0").mkdir(parents=True, exist_ok=True)
            (root / "tests" / "l0" / "l0_common.h").write_text("// legacy\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)
            (root / "tests" / "l0" / "l0_common.h").unlink()

            hdr = root / "include" / "seppia" / "types.h"
            hdr_orig = hdr.read_text(encoding="utf-8")
            hdr.write_text("int f(int a, int b) { return std::min(a, b); }\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)
            hdr.write_text("#ifdef SEPPIA_HAS_SM120A\ninline bool f() { return true; }\n#endif\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)
            hdr.write_text("struct S {\n#if defined(SEPPIA_HAS_CUDA)\n  void* p;\n#endif\n};\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)
            hdr.write_text(hdr_orig, encoding="utf-8")
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M8"]), 0)

    def test_static_m3_and_m7_fail_on_raw_route_missing_option_or_unauthed_admin_route(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M3,M7"]), 0)

            http_cpp = root / "src" / "serve" / "http.cpp"
            orig_http = http_cpp.read_text(encoding="utf-8")
            http_cpp.write_text(orig_http + 'if (req.path == "/health") return {};\n', encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M3"]), 0)
            http_cpp.write_text(orig_http, encoding="utf-8")

            reactor_cpp = root / "src" / "serve" / "reactor.cpp"
            orig_reactor = reactor_cpp.read_text(encoding="utf-8")
            reactor_cpp.write_text(orig_reactor + 'if (req_path == "/v1/messages") return;\n', encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M3"]), 0)
            reactor_cpp.write_text(orig_reactor, encoding="utf-8")

            auth_h = root / "src" / "serve" / "auth.h"
            orig_auth = auth_h.read_text(encoding="utf-8")
            auth_h.write_text("inline bool is_admin_route(std::string_view) { return false; }\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M3"]), 0)
            auth_h.write_text(orig_auth, encoding="utf-8")

            engine_h = root / "include" / "seppia" / "engine.h"
            orig_eng = engine_h.read_text(encoding="utf-8")
            engine_h.write_text(
                "struct Options {\n    int device_index = 0;\n    int unmapped_knob = 1;\n};\n",
                encoding="utf-8",
            )
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M3"]), 0)
            engine_h.write_text(orig_eng, encoding="utf-8")

            routes_h = root / "src" / "serve" / "routes.h"
            routes_h.write_text(
                "enum class RouteId : uint8_t { livez = 0, admin_drain };\n"
                "inline constexpr std::array<RouteSpec, 2> k_http_routes{{\n"
                "    {RouteId::livez, \"/livez\", PathMatch::exact, k_method_get, k_public_only, AuthMode::none, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},\n"
                "    {RouteId::admin_drain, \"/admin/drain\", PathMatch::exact, k_method_post, k_admin_mode_b, AuthMode::none, ExecLane::async_admin, ApiProtocol::chat_completions, 65536, true, true, true},\n"
                "}};\n",
                encoding="utf-8",
            )
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M7"]), 0)

    def test_static_m9_m10_fail_on_missing_seeds_or_legacy_fake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M9,M10"]), 0)

            # Removing valid seed fails M9
            (root / "tests" / "fuzz" / "corpus" / "t0" / "valid_0.bin").unlink()
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M9"]), 0)
            (root / "tests" / "fuzz" / "corpus" / "t0" / "valid_0.bin").write_text("ok", encoding="utf-8")

            # Re-introducing disk::OpenOptions or src/engine/fake.cpp fails M10
            (root / "src" / "tier" / "disk.h").write_text("struct OpenOptions {};\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M10"]), 0)
            (root / "src" / "tier" / "disk.h").write_text("namespace seppia::tier::disk {}\n", encoding="utf-8")
            (root / "src" / "engine").mkdir(parents=True, exist_ok=True)
            (root / "src" / "engine" / "fake.cpp").write_text("// legacy\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M10"]), 0)

    def test_verify_ledger_catches_missing_cell_missing_binary_untyped_and_zero_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = root / "ledger"
            ledger.mkdir()
            bins_file = root / "bins.json"
            bins_file.write_text(json.dumps(["test_a", "test_b"]), encoding="utf-8")
            surface_file = root / "surface.json"
            surface_file.write_text(
                json.dumps(
                    {
                        "cells": [
                            {"axis": "M5", "item": "kv_pool", "cell": "conservation"},
                            {"axis": "M5", "item": "kv_pool", "cell": "oom_reject"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            receipt_file = root / "receipt.json"

            # Valid full ledger
            (ledger / "test_a.101.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "conservation",
                        "mode": "positive",
                        "oracle_kind": "state_conservation",
                        "assertions_passed": 3,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc_ok = mod.main(
                [
                    "--verify-ledger",
                    "--strict",
                    "--axes",
                    "M5",
                    "--ledger-dir",
                    str(ledger),
                    "--expected-binaries",
                    str(bins_file),
                    "--surface",
                    str(surface_file),
                    "--receipt-out",
                    str(receipt_file),
                ]
            )
            self.assertEqual(rc_ok, 0)
            ok_r, errs_r = mod.validate_matrix_receipt(receipt_file)
            self.assertTrue(ok_r, errs_r)

            # 1. Missing binary file -> FAIL
            (ledger / "test_b.102.jsonl").unlink()
            self.assertNotEqual(
                mod.main(
                    [
                        "--verify-ledger",
                        "--strict",
                        "--axes",
                        "M5",
                        "--ledger-dir",
                        str(ledger),
                        "--expected-binaries",
                        str(bins_file),
                    ]
                ),
                0,
            )

            # 2. Missing cell (test_b exists but covers wrong cell) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "other_cell",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(
                    [
                        "--verify-ledger",
                        "--strict",
                        "--axes",
                        "M5",
                        "--ledger-dir",
                        str(ledger),
                        "--expected-binaries",
                        str(bins_file),
                        "--surface",
                        str(surface_file),
                    ]
                ),
                0,
            )

            # 3. 0-assertion ledger entry -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "rejection_kind": "exception",
                        "assertions_passed": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )

            # 4. Untyped negative entry (missing rejection_kind) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "negative",
                        "assertions_passed": 2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )

            # 5. Untyped positive entry (missing oracle_kind) -> FAIL
            (ledger / "test_b.102.jsonl").write_text(
                json.dumps(
                    {
                        "axis": "M5",
                        "item": "kv_pool",
                        "cell": "oom_reject",
                        "mode": "positive",
                        "assertions_passed": 2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(["--verify-ledger", "--strict", "--axes", "M5", "--ledger-dir", str(ledger)]),
                0,
            )

    def test_static_m2_catches_default_label_missing_sm_and_missing_gpu_cov(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M2,M6_draft"]), 0)

            weights_h = root / "include" / "seppia" / "weights.h"
            orig_w = weights_h.read_text(encoding="utf-8")
            weights_h.write_text(orig_w + "\nswitch (x) { default: break; }\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M2"]), 0)
            weights_h.write_text(orig_w, encoding="utf-8")

            gp = root / "tests" / "common" / "gpu_profiles.h"
            orig_gp = gp.read_text(encoding="utf-8")
            gp.write_text(orig_gp.replace('"sm_120a",', ""), encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M2"]), 0)
            gp.write_text(orig_gp, encoding="utf-8")

            presets = root / "CMakePresets.json"
            presets.write_text(json.dumps({"configurePresets": [{"name": "sm89"}]}), encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M2"]), 0)

    def test_static_m1_requires_describe_state_bundle_and_apply_slot_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M1"]), 0)

            state_cpp = root / "src" / "models" / "alpha" / "state.cpp"
            orig = state_cpp.read_text(encoding="utf-8")
            state_cpp.write_text("// missing describe_state_bundle\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M1"]), 0)

            state_cpp.write_text(orig, encoding="utf-8")
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M1"]), 0)

    def test_cupti_ledger_verifies_arch_exact_reachability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cupti_dir = root / "cupti"
            cupti_dir.mkdir()
            reachable_file = root / "reachable.json"
            reachable_file.write_text(json.dumps(["_Z6krn_av", "_Z6krn_bv"]), encoding="utf-8")

            (cupti_dir / "cupti.42.jsonl").write_text(
                json.dumps({"kernel": "_Z6krn_av", "launches": 4})
                + "\n"
                + json.dumps({"kernel": "_Z6krn_bv", "launches": 1})
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                mod.main(
                    [
                        "--strict",
                        "--cupti-ledger-dir",
                        str(cupti_dir),
                        "--cupti-sm",
                        "sm_89",
                        "--cuobjdump-kernels",
                        str(reachable_file),
                    ]
                ),
                0,
            )

            (cupti_dir / "cupti.42.jsonl").write_text(
                json.dumps({"kernel": "_Z6krn_av", "launches": 4}) + "\n",
                encoding="utf-8",
            )
            self.assertNotEqual(
                mod.main(
                    [
                        "--strict",
                        "--cupti-ledger-dir",
                        str(cupti_dir),
                        "--cupti-sm",
                        "sm_89",
                        "--cuobjdump-kernels",
                        str(reachable_file),
                    ]
                ),
                0,
            )

    def test_m1_m6_static_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_valid_repo(root)
            self.assertEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M1,M6"]), 0)

            syn_cpp = root / "tests" / "common" / "synthetic" / "alpha.cpp"
            syn_cpp.write_text("const SyntheticFamily f{.ready = false};\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M1"]), 0)
            syn_cpp.write_text("const SyntheticFamily f{.ready = true};\n", encoding="utf-8")

            probe_cpp = root / "src" / "models" / "alpha" / "probe.cpp"
            probe_cpp.write_text("const FamilyCaps c{};\n", encoding="utf-8")
            self.assertNotEqual(mod.main(["--repo", str(root), "--static", "--strict", "--axes", "M6"]), 0)


if __name__ == "__main__":
    unittest.main()
