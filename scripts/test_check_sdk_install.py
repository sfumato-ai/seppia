#!/usr/bin/env python3
"""Unit self-tests for scripts/check_sdk_install.py and public SDK header/CRT guards."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import check_sdk_install as mod  # noqa: E402
import gate_contract as gc  # noqa: E402


class CheckSdkInstallTest(unittest.TestCase):
    def test_repo_public_headers_and_config_pass(self) -> None:
        self.assertEqual(gc.scan_public_headers(gc.ROOT / "include" / "seppia"), [])
        self.assertEqual(gc.verify_sdk_config_crt_guard(gc.ROOT / "cmake" / "SeppiaConfig.cmake.in"), [])
        self.assertFalse(hasattr(mod, "read_project_version"))
        ver = gc.verify_project_version(gc.ROOT)
        self.assertRegex(ver, r"^\d+\.\d+\.\d+$")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "include" / "seppia").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text(
                "project(seppia VERSION 0.9.0 LANGUAGES C CXX)\n", encoding="utf-8"
            )
            (root / "include" / "seppia" / "version.h").write_text(
                'inline constexpr std::string_view k_version = "0.8.7";\n', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                gc.verify_project_version(root)

    def test_scan_public_headers_catches_all_abi_traps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inc = Path(td)
            (inc / "good.h").write_text(
                "#pragma once\n"
                "namespace seppia {\n"
                "enum class Mode : uint8_t { fast, safe };\n"
                "struct Plain {\n"
                "    int x = (std::min)(1, 2);\n"
                "    int y = (std::max)(3, 4);\n"
                "};\n"
                "#if defined(SEPPIA_HAS_CUDA)\n"
                "void launch_free_fn();\n"
                "#endif\n"
                "}  // namespace seppia\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.scan_public_headers(inc), [])

            cases = [
                ("unparen_min.h", "int f(int a, int b) { return std::min(a, b); }\n", "unparenthesized min/max"),
                ("unparen_max.h", "int f(int a, int b) { return std::max(a, b); }\n", "unparenthesized min/max"),
                ("cuda_inc.h", "#include <cuda_runtime.h>\n", "must not include CUDA headers"),
                ("sm120_odr.h", "#ifdef SEPPIA_HAS_SM120A\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("sm121_odr.h", "#ifdef SEPPIA_HAS_SM121A_ARCH\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cudart_odr.h", "#if CUDART_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cuda_ver_odr.h", "#if CUDA_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("enable_cuda_odr.h", "#ifdef SEPPIA_ENABLE_CUDA\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("static_crt_odr.h", "#ifdef SEPPIA_STATIC_CRT\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                (
                    "mutex_ctor_odr.h",
                    "#ifdef _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR\ninline bool f() { return true; }\n#endif\n",
                    "ODR skew",
                ),
                (
                    "struct_cuda_field.h",
                    "struct Bad {\n"
                    "    int a = 0;\n"
                    "#if defined(SEPPIA_HAS_CUDA)\n"
                    "    void* dev = nullptr;\n"
                    "#endif\n"
                    "};\n",
                    "inside struct/class body",
                ),
                (
                    "single_line_ns_struct.h",
                    "namespace ns { struct Bad {\n"
                    "#if defined(SEPPIA_HAS_CUDA)\n"
                    "    void* dev = nullptr;\n"
                    "#endif\n"
                    "}; }\n",
                    "inside struct/class body",
                ),
                (
                    "class_cuda_runtime_field.h",
                    "namespace seppia {\n"
                    "class BadClass {\n"
                    "  public:\n"
                    "#if SEPPIA_HAS_CUDA_RUNTIME\n"
                    "    void* dev = nullptr;\n"
                    "#endif\n"
                    "};\n"
                    "}\n",
                    "inside struct/class body",
                ),
            ]
            for fname, body, expected_substr in cases:
                sub = Path(td) / fname.replace(".", "_")
                sub.mkdir()
                (sub / fname).write_text(body, encoding="utf-8")
                errs = gc.scan_public_headers(sub)
                self.assertTrue(
                    any(expected_substr in e for e in errs),
                    f"expected {expected_substr!r} in errors for {fname}, got {errs}",
                )

    def test_verify_sdk_config_crt_guard_rejects_broken_configs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "SeppiaConfig.cmake"
            cfg.write_text(
                'set(SEPPIA_STATIC_CRT "OFF")\n'
                'set(SEPPIA_SDK_MSVC_CRT "MD")\n'
                "if(MSVC AND DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)\n"
                '  message(FATAL_ERROR "LNK2038")\n'
                "endif()\n"
                "foreach(_v IN ITEMS CMAKE_CXX_FLAGS)\n"
                "endforeach()\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.verify_sdk_config_crt_guard(cfg), [])

            cfg.write_text(
                'set(SEPPIA_STATIC_CRT "@SEPPIA_STATIC_CRT@")\n'
                'set(SEPPIA_SDK_MSVC_CRT "MD")\n'
                "CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_CXX_FLAGS FATAL_ERROR LNK2038\n",
                encoding="utf-8",
            )
            self.assertTrue(any('SEPPIA_STATIC_CRT "OFF"' in e for e in gc.verify_sdk_config_crt_guard(cfg)))

            cfg.write_text(
                'set(SEPPIA_STATIC_CRT "ON")\n'
                'set(SEPPIA_SDK_MSVC_CRT "MD")\n'
                "CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_CXX_FLAGS FATAL_ERROR LNK2038\n",
                encoding="utf-8",
            )
            self.assertTrue(any("SEPPIA_STATIC_CRT=ON" in e for e in gc.verify_sdk_config_crt_guard(cfg)))

            cfg.write_text('set(SEPPIA_STATIC_CRT "OFF")\n', encoding="utf-8")
            errs = gc.verify_sdk_config_crt_guard(cfg)
            self.assertGreaterEqual(len(errs), 5)

    def test_generated_consumer_sources_include_nominmax_and_we4062(self) -> None:
        cm = mod.consumer_cmake("0.8.6")
        self.assertIn("nominmax_abi.cpp", cm)
        self.assertIn("/we4062", cm)
        self.assertIn("-Werror=switch", cm)
        cpp = mod.build_consumer_cpp(["engine.h", "gpu_facts.h", "model_config.h"])
        self.assertIn("qwen4_35b_a3b()", cpp)
        self.assertIn("dense_cfg.is_moe()", cpp)
        self.assertIn("seppia::mem::pick(facts, seppia::mem::Preset::auto_pick, {}, dense_cfg)", cpp)
        self.assertIn("seppia::weights::hash(dense_pol)", cpp)
        nom = mod.build_nominmax_cpp(["engine.h", "gpu_facts.h"])
        self.assertIn("#undef NOMINMAX", nom)
        self.assertIn("#include <windows.h>", nom)
        self.assertIn('#include "seppia/engine.h"', nom)
        self.assertIn("has_sm120a_image", nom)


if __name__ == "__main__":
    unittest.main()
