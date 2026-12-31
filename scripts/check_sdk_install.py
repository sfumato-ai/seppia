#!/usr/bin/env python3
"""Install Seppia C++20 SDK into a prefix and compile+link+run an isolated downstream consumer."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract  # noqa: E402

ROOT = gate_contract.ROOT


def consumer_cmake(version: str, *, include_nominmax_tu: bool = True) -> str:
    sources = "main.cpp nominmax_abi.cpp" if include_nominmax_tu else "main.cpp"
    return f"""\
cmake_minimum_required(VERSION 3.28)
project(seppia_sdk_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Seppia {version} EXACT REQUIRED)

add_executable(consumer {sources})
target_link_libraries(consumer PRIVATE seppia::sdk)
if(MSVC)
  target_compile_options(consumer PRIVATE /W4 /WX /utf-8 /Zc:__cplusplus /we4062)
else()
  target_compile_options(consumer PRIVATE -Wall -Wextra -Werror -Werror=switch)
endif()
"""


def build_consumer_cpp(headers: list[str], *, call_nominmax_check: bool = True) -> str:
    includes = "\n".join(f'#include "seppia/{h}"' for h in headers)
    nominmax_decl = "int verify_nominmax_abi();\n" if call_nominmax_check else ""
    nominmax_call = "    if (const int rc = verify_nominmax_abi(); rc != 0) return rc;\n" if call_nominmax_check else ""
    return f"""\
{includes}

#include <cstdio>

{nominmax_decl}int main() {{
{nominmax_call}    using namespace seppia::mem;
    Snapshot snapshot{{}};
    Limit card{{}};
    card.resource = {{ResourceKind::device, 3}};
    card.account.free_bytes = 12;
    card.account.floor_bytes = 2;
    snapshot.limits.push_back(card);
    PhaseCost acquire{{Phase::prepare, 1, card.resource, 10}};
    if (!simulate(snapshot, std::span(&acquire, 1))) return 2;
    ++acquire.acquire_bytes;
    const auto rejected = simulate(snapshot, std::span(&acquire, 1));
    if (rejected.status != FitStatus::exhausted || rejected.shortfall_bytes != 1) return 3;
    seppia::gpu::Facts facts{{}};
    facts.cc_major = 8;
    facts.cc_minor = 9;
    facts.sms = 128;
    facts.vram_bytes = std::size_t{{24}} << 30;
    facts.has_fp8 = true;
    const seppia::ModelConfig moe_cfg = seppia::ModelConfig::qwen4_35b_a3b();
    if (!moe_cfg.is_moe()) return 5;
    seppia::ModelConfig dense_cfg{{}};
    dense_cfg.hidden = 6656;
    dense_cfg.num_layers = 52;
    dense_cfg.num_visits = 52;
    dense_cfg.full_visits = 13;
    dense_cfg.sliding_visits = 39;
    dense_cfg.q_heads = 32;
    dense_cfg.kv_heads = 2;
    dense_cfg.head_dim = 128;
    dense_cfg.sliding_window = 2048;
    dense_cfg.inter_size = 19968;
    dense_cfg.vocab_size = 202048;
    dense_cfg.vocab_padded = 202048;
    dense_cfg.rotary_dim = 128;
    dense_cfg.full_attn_interval = 4;
    dense_cfg.max_position_embeddings = 1048576;
    dense_cfg.orig_max_pos = 1048576;
    dense_cfg.rope_theta = 500000.0f;
    dense_cfg.rms_norm_eps = 1e-5f;
    dense_cfg.rope_kind = seppia::RopeKind::neox;
    dense_cfg.has_vision = true;
    if (dense_cfg.is_moe()) return 6;
    const seppia::mem::Profile moe_prof = seppia::mem::pick(facts, seppia::mem::Preset::auto_pick, {{}}, moe_cfg);
    const seppia::mem::Profile dense_prof = seppia::mem::pick(facts, seppia::mem::Preset::auto_pick, {{}}, dense_cfg);
    const seppia::weights::Policy moe_pol = seppia::weights::resolve(
        moe_prof.precision.dense, false, seppia::weights::LayerOverrides{{}}, moe_cfg);
    const seppia::weights::Policy dense_pol = seppia::weights::resolve(
        dense_prof.precision.dense, false, seppia::weights::LayerOverrides{{}}, dense_cfg);
    seppia::weights::MoeShape shape{{}};
    if (shape.hidden != 0) return 4;
    shape.hidden = moe_cfg.hidden;
    const uint64_t h_moe = seppia::weights::hash(moe_pol);
    const uint64_t h_dense = seppia::weights::hash(dense_pol);
    if ((!moe_prof.ctx.is_uncapped_auto() && moe_prof.ctx.tokens <= 0) ||
        (!dense_prof.ctx.is_uncapped_auto() && dense_prof.ctx.tokens <= 0) ||
        h_moe == 0 || h_dense == 0 || shape.hidden <= 0) {{
        return 1;
    }}
    std::printf("sdk_consumer_ok moe_ctx=%d dense_ctx=%d moe_hash=%llu dense_hash=%llu\\n",
                moe_prof.ctx.tokens, dense_prof.ctx.tokens,
                static_cast<unsigned long long>(h_moe),
                static_cast<unsigned long long>(h_dense));
    return 0;
}}
"""


def build_nominmax_cpp(headers: list[str]) -> str:
    includes = "\n".join(f'#include "seppia/{h}"' for h in headers)
    return f"""\
#if defined(_WIN32)
#ifdef NOMINMAX
#undef NOMINMAX
#endif
#include <windows.h>
#if !defined(min) || !defined(max)
#error "Expected <windows.h> without NOMINMAX to define min/max macros"
#endif
#else
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

{includes}

#undef min
#undef max

int verify_nominmax_abi() {{
    seppia::vision::GridSpec spec{{}};
    spec.tile_px = 28;
    spec.max_tokens = 16;
    spec.resize_policy = seppia::vision::ResizePolicy::smart_resize_deferred;
    const auto wide = spec.dims(280, 1120);
    if (wide.rows <= 0 || wide.cols <= 0 || static_cast<int64_t>(wide.rows) * wide.cols > 16) return 11;
    return seppia::gpu::has_sm120a_image(89) ? 13 : 0;
}}
"""


def find_installed_config(install_prefix: Path) -> Path | None:
    for libdir in ("lib", "lib64"):
        cand = install_prefix / libdir / "cmake" / "Seppia" / "SeppiaConfig.cmake"
        if cand.is_file():
            return cand
    found = sorted(install_prefix.rglob("SeppiaConfig.cmake"))
    return found[0] if found else None


def check_windows_mt_rejection(work_root: Path, install_prefix: Path, consumer_src: Path) -> None:
    for label, extra_flag in (
        ("runtime_lib", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"),
        ("cxx_flags", "-DCMAKE_CXX_FLAGS=/MT"),
    ):
        mt_bld = work_root / f"consumer_mt_reject_{label}_bld"
        if mt_bld.exists():
            shutil.rmtree(mt_bld)
        res = subprocess.run(
            [
                "cmake",
                "-S",
                str(consumer_src),
                "-B",
                str(mt_bld),
                f"-DCMAKE_PREFIX_PATH={install_prefix}",
                "-DCMAKE_BUILD_TYPE=Release",
                extra_flag,
            ],
            capture_output=True,
            text=True,
        )
        log = res.stdout + res.stderr
        if res.returncode == 0 or "LNK2038" not in log:
            raise RuntimeError(
                f"expected SeppiaConfig.cmake to reject {extra_flag} consumer with LNK2038 diagnostic, "
                f"got rc={res.returncode}: {log}"
            )


def check_crossed_sdk(root: Path, previous_build: Path, current: Path) -> None:
    previous = root / "previous"
    subprocess.run(["cmake", "--install", str(previous_build), "--config", "Release",
                    "--component", "sdk", "--prefix", str(previous)], check=True)
    for headers in (previous, current):
        source = root / f"abi-{headers.name}"
        source.mkdir(exist_ok=True)
        is_prev = headers == previous
        include_hdr = "seppia/memory_plan.h" if is_prev else "seppia/mem.h"
        ns = "seppia::gpu" if is_prev else "seppia::mem"
        call = ("plan_memory({}, {}, {}, {}).is_feasible" if is_prev
                else "bool(simulate(Snapshot{}, {}))")
        (source / "main.cpp").write_text(
            f'#include "{include_hdr}"\nusing namespace {ns};\n'
            f"int main() {{ return {call}; }}\n", encoding="utf-8")
        sdk_ver = gate_contract.verify_project_version()
        (source / "CMakeLists.txt").write_text(
            consumer_cmake(sdk_ver, include_nominmax_tu=False).replace(
                f"Seppia {sdk_ver} EXACT REQUIRED", "Seppia REQUIRED"
            ) +
            f'target_include_directories(consumer BEFORE PRIVATE "{headers.as_posix()}/include")\n',
            encoding="utf-8")
        for libraries in (previous, current):
            out = source / libraries.name
            subprocess.run(["cmake", "-S", str(source), "-B", str(out),
                            f"-DCMAKE_PREFIX_PATH={libraries}", "-DCMAKE_BUILD_TYPE=Release"], check=True)
            result = subprocess.run(["cmake", "--build", str(out), "--config", "Release"],
                                    capture_output=True, text=True)
            if headers == libraries:
                if result.returncode:
                    raise RuntimeError(result.stdout + result.stderr)
            else:
                log = result.stdout + result.stderr
                expected_sym = "plan_memory" if is_prev else "simulate"
                if not result.returncode or not any(
                    expected_sym in line and any(marker in line for marker in
                        ("undefined reference", "LNK2019", "LNK2001", "undefined symbol"))
                    for line in log.splitlines()
                ):
                    raise RuntimeError(f"expected a {expected_sym} link failure, got {log}")
            print(f"SDK ABI headers={headers} libraries={libraries} passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Seppia CMake install() & downstream C++20 SDK consumer")
    ap.add_argument("--build", required=True, help="Configured & built Seppia CMake build directory")
    ap.add_argument("--prefix", default=None, help="Install prefix (default: temporary directory)")
    ap.add_argument("--keep", action="store_true", help="Do not delete prefix/consumer dir after run")
    ap.add_argument("--previous-build", type=Path, help="Older beta build for crossed ABI link tests")
    args = ap.parse_args(argv)

    build_dir = Path(args.build).resolve()
    if not build_dir.is_dir():
        print(f"error: build directory not found: {build_dir}", file=sys.stderr)
        return 2

    tmp_ctx = tempfile.TemporaryDirectory(prefix="seppia_sdk_check_") if not args.prefix else None
    work_root = Path(args.prefix).resolve() if args.prefix else Path(tmp_ctx.name)
    install_prefix = work_root / "prefix"
    consumer_src = work_root / "consumer_src"
    consumer_bld = work_root / "consumer_bld"

    try:
        if install_prefix.exists():
            shutil.rmtree(install_prefix)
        install_prefix.mkdir(parents=True, exist_ok=True)
        consumer_src.mkdir(parents=True, exist_ok=True)
        if consumer_bld.exists():
            shutil.rmtree(consumer_bld)

        subprocess.run(
            [
                "cmake",
                "--install",
                str(build_dir),
                "--config",
                "Release",
                "--component",
                "sdk",
                "--prefix",
                str(install_prefix),
            ],
            check=True,
        )

        inc_dir = install_prefix / "include" / "seppia"
        installed_headers = sorted(p.name for p in inc_dir.glob("*.h"))
        source_headers = sorted(p.name for p in (ROOT / "include" / "seppia").glob("*.h"))
        if installed_headers != source_headers or not installed_headers:
            print(
                f"error: installed header mismatch: installed={installed_headers} vs source={source_headers}",
                file=sys.stderr,
            )
            return 1

        hdr_errors = gate_contract.scan_public_headers(inc_dir)
        if hdr_errors:
            print("error: installed public SDK header ABI violations:", file=sys.stderr)
            for err in hdr_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        cfg_path = find_installed_config(install_prefix)
        if cfg_path is None:
            print(f"error: installed SeppiaConfig.cmake not found under {install_prefix}", file=sys.stderr)
            return 1
        cfg_errors = gate_contract.verify_sdk_config_crt_guard(cfg_path)
        if cfg_errors:
            print("error: installed SeppiaConfig.cmake CRT guard violations:", file=sys.stderr)
            for err in cfg_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

        sdk_version = gate_contract.verify_project_version()
        (consumer_src / "CMakeLists.txt").write_text(consumer_cmake(sdk_version), encoding="utf-8")
        (consumer_src / "main.cpp").write_text(build_consumer_cpp(installed_headers), encoding="utf-8")
        (consumer_src / "nominmax_abi.cpp").write_text(build_nominmax_cpp(installed_headers), encoding="utf-8")

        subprocess.run(
            [
                "cmake",
                "-S",
                str(consumer_src),
                "-B",
                str(consumer_bld),
                f"-DCMAKE_PREFIX_PATH={install_prefix}",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(consumer_bld), "--config", "Release", "--parallel"],
            check=True,
        )
        exe = consumer_bld / ("consumer.exe" if sys.platform == "win32" else "consumer")
        if not exe.is_file():
            exe = consumer_bld / "Release" / ("consumer.exe" if sys.platform == "win32" else "consumer")
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)

        if sys.platform == "win32":
            check_windows_mt_rejection(work_root, install_prefix, consumer_src)

        if args.previous_build:
            check_crossed_sdk(work_root, args.previous_build.resolve(), install_prefix)
        print(f"SDK INSTALL CHECK OK ({len(installed_headers)} headers, nominmax+crt_guard): {proc.stdout.strip()}")
        return 0
    finally:
        if tmp_ctx is not None and not args.keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
