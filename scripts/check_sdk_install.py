#!/usr/bin/env python3
"""Install Seppia C++20 SDK into a prefix and compile+link+run an isolated downstream consumer."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_project_version() -> str:
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m_cmake = re.search(r"project\s*\(\s*seppia\b[^)]*\bVERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_text)
    if not m_cmake:
        raise RuntimeError("CMakeLists.txt missing project(seppia VERSION X.Y.Z ...)")
    ver = m_cmake.group(1)
    types_text = (ROOT / "include" / "seppia" / "types.h").read_text(encoding="utf-8")
    m_hdr = re.search(r'k_version\s*=\s*"([^"]+)"', types_text)
    if not m_hdr or m_hdr.group(1) != ver:
        raise RuntimeError(
            f"version mismatch: CMakeLists.txt={ver!r} vs include/seppia/types.h={m_hdr.group(1) if m_hdr else None!r}"
        )
    return ver


def consumer_cmake(version: str) -> str:
    return f"""\
cmake_minimum_required(VERSION 3.28)
project(seppia_sdk_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Seppia {version} EXACT REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE seppia::sdk)
if(MSVC)
  target_compile_options(consumer PRIVATE /W4 /WX /utf-8 /Zc:__cplusplus)
else()
  target_compile_options(consumer PRIVATE -Wall -Wextra -Werror)
endif()
"""


def build_consumer_cpp(headers: list[str]) -> str:
    includes = "\n".join(f'#include "seppia/{h}"' for h in headers)
    return f"""\
{includes}

#include <cstdio>

int main() {{
    using namespace seppia::gpu;
    Snapshot snapshot{{}};
    Limit card{{}};
    card.resource = {{ResourceKind::device, 3}};
    card.account.free_bytes = 12;
    card.account.floor_bytes = 2;
    snapshot.limits.push_back(card);
    PhaseCost acquire{{Phase::prepare, 1, card.resource, 10}};
    if (!plan_memory(snapshot, std::span(&acquire, 1))) return 2;
    ++acquire.acquire_bytes;
    const auto rejected = plan_memory(snapshot, std::span(&acquire, 1));
    if (rejected.status != FitStatus::exhausted || rejected.shortfall_bytes != 1) return 3;
    seppia::gpu::Facts facts{{}};
    facts.cc_major = 8;
    facts.cc_minor = 9;
    facts.sms = 128;
    facts.vram_bytes = std::size_t{{24}} << 30;
    facts.has_fp8 = true;
    const seppia::ModelConfig cfg = seppia::ModelConfig::qwen4_35b_a3b();
    const seppia::gpu::Profile prof = seppia::gpu::pick(facts, seppia::gpu::Preset::auto_pick, {{}}, cfg);
    const seppia::weights::Policy pol = seppia::weights::resolve(
        prof.precision.dense, false, seppia::weights::LayerOverrides{{}}, cfg);
    const seppia::kernels::MoeShape shape{{}};
    const uint64_t h = seppia::weights::hash(pol);
    if ((!prof.ctx.is_uncapped_auto() && prof.ctx.tokens <= 0) || h == 0 || shape.hidden <= 0) {{
        return 1;
    }}
    std::printf("sdk_consumer_ok ctx=%d hash=%llu\\n",
                prof.ctx.tokens, static_cast<unsigned long long>(h));
    return 0;
}}
"""


def check_crossed_sdk(root: Path, previous_build: Path, current: Path) -> None:
    previous = root / "previous"
    subprocess.run(["cmake", "--install", str(previous_build), "--config", "Release",
                    "--component", "sdk", "--prefix", str(previous)], check=True)
    for headers in (previous, current):
        source = root / f"abi-{headers.name}"
        source.mkdir(exist_ok=True)
        call = ("plan_memory({}, {}, {}, {}).is_feasible" if headers == previous
                else "bool(plan_memory(Snapshot{}, {}))")
        (source / "main.cpp").write_text(
            '#include "seppia/memory_plan.h"\nusing namespace seppia::gpu;\n'
            f"int main() {{ return {call}; }}\n", encoding="utf-8")
        (source / "CMakeLists.txt").write_text(
            consumer_cmake(read_project_version()).replace(
                f"Seppia {read_project_version()} EXACT REQUIRED", "Seppia REQUIRED"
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
                if not result.returncode or not any(
                    "plan_memory" in line and any(marker in line for marker in
                        ("undefined reference", "LNK2019", "LNK2001", "undefined symbol"))
                    for line in log.splitlines()
                ):
                    raise RuntimeError(f"expected a plan_memory link failure, got {log}")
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

        sdk_version = read_project_version()
        (consumer_src / "CMakeLists.txt").write_text(consumer_cmake(sdk_version), encoding="utf-8")
        (consumer_src / "main.cpp").write_text(build_consumer_cpp(installed_headers), encoding="utf-8")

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
        if args.previous_build:
            check_crossed_sdk(work_root, args.previous_build.resolve(), install_prefix)
        print(f"SDK INSTALL CHECK OK ({len(installed_headers)} headers): {proc.stdout.strip()}")
        return 0
    finally:
        if tmp_ctx is not None and not args.keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
