#!/usr/bin/env python3
"""Install Seppia C++20 SDK into a prefix and compile+link+run an isolated downstream consumer."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSUMER_CMAKE = """\
cmake_minimum_required(VERSION 3.28)
project(seppia_sdk_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Seppia REQUIRED)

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
    if (prof.ctx.tokens <= 0 || h == 0 || shape.hidden <= 0) {{
        return 1;
    }}
    std::printf("sdk_consumer_ok ctx=%d hash=%llu\\n",
                prof.ctx.tokens, static_cast<unsigned long long>(h));
    return 0;
}}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Seppia CMake install() & downstream C++20 SDK consumer")
    ap.add_argument("--build", required=True, help="Configured & built Seppia CMake build directory")
    ap.add_argument("--prefix", default=None, help="Install prefix (default: temporary directory)")
    ap.add_argument("--keep", action="store_true", help="Do not delete prefix/consumer dir after run")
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

        (consumer_src / "CMakeLists.txt").write_text(CONSUMER_CMAKE, encoding="utf-8")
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
        print(f"SDK INSTALL CHECK OK ({len(installed_headers)} headers): {proc.stdout.strip()}")
        return 0
    finally:
        if tmp_ctx is not None and not args.keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
