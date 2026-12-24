#!/usr/bin/env python3
"""Build a seventh CPU owner with the production registry in an isolated source tree."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAMILY = "owner_peak"
FOLDERS = ("include", "src", "tests", "third_party", "cmake", "scripts", "tools")


def register(stage: Path) -> None:
    for source in ("CMakeLists.txt", "CMakePresets.json", "LICENSE", "THIRD_PARTY_NOTICES.txt"):
        shutil.copyfile(ROOT / source, stage / source)
    for folder in FOLDERS:
        shutil.copytree(ROOT / folder, stage / folder, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(
        [sys.executable, "-B", "scripts/new_model.py", FAMILY, "--arch", "dense",
         "--drafter", "none", "--root", str(stage)],
        cwd=stage, check=True, stdout=subprocess.DEVNULL,
    )

    # Only the enum, its name and CMake registration change. The same model header
    # applies to every translation unit, including the production host planner.
    model = stage / "src/models/common/model.h"
    text = model.read_text()
    position = text.index("\n};", text.index("enum class ArchFamily"))
    text = text[:position] + f"\n    {FAMILY}," + text[position:]
    position = text.index("\n});", text.index("k_arch_family_names"))
    model.write_text(text[:position] + f'\n    {{"{FAMILY}", ArchFamily::{FAMILY}}},' + text[position:])

    cmake = stage / "CMakeLists.txt"
    text = cmake.read_text()
    position = text.index("foreach(family IN LISTS SEPPIA_RUNTIME_FAMILIES)")
    registration = """
list(APPEND SEPPIA_RUNTIME_FAMILIES owner_peak)
seppia_static_library(seppia_model_owner_peak_host tests/cpu/models/owner_peak/family.cpp)
target_link_libraries(seppia_model_owner_peak_host PUBLIC seppia_models_common_host)
"""
    test = """
seppia_add_test(cpu models_owner_peak tests/cpu/models/owner_peak/open.cpp
                seppia_engine_host seppia_models_registry_host seppia_model_owner_peak_host)
"""
    cmake.write_text(text[:position] + registration + text[position:] + test)


def check(stage: Path) -> None:
    register(stage)
    subprocess.run(["cmake", "--preset", "cpu-tests"],
                   cwd=stage, check=True)
    build = stage / "build-cpu"
    for entry, declaration in (("probe", "owner_peak::family(),"),
                               ("runtime", "models::owner_peak::register_family();")):
        generated = build / "generated" / (entry + "_entries.inc")
        if generated.read_text().splitlines().count(declaration) != 1:
            raise RuntimeError(f"expected exactly one owner_peak declaration in {generated}")
    subprocess.run(["cmake", "--build", "--preset", "cpu-tests", "--target",
                    "test_models_owner_peak"], cwd=stage, check=True)
    subprocess.run([str(build / "test_models_owner_peak")], cwd=stage, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path,
                        help="Directory for a disposable copy and CPU-only build")
    parent = parser.parse_args().work_dir.resolve()
    if any(parent.is_relative_to(ROOT / folder) for folder in FOLDERS):
        parser.error("choose a work directory outside the copied source directories")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="owner-peak-", dir=parent) as tmp:
        check(Path(tmp))


if __name__ == "__main__":
    main()
