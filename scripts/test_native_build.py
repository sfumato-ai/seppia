#!/usr/bin/env python3
"""Configure-probe tests for the native build options (no compilation, no GPU).

Probes the SEPPIA_TARGET_ARCH / SEPPIA_ENABLE_LEGACY_ARCH / SEPPIA_HOST_NATIVE /
SEPPIA_CPU_ARCH / SEPPIA_CPU_TUNE / SEPPIA_LTO_MODE knobs and the
cmake/NativeHardwareDetect.cmake GPU auto-detection by running CMake
configure-only passes against the real CMakeLists.txt. Skipped when no
CMake, C++ compiler, or CUDA toolkit is available.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _norm(text: str) -> str:
    """Collapse whitespace so CMake's 80-column message wrapping cannot break matches."""
    return re.sub(r"\s+", " ", text)


def _find_cmake() -> str | None:
    return shutil.which("cmake") or os.environ.get("SEPPIA_CMAKE")


def _find_cxx() -> str | None:
    for name in ("c++", "g++", "clang++"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _find_nvcc() -> tuple[str, str] | None:
    """Return (nvcc_path, toolkit_root) or None when no CUDA toolkit exists."""
    for var in ("CUDACXX", "CMAKE_CUDA_COMPILER"):
        val = os.environ.get(var)
        if val and Path(val).is_file():
            nvcc = Path(val)
            root = nvcc.parent.parent if nvcc.parent.name == "bin" else nvcc.parent
            return str(nvcc), str(root)
    for var in ("CUDA_PATH", "CUDA_ROOT", "CUDAToolkit_ROOT"):
        root = os.environ.get(var)
        if root:
            nvcc = Path(root) / "bin" / "nvcc"
            if nvcc.is_file():
                return str(nvcc), str(Path(root))
    nvcc = shutil.which("nvcc")
    if nvcc:
        nvcc_path = Path(nvcc)
        root = nvcc_path.parent.parent if nvcc_path.parent.name == "bin" else nvcc_path.parent
        return str(nvcc_path), str(root)
    default = Path("/usr/local/cuda") / "bin" / "nvcc"
    if default.is_file():
        return str(default), "/usr/local/cuda"
    return None


class NativeBuildConfigureProbes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cmake = _find_cmake()
        cls.cxx = _find_cxx()
        cls.cuda = _find_nvcc()

    def setUp(self) -> None:
        if self.cmake is None:
            self.skipTest("cmake not found on PATH or in SEPPIA_CMAKE")
        if self.cxx is None:
            self.skipTest("no C++ compiler found")
        if self.cuda is None:
            self.skipTest("no CUDA toolkit found (set CUDACXX/CUDA_PATH or install CUDA)")
        self._tmp = tempfile.mkdtemp(prefix="seppia-native-probe-")
        self.addCleanup(shutil.rmtree, self._tmp, ignore_errors=True)

    def _configure(self, build_dir: str, extra: list[str]) -> subprocess.CompletedProcess:
        nvcc, toolkit_root = self.cuda
        cmd = [
            self.cmake,
            "-S",
            str(ROOT),
            "-B",
            build_dir,
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DCUDAToolkit_ROOT={toolkit_root}",
            *extra,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    def _cache_text(self, build_dir: str) -> str:
        return (Path(build_dir) / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")

    def test_single_arch_native_configure(self) -> None:
        build_dir = os.path.join(self._tmp, "single-arch")
        proc = self._configure(
            build_dir,
            [
                "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                "-DSEPPIA_TARGET_ARCH=120a",
                "-DSEPPIA_HOST_NATIVE=ON",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertIn("single-arch build restricted to 120a", out)
        self.assertIn("host-native flags: -march=native -mtune=native -O3", out)
        cache = self._cache_text(build_dir)
        self.assertIn("SEPPIA_TARGET_ARCH:STRING=120a", cache)
        self.assertIn("SEPPIA_HOST_NATIVE:BOOL=ON", cache)
        self.assertIn("SEPPIA_ENABLE_LEGACY_ARCH:BOOL=OFF", cache)

    def test_missing_nvidia_smi_falls_back_safely(self) -> None:
        build_dir = os.path.join(self._tmp, "missing-smi")
        bogus = os.path.join(self._tmp, "definitely-not-nvidia-smi")
        proc = self._configure(
            build_dir,
            [
                "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                f"-DSEPPIA_NVIDIA_SMI={bogus}",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertIn("nvidia-smi query failed", out)
        self.assertIn("keeping the default CUDA architectures", out)
        self.assertNotIn("single-arch build restricted", out)

    def test_mocked_gpu_detection_maps_compute_cap(self) -> None:
        fake = os.path.join(self._tmp, "fake-nvidia-smi")
        with open(fake, "w", encoding="utf-8") as handle:
            handle.write('#!/bin/sh\necho "0, 12.0"\n')
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
        build_dir = os.path.join(self._tmp, "mocked-gpu")
        proc = self._configure(
            build_dir,
            [
                "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                f"-DSEPPIA_NVIDIA_SMI={fake}",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertIn("detected GPU 0 -> CUDA architecture 120a", out)
        self.assertIn("single-arch build restricted to 120a", out)

    def test_lto_mode_resolution(self) -> None:
        cases = {
            "off": r"LTO mode: off",
            "thin": r"LTO mode: thin( \(unsupported, off\))?",
            "full": r"LTO mode: full( \(unsupported, off\))?",
        }
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                build_dir = os.path.join(self._tmp, f"lto-{mode}")
                proc = self._configure(
                    build_dir,
                    [
                        "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                        f"-DSEPPIA_LTO_MODE={mode}",
                    ],
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                out = _norm(proc.stdout + proc.stderr)
                self.assertRegex(out, expected)
        with self.subTest(mode="bogus"):
            # Unknown values warn (CMake prints warnings at the end of the
            # output, after the summary) and fall back to auto.
            build_dir = os.path.join(self._tmp, "lto-bogus")
            proc = self._configure(
                build_dir,
                [
                    "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                    "-DSEPPIA_LTO_MODE=bogus",
                ],
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            out = _norm(proc.stdout + proc.stderr)
            self.assertIn("unknown SEPPIA_LTO_MODE='bogus'", out)
            self.assertRegex(out, r"LTO mode: auto \(off\)")

    def test_custom_cpu_arch_tuning(self) -> None:
        build_dir = os.path.join(self._tmp, "custom-cpu")
        proc = self._configure(
            build_dir,
            [
                "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                "-DSEPPIA_CPU_ARCH=x86-64-v2",
                "-DSEPPIA_CPU_TUNE=generic",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertIn("host-native flags: -march=x86-64-v2 -mtune=generic", out)

    def test_cpu_arch_rejects_shell_metacharacters(self) -> None:
        build_dir = os.path.join(self._tmp, "cpu-injection")
        proc = self._configure(
            build_dir,
            [
                "-DSEPPIA_ENABLE_LEGACY_ARCH=OFF",
                "-DSEPPIA_CPU_ARCH=x86_64;rm",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertRegex(out, r"rejecting SEPPIA_CPU_ARCH='x86_64;rm'")

    def test_default_configure_is_untouched(self) -> None:
        build_dir = os.path.join(self._tmp, "default")
        proc = self._configure(build_dir, [])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = _norm(proc.stdout + proc.stderr)
        self.assertNotIn("single-arch build restricted", out)
        self.assertNotIn("host-native flags:", out)
        self.assertNotIn("seppia: detected GPU", out)
        for line in out.splitlines():
            self.assertNotIn("seppia:", line)


if __name__ == "__main__":
    unittest.main()