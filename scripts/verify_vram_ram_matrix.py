#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)


def find_binary(build_dir: Path, name: str) -> Path:
    p = build_dir / name
    if not p.is_file():
        raise FileNotFoundError(f"missing binary: {p}")
    return p


def wait_file(path: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file() and path.stat().st_size > 0:
            return
        time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {path}")


def cuda_probe_alloc(mib: int) -> int:
    code = (
        "import ctypes, sys\n"
        "rt = ctypes.CDLL('libcudart.so')\n"
        "ptr = ctypes.c_void_p()\n"
        f"err = rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t({mib} << 20))\n"
        "if err == 0: rt.cudaFree(ptr)\n"
        "sys.exit(int(err))\n"
    )
    res = run_cmd([sys.executable, "-c", code], timeout=30.0)
    return res.returncode


def check_vram_balloon_controls(build_dir: Path) -> dict[str, object]:
    balloon = find_binary(build_dir, "vram_balloon")
    with tempfile.TemporaryDirectory(prefix="seppia_balloon_ctrl_") as td:
        proc = subprocess.Popen(
            [str(balloon), "--leave-mib", "3072"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if not line.startswith("READY "):
                raise AssertionError(
                    f"vram_balloon failed to print READY: {line!r} stderr={proc.stderr.read() if proc.stderr else ''}"
                )
            ok_err = cuda_probe_alloc(2048)
            oom_err = cuda_probe_alloc(3074)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if ok_err != 0:
            raise AssertionError(f"vram_balloon positive probe (2048 MiB) failed with cudaError={ok_err}")
        if oom_err != 2:
            raise AssertionError(
                f"vram_balloon negative probe (3074 MiB) expected cudaErrorMemoryAllocation(2), got {oom_err}"
            )

        ready2 = Path(td) / "ready_orphan"
        pid_file = Path(td) / "balloon_pid"
        launcher_code = (
            "import subprocess, time\n"
            f"p = subprocess.Popen([{str(balloon)!r}, '--leave-mib', '3072'], stdout=subprocess.PIPE, text=True)\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "line = p.stdout.readline()\n"
            f"if line.startswith('READY '): open({str(ready2)!r}, 'w').write(line)\n"
            "time.sleep(60)\n"
        )
        parent = subprocess.Popen([sys.executable, "-c", launcher_code])
        try:
            wait_file(ready2, 20.0)
            wait_file(pid_file, 5.0)
            bpid = int(pid_file.read_text().strip())
        finally:
            parent.kill()
            parent.wait(timeout=5.0)

        deadline = time.monotonic() + 3.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(bpid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(bpid, signal.SIGKILL)
            raise AssertionError(f"vram_balloon pid={bpid} survived parent SIGKILL (PR_SET_PDEATHSIG failed)")
    return {"vram_2048_mib_cuda_err": ok_err, "vram_3074_mib_cuda_err": oom_err, "pdeathsig_reaped": True}


def check_ram_cgroup_control() -> dict[str, object]:
    touch_code = (
        "b = bytearray(5 << 30)\n"
        "for i in range(0, len(b), 4096): b[i] = 1\n"
    )
    res = run_cmd(
        [
            "systemd-run", "--user", "--scope", "--quiet",
            "-p", "MemoryAccounting=yes",
            "-p", "MemoryMax=4G",
            "-p", "MemorySwapMax=0",
            "--", sys.executable, "-c", touch_code,
        ],
        timeout=60.0,
    )
    if res.returncode not in (137, -9):
        raise AssertionError(f"RAM cgroup negative control expected OOM kill (137/-9), got rc={res.returncode}")
    return {"ram_5gib_in_4gib_rc": res.returncode, "oom_killed": True}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify VRAM/RAM hard-cap negative controls.")
    ap.add_argument("--build-dir", type=Path, default=Path("build/sm89"))
    ap.add_argument("--run-negative-controls", action="store_true")
    args = ap.parse_args()

    report: dict[str, object] = {}
    if args.run_negative_controls:
        report["vram_balloon"] = check_vram_balloon_controls(args.build_dir)
        report["ram_cgroup"] = check_ram_cgroup_control()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
