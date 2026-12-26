#!/usr/bin/env python3
"""Single-command pre-merge verification gate for seppia (local contributors, agents, and CI)."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n==> {_fmt_cmd(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)


def _ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def _default_ctest_jobs() -> int:
    return max(1, os.cpu_count() or 1)


def _run_parallel(cmds: list[list[str]], max_workers: int) -> None:
    def _exec(cmd: list[str]) -> tuple[list[str], int, float, str]:
        t0 = time.monotonic()
        res = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        return cmd, res.returncode, time.monotonic() - t0, res.stdout

    workers = max(1, min(max_workers, len(cmds)))
    failures: list[tuple[list[str], int, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for cmd, rc, dt, out in pool.map(_exec, cmds):
            label = cmd[-1] if len(cmd) >= 2 else _fmt_cmd(cmd)
            if rc == 0:
                print(f"PASS  {label} ({dt:.2f}s)", flush=True)
            else:
                print(f"FAIL  {label} (exit {rc}, {dt:.2f}s)", file=sys.stderr, flush=True)
                failures.append((cmd, rc, out))
    if failures:
        for cmd, rc, out in failures:
            print(f"\n==> FAILED (exit {rc}): {_fmt_cmd(cmd)}\n{out}", file=sys.stderr, flush=True)
        raise SystemExit(failures[0][1])


def _ctest_zero_skip(
    build_dir: Path,
    label: str,
    filt: str | None,
    repeat: int = 1,
    hide_gpu: bool = False,
    jobs: int | None = None,
) -> None:
    cfg = _ctest_cfg_flags(build_dir)
    list_cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", label, "-N"]
    if filt:
        list_cmd += ["-R", filt]
    list_out = subprocess.check_output(list_cmd, cwd=ROOT, text=True)
    m = re.search(r"Total Tests:\s*(\d+)", list_out)
    expected = int(m.group(1)) if m else 0
    if expected <= 0:
        print(f"\nPREMERGE GATE FAILED: 0 tests matched label '{label}' (cmd: {_fmt_cmd(list_cmd)})", file=sys.stderr)
        raise SystemExit(1)

    n_jobs = _default_ctest_jobs() if jobs is None else max(1, jobs)
    cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", label, "--no-tests=error", "--output-on-failure"]
    if n_jobs > 1:
        cmd += ["-j", str(n_jobs)]
    if filt:
        cmd += ["-R", filt]
    if repeat > 1:
        cmd += ["--repeat", f"until-fail:{repeat}"]
    env = os.environ.copy()
    if "LSAN_OPTIONS" in env:
        parts = []
        for token in env["LSAN_OPTIONS"].split(":"):
            if token.startswith("suppressions="):
                raw_path = token[len("suppressions="):]
                p = Path(raw_path)
                if not p.is_absolute() and (ROOT / p).is_file():
                    token = f"suppressions={(ROOT / p).resolve()}"
            parts.append(token)
        env["LSAN_OPTIONS"] = ":".join(parts)
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f"\n==> CUDA_VISIBLE_DEVICES=\"\" {_fmt_cmd(cmd)}", flush=True)
    else:
        print(f"\n==> {_fmt_cmd(cmd)}", flush=True)

    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)

    passed = sum(1 for ln in lines if re.search(r"   Passed\s+\d", ln))
    expected_runs = expected * repeat
    skipped = re.search(r"\*\*\*Skipped|Not Run|did not run", log)
    summary_ok = re.search(rf"100% tests passed(, 0 tests failed)? out of {expected}\b", log)
    if skipped or not summary_ok or passed != expected_runs:
        print(
            f"\nPREMERGE GATE FAILED: expected {expected}/{expected} '{label}' tests passed ({expected_runs} runs) "
            f"with 0 skipped (counted passed={passed}, skipped={bool(skipped)})",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _detect_dead_wiring_base() -> str | None:
    refs: list[str] = []
    gh_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if gh_base:
        refs.append(f"origin/{gh_base}")
    if "origin/main" not in refs:
        refs.append("origin/main")

    for ref in refs:
        if subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode != 0:
            continue
        mb = subprocess.run(
            ["git", "merge-base", ref, "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if mb.returncode != 0 or not mb.stdout.strip():
            continue
        merge_base = mb.stdout.strip()
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip() != merge_base:
            return merge_base
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "-uall", "--", "src/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return merge_base
        return None
    return None


def step_lint(base: str | None = None) -> None:
    py = sys.executable
    dw_base = base or _detect_dead_wiring_base()
    style_cmd = [py, "scripts/style_scan.py", ".", "--include-tests", "--strict"]
    if dw_base:
        style_cmd += ["--check-dead-wiring", dw_base]
    _run(style_cmd)
    _run([py, "scripts/perf_lint.py", "--strict"])
    self_tests = [
        "scripts/test_perf_lint.py",
        "scripts/test_style_scan.py",
        "scripts/test_new_model.py",
        "scripts/test_check_refactor_parity.py",
        "scripts/test_check_spills.py",
        "scripts/test_check_isa_isolation.py",
        "scripts/test_check_dead_kernels.py",
        "scripts/test_check_cuda_sanitizers.py",
        "scripts/test_allocation_trace.py",
        "scripts/test_check_nsys_budget.py",
        "scripts/test_check_serve_identity.py",
        "scripts/test_vision_workloads.py",
        "scripts/test_deploy_pack.py",
        "scripts/test_resplit_pack.py",
        "scripts/test_fetch_hf_fixtures.py",
        "scripts/test_gen_golden_logits.py",
        "scripts/test_install_scripts.py",
        "scripts/test_update_nix_release.py",
        "scripts/test_memory_growth.py",
        "scripts/test_release_gate_gpu.py",
        "scripts/test_soak_test.py",
        "scripts/test_memory_startup.py",
        "scripts/test_web_ui.py",
    ]
    max_workers = min(8, os.cpu_count() or 4)
    print(f"\n==> Running {len(self_tests)} Python self-tests in parallel (workers={max_workers})", flush=True)
    _run_parallel([[py, t] for t in self_tests], max_workers=max_workers)
    if sys.platform.startswith("linux"):
        _run([py, "scripts/test_profile_mem.py"])


def _maybe_check_isa_isolation(build_dir: Path) -> None:
    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        return
    import check_isa_isolation as isa

    spill_obj_dir = build_dir / isa.SPILL_OBJ_REL
    in_ci = bool(os.environ.get("CI"))
    if not spill_obj_dir.is_dir():
        if not in_ci:
            return
    if not shutil.which("objdump") or not shutil.which("nm"):
        if not in_ci:
            print("SKIPPED ISA isolation check (missing objdump or nm)", flush=True)
            return
    elif not in_ci:
        all_objs = all((spill_obj_dir / name).is_file() for name in isa.SPILL_OBJ_POLICIES)
        has_bin = any((build_dir / cand).is_file() for cand in isa.CANDIDATE_LINKED_BINS)
        if not all_objs or not has_bin:
            print("SKIPPED ISA isolation check (partial build)", flush=True)
            return
    _run([sys.executable, "scripts/check_isa_isolation.py", "--build", str(build_dir)])


def _spills_cmd(build_dir: Path, baseline: str | None) -> list[str]:
    cmd = [sys.executable, "scripts/check_spills.py", str(build_dir), "--strict-hot"]
    if baseline:
        cmd += ["--baseline", baseline]
    return cmd


def step_gpu(build_dir: Path, filt: str | None, baseline: str | None) -> None:
    py = sys.executable
    _run(_spills_cmd(build_dir, baseline))
    if sys.platform.startswith("linux") and (build_dir / "CMakeFiles" / "seppia.dir").is_dir():
        _run([py, "scripts/check_dead_kernels.py", "--build", str(build_dir)])
    _ctest_zero_skip(build_dir, "l0", filt, repeat=1, hide_gpu=False, jobs=1)
    san_cmd = [py, "scripts/check_cuda_sanitizers.py", "--build", str(build_dir)]
    if filt:
        san_cmd += ["--filter", filt]
    _run(san_cmd)


def has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    return subprocess.run([smi, "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical pre-merge verification gate for seppia")
    ap.add_argument("--mode", choices=("lint", "cpu", "gpu", "auto"), default="auto")
    ap.add_argument(
        "--step",
        choices=(
            "lint",
            "ctest-cpu",
            "ctest-mt",
            "isa-isolation",
            "spills",
            "dead-kernels",
            "ctest-l0",
            "gpu",
            "release-gpu",
        ),
        default=None,
    )
    ap.add_argument("--build", default="build", help="CMake build directory (default: build)")
    ap.add_argument("--filter", default=None, help="Optional regex passed to ctest -R / cuda sanitizers")
    ap.add_argument("--baseline", default=None, help="Optional spills ratchet baseline JSON")
    ap.add_argument("--base", default=None, help="Optional git base ref for diff-scoped dead-wiring lint check")
    ap.add_argument("--repeat", type=int, default=5, help="Repeat count for ctest-mt (default: 5)")
    ap.add_argument("--jobs", type=int, default=None, help="Parallel CTest workers for CPU/MT steps (default: all CPU cores)")
    ap.add_argument("--bin", dest="seppia_bin", default=None, help="seppia binary for --step release-gpu")
    ap.add_argument("--manifest", default=None, help="Checkpoint manifest JSON for --step release-gpu")
    ap.add_argument("--compare-baseline", default=None, help="Release baseline JSON for --step release-gpu")
    ap.add_argument("--record-baseline", default=None, help="Write release baseline JSON for --step release-gpu")
    ap.add_argument("--tier", choices=("quick", "release"), default="release", help="Tier for --step release-gpu")
    ap.add_argument("--dry-run", action="store_true", help="Dry-run mode for --step release-gpu")
    args = ap.parse_args(argv)
    build_dir = Path(args.build) if Path(args.build).is_absolute() else (ROOT / args.build)

    if args.step == "release-gpu":
        if not args.manifest:
            ap.error("--step release-gpu requires --manifest")
        bin_path = args.seppia_bin or str(build_dir / "seppia")
        cmd = [
            sys.executable,
            "scripts/release_gate_gpu.py",
            "--bin",
            bin_path,
            "--manifest",
            args.manifest,
            "--tier",
            args.tier,
        ]
        if args.compare_baseline:
            cmd += ["--compare-baseline", args.compare_baseline]
        if args.record_baseline:
            cmd += ["--record-baseline", args.record_baseline]
        if args.dry_run:
            cmd.append("--dry-run")
        _run(cmd)
        return 0

    if args.step == "lint":
        step_lint(args.base)
        return 0
    if args.step == "ctest-cpu":
        if not args.filter:
            _maybe_check_isa_isolation(build_dir)
        _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True, jobs=args.jobs)
        return 0
    if args.step == "isa-isolation":
        _run([sys.executable, "scripts/check_isa_isolation.py", "--build", str(build_dir)])
        return 0
    if args.step == "ctest-mt":
        _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True, jobs=args.jobs)
        return 0
    if args.step == "spills":
        _run(_spills_cmd(build_dir, args.baseline))
        return 0
    if args.step == "dead-kernels":
        _run([sys.executable, "scripts/check_dead_kernels.py", "--build", str(build_dir)])
        return 0
    if args.step == "ctest-l0":
        _ctest_zero_skip(build_dir, "l0", args.filter, repeat=1, hide_gpu=False, jobs=1)
        return 0
    if args.step == "gpu":
        step_gpu(build_dir, args.filter, args.baseline)
        return 0

    step_lint(args.base)
    if args.mode == "lint":
        print("\nPREMERGE GATE OK (mode=lint)")
        return 0

    if not args.filter:
        _maybe_check_isa_isolation(build_dir)
    _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True, jobs=args.jobs)
    _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True, jobs=args.jobs)
    if args.mode == "cpu":
        print("\nPREMERGE GATE OK (mode=cpu)")
        return 0

    if args.mode == "auto" and not has_nvidia_gpu():
        print("\n=== SKIPPED GPU GATES (no NVIDIA GPU detected via nvidia-smi) ===", flush=True)
        print("PREMERGE GATE OK (mode=auto, cpu-only)")
        return 0

    step_gpu(build_dir, args.filter, args.baseline)
    print(f"\nPREMERGE GATE OK (mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
