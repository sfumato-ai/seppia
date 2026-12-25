#!/usr/bin/env python3
"""Regression tests for scripts/check_spills.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check_spills.py"
sys.path.insert(0, str(GATE.parent))
import check_spills as gate

RES_CLEAN = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0")
RES_SPILL = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:24 SHARED:1024 LOCAL:0")
RES_FRAME = ("arch = sm_89", "Function _Z6kernelPf:", "  REG:40 STACK:8 SHARED:1024 LOCAL:0")
SASS_CLEAN = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;")
SASS_FRAME = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       LDC R1, c[0x0][0x37c] ;",
              "        /*0060*/       IADD3 R1, PT, PT, R1, -0x8, RZ ;",
              "        /*02a0*/       R2UR UR4, R1 ;",
              "        /*0070*/       CALL.REL.NOINC 0xc0 ;")
SASS_SPILL = ("arch = sm_89", "Function : _Z6kernelPf",
              "        /*0000*/       MOV R1, c[0x0][0x28] ;",
              "        /*fff0*/       STL [R1+0x8], R44 ;",
              "        /*ffe0*/       LDL R16, [R1+0x8] ;")
ELF_AT_CAP = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
              "    Value: 0x28", ".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAX_THREADS",
              "    Format: EIFMT_SVAL", "    Value: 0x100 0x1 0x1")
ELF_HEAD_ROOM = (".nv.info._Z6kernelPf", "    Attribute: EIATTR_MAXREG_COUNT", "    Format: EIFMT_HVAL",
                 "    Value: 0xff")


@dataclass(frozen=True)
class Case:
    cid: str
    dumper: str
    flags: tuple[str, ...]
    rc: int
    expect: tuple[str, ...]
    absent: tuple[str, ...] = ()


CASES = (
    Case("clean-strict-all", "clean", ("--strict-all",), 0, ("All inspected kernels compiled",)),
    Case("spill-strict-hot", "spill", ("--strict-hot",), 1, ("FAIL(hot)", "**24**")),
    Case("frame-strict-hot", "frame", ("--strict-hot",), 0,
         ("No kernel moves a value through local memory", "reserved stack frame(s) without local traffic")),
    Case("frame-strict-all", "frame", ("--strict-all",), 1,
         ("Reserved stack frames", "reserved stack frame(s) without local traffic")),
    Case("unparsed-strict-all", "fail", ("--strict-all",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-strict-hot", "fail", ("--strict-hot",), 1, ("could not be inspected", "rc=1")),
    Case("unparsed-opt-out", "fail", ("--strict-all", "--allow-unparsed"), 0, ("could not be inspected",)),
    Case("unparsed-informational", "fail", (), 0, ("could not be inspected",)),
    Case("resdump-rc1-strict-all", "resfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-resource-usage failed (rc=1)")),
    Case("sassdump-rc1-strict-all", "sassfail", ("--strict-all",), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "**24**")),
    Case("sassdump-clean-strict-all", "sassfail_clean", ("--full-sass", "--strict-all"), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("sassdump-clean-strict-hot", "sassfail_clean", ("--full-sass", "--strict-hot"), 1,
         ("could not be inspected", "--dump-sass failed (rc=1)", "cuobjdump: error: sass dump failed")),
    Case("two-pass-clean-skips-sassfail", "sassfail_clean", ("--strict-all",), 0,
         ("All inspected kernels compiled",)),
    Case("empty-strict-all", "empty", ("--strict-all",), 1, ("0 functions parsed",)),
    Case("empty-allow-unparsed", "empty", ("--strict-all", "--allow-unparsed"), 0,
         ("All inspected kernels",)),
    Case("ceiling-strict-hot", "ceiling", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/40", "256", "at their register budget")),
    Case("headroom-strict-hot", "headroom", ("--strict-hot",), 1,
         ("FAIL(hot)", "40/255"), ("register budget",)),
    Case("elfdump-fail-strict-hot", "elffail", ("--strict-hot",), 1,
         ("FAIL(hot)", "| 40 |"), ("register budget",)),
)


def write_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...],
               res_rc: int = 0, sass_rc: int = 0, stderr_line: str = "",
               elf: tuple[str, ...] = (), elf_rc: int = 0) -> str:
    if os.name == "nt":
        path = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {line}" for line in res]
        if stderr_line and res_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {res_rc}", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {line}" for line in sass]
        if stderr_line and sass_rc != 0:
            body += [f"  echo {stderr_line} 1>&2"]
        body += [f"  exit /b {sass_rc}", ")"]
        body += ['if "%1"=="--dump-elf" (']
        body += [f"  echo {line}" for line in elf]
        body += [f"  exit /b {elf_rc}", ")"]
        body += ["exit /b 1"]
        path.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(path)
    path = work / f"{name}.sh"
    script = ['#!/bin/sh', 'case "$1" in']
    script.append("--dump-resource-usage)")
    if res:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in res))
    if stderr_line and res_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
    script += [f"  exit {res_rc}", "  ;;", "--dump-sass)"]
    if sass:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in sass))
    if stderr_line and sass_rc != 0:
        script.append("  printf -- '%s\\n' " + shlex.quote(stderr_line) + " >&2")
    script += [f"  exit {sass_rc}", "  ;;", "--dump-elf)"]
    if elf:
        script.append("  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in elf))
    script += [f"  exit {elf_rc}", "  ;;", "esac", "exit 1"]
    path.write_text("\n".join(script) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def write_logging_stub(work: Path, name: str, log_path: Path,
                       res: tuple[str, ...],
                       sass_by_arch_fn: dict[tuple[str, str], tuple[str, ...]],
                       res_rc: int = 0, sass_rc: int = 0) -> str:
    py_body = work / f"{name}_impl.py"
    cfg = {
        "log_path": str(log_path),
        "res": list(res),
        "sass": [[a, f, list(lines)] for (a, f), lines in sass_by_arch_fn.items()],
        "res_rc": res_rc,
        "sass_rc": sass_rc,
    }
    cfg_path = work / f"{name}_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    py_body.write_text(
        "import json, sys\n"
        f"cfg = json.loads(open({str(cfg_path)!r}, encoding='utf-8').read())\n"
        "args = sys.argv[1:]\n"
        "with open(cfg['log_path'], 'a', encoding='utf-8') as lf:\n"
        "    lf.write(json.dumps(args) + '\\n')\n"
        "if args and args[0] == '--dump-resource-usage':\n"
        "    for ln in cfg['res']:\n"
        "        print(ln)\n"
        "    sys.exit(cfg['res_rc'])\n"
        "if args and args[0] == '--dump-sass':\n"
        "    wanted = None\n"
        "    if '-fun' in args:\n"
        "        idx = args.index('-fun')\n"
        "        wanted = set(args[idx + 1].split(','))\n"
        "    by_arch = {}\n"
        "    for arch, fn, lines in cfg['sass']:\n"
        "        if wanted is None or fn in wanted:\n"
        "            by_arch.setdefault(arch, []).append((fn, lines))\n"
        "    for arch, items in by_arch.items():\n"
        "        print(f'arch = {arch}')\n"
        "        for fn, lines in items:\n"
        "            print(f'Function : {fn}')\n"
        "            for ln in lines:\n"
        "                print(ln)\n"
        "    sys.exit(cfg['sass_rc'])\n"
        "if args and args[0] == '--dump-elf':\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        path = work / f"{name}.cmd"
        path.write_text(f'@echo off\r\n"{sys.executable}" "{py_body}" %*\r\n', encoding="ascii", newline="")
        return str(path)
    path = work / f"{name}.sh"
    path.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_body))} "$@"\n',
                    encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def run_gate(dumper: str, flags: tuple[str, ...], work: Path) -> tuple[int, str]:
    target = work / "fake.cu.o"
    target.write_bytes(b"\x7fELF")
    cmd = [sys.executable, str(GATE), str(target), "--cuobjdump", dumper, *flags]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    return p.returncode, p.stdout + p.stderr


def baseline_entry(**over) -> dict:
    entry = {"arch": "sm_89", "source": "fake.cu", "mangled_stem": "_Z6kernelPf",
             "stl": 1, "ldl": 1, "stack": 24, "local": 0, "regs": 40, "max_regs": 40}
    entry.update(over)
    return entry


def write_baseline(work: Path, name: str, entries: list[dict] | None = None, text: str | None = None) -> str:
    path = work / f"{name}.json"
    path.write_text(text if text is not None else json.dumps({"entries": entries}),
                    encoding="utf-8", newline="")
    return str(path)


def main() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stubs = {
            "clean": write_stub(work, "clean", RES_CLEAN, SASS_CLEAN),
            "spill": write_stub(work, "spill", RES_SPILL, SASS_SPILL),
            "frame": write_stub(work, "frame", RES_FRAME, SASS_FRAME),
            "fail": write_stub(work, "fail", (), (), res_rc=1, sass_rc=1),
            "resfail": write_stub(work, "resfail", RES_CLEAN, SASS_CLEAN, res_rc=1),
            "sassfail": write_stub(work, "sassfail", RES_SPILL, SASS_CLEAN, sass_rc=1),
            "sassfail_clean": write_stub(work, "sassfail_clean", RES_CLEAN, SASS_CLEAN, sass_rc=1,
                                         stderr_line="cuobjdump: error: sass dump failed"),
            "empty": write_stub(work, "empty", (), (), 0, 0),
            "ceiling": write_stub(work, "ceiling", RES_SPILL, SASS_SPILL, elf=ELF_AT_CAP),
            "headroom": write_stub(work, "headroom", RES_SPILL, SASS_SPILL, elf=ELF_HEAD_ROOM),
            "elffail": write_stub(work, "elffail", RES_SPILL, SASS_SPILL, elf_rc=1),
        }
        for case in CASES:
            checks += 1
            rc, out = run_gate(stubs[case.dumper], case.flags, work)
            missing = [e for e in case.expect if e not in out]
            leaked = [e for e in case.absent if e in out]
            ok = rc == case.rc and not missing and not leaked
            print(f"{'PASS' if ok else 'FAIL'} {case.cid}: rc={rc} expected={case.rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} leaked={leaked}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))

        def run_json(cid: str, dumper: str, path: Path, predicate, extra_flags: tuple[str, ...] = ()) -> None:
            nonlocal failures, checks
            checks += 1
            rc, _ = run_gate(stubs[dumper], ("--strict-all", *extra_flags, "--json", str(path)), work)
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            ok, why = predicate(rc, report)
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} uninspected={len(report.get('uninspected') or [])} "
                  f"empty={len(report.get('empty_targets') or [])}")
            if not ok:
                failures += 1
                print(f"  {why}\n  report={json.dumps(report, indent=None)[:400]}")

        run_json("json-report-clean", "clean", work / "report.json",
                 lambda rc, r: (rc == 0 and r.get("uninspected") == [] and r.get("empty_targets") == [],
                                "expected rc=0 with empty uninspected/empty_targets"))
        run_json("json-report-empty", "empty", work / "report_empty.json",
                 lambda rc, r: (rc == 1 and r.get("uninspected") == [] and len(r.get("empty_targets") or []) == 1,
                                "expected rc=1 fail-closed on non-empty target with 0 parsed functions"))
        run_json("json-report-sassfail", "sassfail", work / "report_bad.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or ""),
                                "expected rc=1 and one uninspected entry mentioning dump-sass"))
        run_json("json-report-sassfail-clean", "sassfail_clean", work / "report_bad_clean.json",
                 lambda rc, r: (rc == 1 and len(r.get("uninspected") or []) == 1
                                and "dump-sass" in ((r.get("uninspected") or [{}])[0].get("error") or "")
                                and all((x.get("stack") or 0) == 0 for x in (r.get("spills") or [])),
                                "expected rc=1, one uninspected entry mentioning dump-sass, no spill rows"),
                 extra_flags=("--full-sass",))
        run_json("json-report-register-ceiling", "ceiling", work / "report_ceiling.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 1
                                and any(x.get("at_cap") and x.get("max_regs") == 40 and x.get("threads") == 256
                                        for x in (r.get("spills") or [])),
                                "expected one row at its 40-register ceiling with 256 threads/block"))
        run_json("json-report-register-headroom", "headroom", work / "report_headroom.json",
                 lambda rc, r: (rc == 1 and r.get("register_ceiling_count") == 0
                                and all(not x.get("at_cap") for x in (r.get("spills") or [])),
                                "expected an uncapped (0xff) budget to clear at_cap"))

        checks += 1
        scan = work / "scan"
        scan.mkdir()
        (scan / "posix.cu.o").write_bytes(b"\x7fELF")
        (scan / "msvc.cu.obj").write_bytes(b"\x7fELF")
        (scan / "test_ignored.cu.obj").write_bytes(b"\x7fELF")
        p = subprocess.run([sys.executable, str(GATE), str(scan), "--cuobjdump", stubs["clean"]],
                           capture_output=True, text=True, cwd=work)
        out = p.stdout + p.stderr
        ok = p.returncode == 0 and "2 target(s)" in out and "test_ignored" not in out
        print(f"{'PASS' if ok else 'FAIL'} dir-discovery-both-suffixes: rc={p.returncode}")
        if not ok:
            failures += 1
            print("\n".join("  | " + line for line in out.strip().splitlines()))

        checks += 1
        ok = (gate.is_cold_allowlisted("_ZN6seppia7kernels15quantize_weightEPKf")
              and gate.is_cold_allowlisted("seppia::kernels::build_rope")
              and not gate.is_cold_allowlisted("_ZN6seppia7kernels4dense12gemv_q4_kernEPf")
              and gate.is_cold_allowlisted("_ZN6seppia4rope11rope_kernelEPKf", allowlist=("rope::rope_kernel",))
              and gate.is_cold_allowlisted("seppia::rope::rope_kernel", allowlist=("rope::rope_kernel",))
              and not gate.is_cold_allowlisted("_ZN6seppia4rope4copyEPf", allowlist=("rope::rope_kernel",))
              and gate.is_cold_allowlisted("MIXED_CASE_Build_RoPe_Kernel"))
        print(f"{'PASS' if ok else 'FAIL'} allowlist-mangled-fallback")
        if not ok:
            failures += 1

        checks += 1
        ok = (not gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_frame({"stack": 8, "local": 0, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 0, "stl": 1, "ldl": 0})
              and gate.has_spill({"stack": 0, "local": 16, "stl": 0, "ldl": 0})
              and gate.has_spill({"stack": 8, "local": 0, "stl": 0, "ldl": 0, "sass_unknown": True}))
        print(f"{'PASS' if ok else 'FAIL'} spill-vs-frame-semantics")
        if not ok:
            failures += 1

        checks += 1
        caps = gate.parse_elf_caps("\n".join(ELF_AT_CAP))
        two_archs = gate.parse_elf_caps("\n".join((
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x20",
            "Fatbin elf code:", "arch = sm_120",
            ".nv.info._Za", "Attribute: EIATTR_MAXREG_COUNT", "Format: EIFMT_HVAL", "Value: 0x40")))
        ok = (caps == {(None, "_Z6kernelPf"): (40, 256)}
              and gate.parse_elf_caps("\n".join(ELF_HEAD_ROOM)) == {(None, "_Z6kernelPf"): (255, None)}
              and two_archs == {(None, "_Za"): (32, None), ("sm_120", "_Za"): (64, None)}
              and gate.lookup_caps(two_archs, "sm_120", "_Za") == (64, None)
              and gate.lookup_caps(two_archs, "sm_89", "_Za") == (32, None)
              and gate.lookup_caps({}, "sm_89", "_Za") == (None, None)
              and gate.at_register_ceiling({"regs": 40, "max_regs": 40})
              and gate.at_register_ceiling({"regs": 55, "max_regs": 56})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": 255})
              and not gate.at_register_ceiling({"regs": 40, "max_regs": None}))
        print(f"{'PASS' if ok else 'FAIL'} elf-register-budget-parsing caps={caps}")
        if not ok:
            failures += 1

        def run_base(cid: str, entries: list[dict] | None, flags: tuple[str, ...], want_rc: int,
                     expect: tuple[str, ...] = (), absent: tuple[str, ...] = (),
                     text: str | None = None, dumper: str = "spill", delete: bool = False) -> None:
            nonlocal failures, checks
            checks += 1
            path = write_baseline(work, f"bl_{cid}", entries, text=text)
            if delete:
                Path(path).unlink()
            rc, out = run_gate(stubs[dumper], flags + ("--baseline", path), work)
            missing = [e for e in expect if e not in out]
            leaked = [e for e in absent if e in out]
            ok = rc == want_rc and not missing and not leaked
            print(f"{'PASS' if ok else 'FAIL'} {cid}: rc={rc} expected={want_rc}")
            if not ok:
                failures += 1
                print(f"  missing={missing} leaked={leaked}")
                print("\n".join("  | " + line for line in out.strip().splitlines()))

        run_base("baseline-match", [baseline_entry()], ("--strict-hot",), 0,
                 ("BASELINE", "**1** baselined", "**0** new"))
        run_base("baseline-new-debt", [baseline_entry(mangled_stem="_Zother")], ("--strict-hot",), 1,
                 ("FAIL(hot)", "**1** new"))
        run_base("baseline-regression", [baseline_entry(stl=0)], ("--strict-hot",), 1,
                 ("FAIL(regression)", "**1** regressed"))
        run_base("baseline-fail-closed-missing", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), delete=True)
        run_base("baseline-fail-closed-malformed", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), text="{not json")
        run_base("baseline-fail-closed-bare-list", None, ("--strict-hot",), 1,
                 ("cannot use --baseline",), text='[{"arch": "sm_89"}]')
        run_base("baseline-stale-arch-scoped",
                 [baseline_entry(), baseline_entry(arch="sm_120", mangled_stem="_Zfar")],
                 ("--strict-hot",), 0, ("not covered by this run",), absent=("no longer spills",))
        run_base("baseline-stale-prune",
                 [baseline_entry(), baseline_entry(mangled_stem="_Zgone")],
                 ("--strict-hot",), 0, ("no longer spills", "prune"))
        run_base("baseline-stale-after-fix", [baseline_entry()], ("--strict-hot",), 0,
                 ("no longer spills", "prune"), absent=("BASELINE",), dumper="clean")
        run_base("baseline-strict-all-ignores", [baseline_entry()], ("--strict-all",), 1,
                 ("FAIL(hot)", "ignores --baseline"), absent=("BASELINE",))

        checks += 1
        path = write_baseline(work, "bl_json", [baseline_entry()])
        report_path = work / "report_baseline.json"
        p = subprocess.run([sys.executable, str(GATE), str(work / "fake.cu.o"), "--cuobjdump", stubs["spill"],
                            "--strict-hot", "--baseline", path, "--json", str(report_path)],
                           capture_output=True, text=True, cwd=work)
        rep = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        ok = (p.returncode == 0 and rep.get("baselined_count") == 1 and rep.get("new_hot_spill_count") == 0
              and rep.get("regression_count") == 0 and (rep.get("baseline") or "").endswith("bl_json.json")
              and all(x.get("baselined") for x in (rep.get("spills") or [])))
        print(f"{'PASS' if ok else 'FAIL'} json-report-baseline: rc={p.returncode} "
              f"baselined={rep.get('baselined_count')} new={rep.get('new_hot_spill_count')}")
        if not ok:
            failures += 1
            print(f"  report={json.dumps(rep, indent=None)[:400]}")

        checks += 1
        anon = "_ZN6seppia7kernels5dense6detail52_GLOBAL__N__87f4764b_19_nvfp4_quant_120a_cu_fdd10ba730quantize"
        ok = (gate.source_of("CMakeFiles/seppia_kernels_attn.dir/src/kernels/attn/decode_tc.cu.o") == "src/kernels/attn/decode_tc.cu"
              and gate.source_of("CMakeFiles\\seppia_kernels_attn.dir\\src\\kernels\\attn\\decode_tc.cu.obj") == "src/kernels/attn/decode_tc.cu"
              and gate.source_of("probe_120a.obj") == "probe_120a.obj"
              and gate.mangled_stem(anon) == "_ZN6seppia7kernels5dense6detail30quantize"
              and gate.regresses({"stl": 2, "ldl": 2, "stack": 8, "local": 0},
                                 {"stl": 2, "ldl": 2, "stack": 8, "local": 0}) is False
              and gate.regresses({"stl": 3, "ldl": 2, "stack": 8, "local": 0},
                                 {"stl": 2, "ldl": 2, "stack": 8, "local": 0}) is True)
        print(f"{'PASS' if ok else 'FAIL'} baseline-helpers")
        if not ok:
            failures += 1

        def read_log(lp: Path) -> list[list[str]]:
            if not lp.is_file():
                return []
            return [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines() if line.strip()]

        # 1. Two-pass zero --dump-sass calls when all kernels have STACK:0 LOCAL:0
        checks += 1
        log_clean = work / "log_clean.jsonl"
        clean_res = (
            "arch = sm_89", "Function _Z5kernAv:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
            "arch = sm_120", "Function _Z5kernAv:", "  REG:40 STACK:0 SHARED:0 LOCAL:0",
        )
        clean_sass = {
            ("sm_89", "_Z5kernAv"): ("        /*0000*/       MOV R1, c[0x0][0x28] ;",),
            ("sm_120", "_Z5kernAv"): ("        /*0000*/       MOV R1, c[0x0][0x28] ;",),
        }
        stub_clean_log = write_logging_stub(work, "log_clean", log_clean, clean_res, clean_sass)
        rc, out = run_gate(stub_clean_log, ("--strict-hot",), work)
        calls = read_log(log_clean)
        sass_calls = [c for c in calls if c and c[0] == "--dump-sass"]
        res_calls = [c for c in calls if c and c[0] == "--dump-resource-usage"]
        ok = rc == 0 and len(res_calls) == 1 and len(sass_calls) == 0
        print(f"{'PASS' if ok else 'FAIL'} two-pass-zero-sass-when-clean: rc={rc} res={len(res_calls)} sass={len(sass_calls)}")
        if not ok:
            failures += 1
            print(f"  calls={calls}\n  out={out.strip()}")

        # 2. --full-sass bypass forces full --dump-sass without -fun even when clean
        checks += 1
        log_full = work / "log_full.jsonl"
        stub_full_log = write_logging_stub(work, "log_full", log_full, clean_res, clean_sass)
        rc, out = run_gate(stub_full_log, ("--full-sass", "--strict-hot"), work)
        calls = read_log(log_full)
        sass_calls = [c for c in calls if c and c[0] == "--dump-sass"]
        ok = rc == 0 and len(sass_calls) == 1 and "-fun" not in sass_calls[0]
        print(f"{'PASS' if ok else 'FAIL'} full-sass-bypass: rc={rc} sass={sass_calls}")
        if not ok:
            failures += 1
            print(f"  out={out.strip()}")

        # 3. Independent (arch, symbol) tracking: sm_120-only spill is never masked by clean sm_89
        checks += 1
        log_arch = work / "log_arch.jsonl"
        arch_res = (
            "arch = sm_89",
            "Function _Z6sharedPf:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
            "Function _Z6untouchv:", "  REG:24 STACK:0 SHARED:0 LOCAL:0",
            "arch = sm_120",
            "Function _Z6sharedPf:", "  REG:64 STACK:24 SHARED:0 LOCAL:0",
            "Function _Z6untouchv:", "  REG:24 STACK:0 SHARED:0 LOCAL:0",
        )
        arch_sass = {
            ("sm_89", "_Z6sharedPf"): ("        /*0000*/       MOV R1, c[0x0][0x28] ;",),
            ("sm_120", "_Z6sharedPf"): (
                "        /*0000*/       STL [R1+0x8], R44 ;",
                "        /*0010*/       LDL R16, [R1+0x8] ;",
            ),
            ("sm_89", "_Z6untouchv"): ("        /*0000*/       MOV R1, c[0x0][0x28] ;",),
            ("sm_120", "_Z6untouchv"): ("        /*0000*/       MOV R1, c[0x0][0x28] ;",),
        }
        stub_arch = write_logging_stub(work, "log_arch", log_arch, arch_res, arch_sass)
        arch_json = work / "report_arch.json"
        rc, out = run_gate(stub_arch, ("--strict-hot", "--json", str(arch_json)), work)
        rep = json.loads(arch_json.read_text(encoding="utf-8")) if arch_json.is_file() else {}
        calls = read_log(log_arch)
        sass_calls = [c for c in calls if c and c[0] == "--dump-sass"]
        queried = [c[c.index("-fun") + 1] for c in sass_calls if "-fun" in c]
        spills = rep.get("spills") or []
        ok = (rc == 1 and len(sass_calls) == 1 and queried == ["_Z6sharedPf"]
              and len(spills) == 1 and spills[0]["arch"] == "sm_120"
              and spills[0]["mangled"] == "_Z6sharedPf"
              and spills[0]["stl"] == 1 and spills[0]["ldl"] == 1
              and rep.get("total_entries") == 4)
        print(f"{'PASS' if ok else 'FAIL'} two-pass-independent-arch-tracking: rc={rc} queried={queried} spills={len(spills)}")
        if not ok:
            failures += 1
            print(f"  calls={calls}\n  rep={json.dumps(rep)[:400]}")

        # 4. -fun chunking <= 64 symbols per invocation when > 64 suspects exist
        checks += 1
        log_chunk = work / "log_chunk.jsonl"
        n_suspects = 130
        chunk_res_lines = ["arch = sm_89"]
        chunk_sass_map: dict[tuple[str, str], tuple[str, ...]] = {}
        expected_suspects = []
        for idx in range(n_suspects):
            fn = f"_Z7suspect{idx:03d}v"
            expected_suspects.append(fn)
            chunk_res_lines += [f"Function {fn}:", "  REG:48 STACK:16 SHARED:0 LOCAL:0"]
            chunk_sass_map[("sm_89", fn)] = ("        /*0000*/       STL [R1+0x0], R8 ;",)
        for idx in range(10):
            fn = f"_Z5clean{idx:02d}v"
            chunk_res_lines += [f"Function {fn}:", "  REG:24 STACK:0 SHARED:0 LOCAL:0"]
            chunk_sass_map[("sm_89", fn)] = ("        /*0000*/       MOV R1, c[0x0][0x28] ;",)
        stub_chunk = write_logging_stub(work, "log_chunk", log_chunk, tuple(chunk_res_lines), chunk_sass_map)
        chunk_json = work / "report_chunk.json"
        rc, out = run_gate(stub_chunk, ("--strict-hot", "--json", str(chunk_json)), work)
        rep = json.loads(chunk_json.read_text(encoding="utf-8")) if chunk_json.is_file() else {}
        calls = read_log(log_chunk)
        sass_calls = [c for c in calls if c and c[0] == "--dump-sass"]
        chunk_lists = [c[c.index("-fun") + 1].split(",") for c in sass_calls if "-fun" in c]
        flat_queried = [sym for ch in chunk_lists for sym in ch]
        ok = (rc == 1 and rep.get("hot_spill_count") == n_suspects
              and len(sass_calls) == 3 and len(chunk_lists) == 3
              and all(1 <= len(ch) <= 64 for ch in chunk_lists)
              and sorted(flat_queried) == sorted(expected_suspects))
        print(f"{'PASS' if ok else 'FAIL'} two-pass-fun-chunking-le-64: rc={rc} chunks={[len(c) for c in chunk_lists]} "
              f"hot={rep.get('hot_spill_count')}")
        if not ok:
            failures += 1
            print(f"  sass_calls={len(sass_calls)} flat={len(flat_queried)} out={out.strip()[:300]}")

        # 5. Fail-closed on 0 parsed functions from non-empty binary (and 0-byte empty file allowed)
        checks += 1
        rc_info, out_info = run_gate(stubs["empty"], (), work)
        zero_target = work / "zero_bytes.cu.o"
        zero_target.write_bytes(b"")
        p_zero = subprocess.run([sys.executable, str(GATE), str(zero_target), "--cuobjdump", stubs["empty"], "--strict-hot"],
                                capture_output=True, text=True, cwd=work)
        corrupt_stub = write_stub(work, "corrupt_res",
                                  ("arch = sm_89", "Function _Z3foov:", "  CORRUPT_RESOURCE_LINE"), ())
        rc_corrupt, out_corrupt = run_gate(corrupt_stub, ("--strict-hot",), work)
        ok = (rc_info == 1 and "0 functions parsed" in out_info
              and p_zero.returncode == 0
              and rc_corrupt == 1)
        print(f"{'PASS' if ok else 'FAIL'} fail-closed-zero-parsed: info_rc={rc_info} zero_rc={p_zero.returncode} corrupt_rc={rc_corrupt}")
        if not ok:
            failures += 1
            print(f"  info_out={out_info.strip()}\n  corrupt_out={out_corrupt.strip()}")

        # 6. Cross-arch CUDA ODR collision (same mangled kernel in sm_120 and sm_120a/sm_120f)
        checks += 1
        odr_stub = write_stub(
            work, "odr_collide",
            ("arch = sm_120", "Function _Z13quantize_kernPf:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
             "arch = sm_120a", "Function _Z13quantize_kernPf:", "  REG:40 STACK:0 SHARED:0 LOCAL:0"),
            (),
        )
        odr_json = work / "report_odr.json"
        rc_odr, out_odr = run_gate(odr_stub, ("--strict-hot", "--json", str(odr_json)), work)
        rep_odr = json.loads(odr_json.read_text(encoding="utf-8")) if odr_json.is_file() else {}
        clean_multi_stub = write_stub(
            work, "multi_arch_ok",
            ("arch = sm_89", "Function _Z13quantize_kernPf:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
             "arch = sm_120", "Function _Z13quantize_kernPf:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
             "arch = sm_120a", "Function _Z18quantize_kern_120aPf:", "  REG:40 STACK:0 SHARED:0 LOCAL:0"),
            (),
        )
        rc_multi, out_multi = run_gate(clean_multi_stub, ("--strict-hot",), work)
        ok = (rc_odr == 1 and "Cross-arch CUDA ODR" in out_odr
              and rep_odr.get("odr_collision_count") == 1
              and rc_multi == 0)
        print(f"{'PASS' if ok else 'FAIL'} cross-arch-odr-collision: odr_rc={rc_odr} multi_rc={rc_multi}")
        if not ok:
            failures += 1
            print(f"  odr_out={out_odr.strip()[:300]}\n  multi_out={out_multi.strip()[:300]}")

        # 7. Fail closed when --arch or --filter matches 0 kernel-arch records under --strict-*
        checks += 1
        rc_miss_arch, out_miss_arch = run_gate(stubs["clean"], ("--strict-hot", "--arch", "sm_120"), work)
        rc_miss_filt, out_miss_filt = run_gate(stubs["clean"], ("--strict-hot", "--filter", "nonexistent_kern"), work)
        ok = (rc_miss_arch == 1 and "0 kernel-arch entries matched" in out_miss_arch
              and rc_miss_filt == 1 and "0 kernel-arch entries matched" in out_miss_filt)
        print(f"{'PASS' if ok else 'FAIL'} fail-closed-zero-matched: arch_rc={rc_miss_arch} filt_rc={rc_miss_filt}")
        if not ok:
            failures += 1
            print(f"  arch_out={out_miss_arch.strip()[:200]}\n  filt_out={out_miss_filt.strip()[:200]}")

        # 8. Anchored test_ allowlist does not exempt fastest_/latest_/greatest_/smallest_
        checks += 1
        ok = (gate.is_cold_allowlisted("test_gemv_kernel") is True
              and gate.is_cold_allowlisted("src/test_helper.cu") is True
              and gate.is_cold_allowlisted("ns::test_probe") is True
              and gate.is_cold_allowlisted("fastest_gemv_kernel") is False
              and gate.is_cold_allowlisted("latest_attn_decode") is False
              and gate.is_cold_allowlisted("greatest_reduce") is False
              and gate.is_cold_allowlisted("smallest_tile_gemm") is False)
        print(f"{'PASS' if ok else 'FAIL'} anchored-test-allowlist")
        if not ok:
            failures += 1

    print(f"\n{checks - failures}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
