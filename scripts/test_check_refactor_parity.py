#!/usr/bin/env python3
"""Self-tests for scripts/check_refactor_parity.py; no CUDA toolkit or GPU required."""

from __future__ import annotations

import copy
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TOOL = SCRIPTS_DIR / "check_refactor_parity.py"
sys.path.insert(0, str(SCRIPTS_DIR))
import check_refactor_parity as rp  # noqa: E402


def _write_stub(work: Path, name: str, stdout_lines: tuple[str, ...]) -> str:
    if os.name == "nt":
        p = work / f"{name}.cmd"
        body = ["@echo off"] + [f"echo {line}" for line in stdout_lines] + ["exit /b 0"]
        p.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(p)
    p = work / f"{name}.sh"
    body = ["#!/bin/sh"]
    if stdout_lines:
        body.append("printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in stdout_lines))
    body.append("exit 0")
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def _write_cuobjdump_stub(work: Path, name: str, res: tuple[str, ...], sass: tuple[str, ...]) -> str:
    if os.name == "nt":
        p = work / f"{name}.cmd"
        body = ["@echo off", 'if "%1"=="--dump-resource-usage" (']
        body += [f"  echo {ln}" for ln in res] + ["  exit /b 0", ")"]
        body += ['if "%1"=="--dump-sass" (']
        body += [f"  echo {ln}" for ln in sass] + ["  exit /b 0", ")", "exit /b 1"]
        p.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(p)
    p = work / f"{name}.sh"
    body = [
        "#!/bin/sh",
        'case "$1" in',
        "--dump-resource-usage)",
        "  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in res),
        "  exit 0 ;;",
        "--dump-sass)",
        "  printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in sass),
        "  exit 0 ;;",
        "esac",
        "exit 1",
    ]
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def _write_ctest_stub(work: Path, name: str, text_lines: tuple[str, ...], json_doc: dict) -> str:
    payload = json.dumps(json_doc)
    if os.name == "nt":
        p = work / f"{name}.cmd"
        json_file = work / f"{name}.json"
        json_file.write_text(payload, encoding="utf-8")
        body = [
            "@echo off",
            "echo %* | findstr /C:\"--show-only=json-v1\" >nul",
            f"if %errorlevel%==0 ( type \"{json_file}\" & exit /b 0 )",
        ] + [f"echo {line}" for line in text_lines] + ["exit /b 0"]
        p.write_text("\r\n".join(body) + "\r\n", encoding="ascii", newline="")
        return str(p)
    p = work / f"{name}.sh"
    body = [
        "#!/bin/sh",
        'case "$*" in',
        "*--show-only=json-v1*)",
        "  printf -- '%s\\n' " + shlex.quote(payload),
        "  exit 0 ;;",
        "esac",
        "printf -- '%s\\n' " + " ".join(shlex.quote(x) for x in text_lines),
        "exit 0",
    ]
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_windows_paths_and_flag_extraction() -> None:
    win_repo = Path(r"C:\My Work\seppia")
    assert rp.to_repo_rel(r"C:\My Work\seppia\src\models\common\spill_moe_avx512.cpp", win_repo) == (
        "src/models/common/spill_moe_avx512.cpp"
    )
    assert rp.to_repo_rel(r"..\src\models\common\spill_moe_avx2.cpp", win_repo, r"C:\My Work\seppia\build") == (
        "src/models/common/spill_moe_avx2.cpp"
    )
    assert rp.to_repo_rel(r"src\models\qwen4\forward.cpp", win_repo) == "src/models/qwen4/forward.cpp"

    win_cmd = (
        r'"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" '
        r'-O3 -Xcompiler="/O2 /arch:AVX512 /fp:fast" -Xptxas=-maxrregcount=64 '
        r'-gencode arch=compute_120a,code=sm_120a '
        r'"-DSEPPIA_CORPUS=\"C:\Program Files\seppia\tests\"" '
        r'-DSEPPIA_HAS_CUDA=1 "-IC:\Program Files\foo\\" -c "C:\My Work\seppia\src\a.cu"'
    )
    win_toks = rp._tokenize_command({"command": win_cmd})
    assert win_toks[0] == r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe", win_toks
    assert r"-IC:\Program Files\foo\\" not in win_toks and r"-IC:\Program Files\foo\ " not in win_toks
    assert r"-IC:\Program Files\foo" + "\\" in win_toks, win_toks
    win_flags = rp.extract_critical_flags(win_toks)
    assert win_flags == [
        "--generate-code=arch=compute_120a,code=sm_120a",
        "-DSEPPIA_HAS_CUDA=1",
        "-O3",
        "-maxrregcount=64",
        "/O2",
        "/arch:AVX512",
        "/fp:fast",
    ], f"got {win_flags}"

    arg_toks = rp._tokenize_command({
        "arguments": [
            r"C:\MSVC\cl.exe", "/O2", "/arch:AVX512", "/fp:fast",
            "/DSEPPIA_HAS_CUDA=1", r'/DSEPPIA_CORPUS_DIR="C:\Program Files\corpus"',
            "/I", r"C:\My Work\seppia\src",
        ],
        "command": "ignored when arguments present",
    })
    assert rp.extract_critical_flags(arg_toks) == ["/DSEPPIA_HAS_CUDA=1", "/O2", "/arch:AVX512", "/fp:fast"]

    nvcc_posix = rp.extract_critical_flags(rp._tokenize_command({
        "command": (
            '/usr/local/cuda/bin/nvcc -O3 -DNDEBUG -DSEPPIA_HAS_CUDA=1 '
            '-DSEPPIA_FUZZ_CORPUS_DIR="/home/u/repo/tests/fuzz" '
            '-Xcompiler=-fno-fast-math,-ffp-contract=off '
            '-Xcompiler "-mavx512f -mfma" '
            '"--generate-code=arch=compute_89,code=[compute_89,sm_89]" '
            '--use_fast_math -maxrregcount 64 -MD -MF foo.d'
        ),
    }))
    assert nvcc_posix == [
        "--generate-code=arch=compute_89,code=[compute_89,sm_89]",
        "--use_fast_math",
        "-DNDEBUG",
        "-DSEPPIA_HAS_CUDA=1",
        "-O3",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-mavx512f",
        "-maxrregcount=64",
        "-mfma",
    ], f"got {nvcc_posix}"


def test_source_markers_ignore_comments_strings_and_include_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_markers_") as td:
        root = Path(td)
        h = root / "src" / "models" / "demo" / "demo.h"
        c = root / "src" / "models" / "demo" / "demo.cpp"
        h.parent.mkdir(parents=True, exist_ok=True)
        h.write_text(
            "#ifndef SEPPIA_DEMO_H\n"
            "#define SEPPIA_DEMO_H\n"
            "// perf::state().note(\"commented_out\");\n"
            "/* register_family(); SEPPIA_NVTX_RANGE(\"ignored\"); perf::Range r(\"x\"); */\n"
            "void register_family();\n"
            "#ifdef SEPPIA_HAS_CUDA\n"
            "void launch();\n"
            "#endif\n"
            "#endif\n",
            encoding="utf-8",
        )
        c.write_text(
            "#include \"demo.h\"\n"
            "void launch() {\n"
            "  perf::state().note(\"fallback\", \"http://example.com\");\n"
            "  perf::state().note_engine(\"engine_fb\", \"perf::state().note(\");\n"
            "  perf::Range r(\"step\");\n"
            "  nvtxRangePushA(\"step2\");\n"
            "  const char* msg = \"models::register_factory: bad\";\n"
            "  (void)msg;\n"
            "}\n"
            "void register_family() { register_factory(ArchFamily::demo, &open); }\n",
            encoding="utf-8",
        )
        m = rp.collect_source_markers(root, ["src/models"])
        assert m["perf_note"] == 2, m
        assert m["nvtx"] == 2, m
        assert m["register_model"] == 3, m
        assert m["ifdef_guard"] == 1, m
        assert m["files_scanned"] == 2, m
        assert m["total_code_lines"] > 0, m


def test_cuda_kernels_overloads_and_anon_ns_normalization() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_krn_") as td:
        work = Path(td)
        b1 = work / "b1"
        b2 = work / "b2"
        (b1 / "CMakeFiles" / "seppia_kernels.dir").mkdir(parents=True)
        (b2 / "CMakeFiles" / "seppia_kernels.dir").mkdir(parents=True)
        (b1 / "CMakeFiles" / "seppia_kernels.dir" / "old.cu.o").write_bytes(b"obj")
        (b2 / "CMakeFiles" / "seppia_kernels.dir" / "moved.cu.o").write_bytes(b"obj")

        m_f1 = "_ZN6seppia38_GLOBAL__N__11111111_6_old_cu_aaaaaaaa3krnEPf"
        m_i1 = "_ZN6seppia38_GLOBAL__N__11111111_6_old_cu_aaaaaaaa3krnEPi"
        m_f2 = "_ZN6seppia40_GLOBAL__N__22222222_8_moved_cu_bbbbbbbb3krnEPf"
        m_i2 = "_ZN6seppia40_GLOBAL__N__22222222_8_moved_cu_bbbbbbbb3krnEPi"

        c1 = _write_cuobjdump_stub(
            work, "cuobj1",
            res=(
                "arch = sm_89",
                f"Function {m_f1}:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
                f"Function {m_i1}:", "  REG:48 STACK:0 SHARED:0 LOCAL:0",
            ),
            sass=("arch = sm_89", f"Function : {m_f1}", f"Function : {m_i1}"),
        )
        c2 = _write_cuobjdump_stub(
            work, "cuobj2",
            res=(
                "arch = sm_89",
                f"Function {m_f2}:", "  REG:32 STACK:0 SHARED:0 LOCAL:0",
                f"Function {m_i2}:", "  REG:48 STACK:0 SHARED:0 LOCAL:0",
            ),
            sass=("arch = sm_89", f"Function : {m_f2}", f"Function : {m_i2}"),
        )
        k1 = rp.collect_cuda_kernels(b1, False, c1, 2)
        k2 = rp.collect_cuda_kernels(b2, False, c2, 2)
        assert k1 is not None and k2 is not None
        assert len(k1) == 2 and k1 == k2, (k1, k2)


def test_end_to_end_snapshot_and_compare_cases() -> None:
    with tempfile.TemporaryDirectory(prefix="rp_e2e_") as td:
        work = Path(td)
        repo = work / "repo"
        build = work / "build"
        (repo / "src" / "models" / "common").mkdir(parents=True)
        (build / "CMakeFiles" / "seppia_models_common.dir").mkdir(parents=True)
        (build / "CMakeFiles" / "test_dummy.dir").mkdir(parents=True)

        (repo / "src" / "models" / "common" / "spill_moe_avx512.cpp").write_text(
            "void run() { perf::state().note(\"a\", \"b\"); }\nvoid register_family() {}\n",
            encoding="utf-8",
        )
        (repo / "src" / "models" / "common" / "dflash2.cpp").write_text(
            "void step() { nvtxRangePushA(\"df\"); }\n",
            encoding="utf-8",
        )
        (build / "CMakeFiles" / "seppia_models_common.dir" / "k.cu.o").write_bytes(b"obj")
        (build / "CMakeFiles" / "test_dummy.dir" / "ignored_test.cu.o").write_bytes(b"obj")
        (build / "CTestTestfile.cmake").write_text("# stub\n", encoding="utf-8")
        (build / "seppia").write_bytes(b"bin")

        cc = [
            {
                "directory": str(build),
                "file": str(repo / "src" / "models" / "common" / "spill_moe_avx512.cpp"),
                "command": (
                    "/usr/bin/c++ -O3 -DNDEBUG -mavx512f -mavx512bw -mfma -c "
                    + str(repo / "src" / "models" / "common" / "spill_moe_avx512.cpp")
                ),
            },
            {
                "directory": str(build),
                "file": str(repo / "src" / "models" / "common" / "dflash2.cpp"),
                "command": (
                    "/usr/bin/c++ -O3 -DNDEBUG -DSEPPIA_HAS_CUDA=1 -c "
                    + str(repo / "src" / "models" / "common" / "dflash2.cpp")
                ),
            },
        ]
        (build / "compile_commands.json").write_text(json.dumps(cc), encoding="utf-8")

        cuobj = _write_cuobjdump_stub(
            work,
            "cuobjdump",
            res=("arch = sm_89", "Function _Z7hot_krnPf:", "  REG:40 STACK:0 SHARED:1024 LOCAL:0"),
            sass=("arch = sm_89", "Function : _Z7hot_krnPf", "  /*0000*/ MOV R1, R2 ;"),
        )
        ctest = _write_ctest_stub(
            work,
            "ctest",
            ("Test project /build", "  Test #1: core_math", "  Test #2: models_qwen4", "  Test #3: l0_batch", "Total Tests: 3"),
            {
                "tests": [
                    {"name": "core_math", "properties": [{"name": "LABELS", "value": ["cpu", "mt"]}]},
                    {"name": "models_qwen4", "properties": [{"name": "LABELS", "value": ["cpu"]}]},
                    {"name": "l0_batch", "properties": [{"name": "LABELS", "value": ["l0", "sanitizer_kernel"]}]},
                ]
            },
        )
        nm = _write_stub(
            work,
            "nm",
            (
                "0000000000001000 T seppia::models::register_all()",
                "0000000000001010 T seppia::models::(anonymous namespace)::local_fn()",
                "0000000000001020 t seppia::models::internal_static()",
            ),
        )

        before_json = work / "before.json"
        snap = _run_cli([
            "snapshot", "--repo", str(repo), "--build", str(build), "--out", str(before_json),
            "--cuobjdump", cuobj, "--ctest", ctest, "--nm", nm,
        ])
        assert snap.returncode == 0, f"snapshot failed:\n{snap.stdout}\n{snap.stderr}"
        before = json.loads(before_json.read_text(encoding="utf-8"))
        assert before["ctest_tests"] == ["core_math", "l0_batch", "models_qwen4"], before["ctest_tests"]
        assert before["ctest_labels"] == {
            "core_math": ["cpu", "mt"],
            "l0_batch": ["l0", "sanitizer_kernel"],
            "models_qwen4": ["cpu"],
        }, before["ctest_labels"]
        assert before["exported_symbols"]["seppia_T"] == ["seppia::models::register_all()"]
        assert len(before["cuda_kernels"]) == 1

        after_split = copy.deepcopy(before)
        avx_fl = after_split["compile_flags"].pop("src/models/common/spill_moe_avx512.cpp")
        df_fl = after_split["compile_flags"].pop("src/models/common/dflash2.cpp")
        after_split["compile_flags"]["src/models/common/spill/avx512.cpp"] = avx_fl
        after_split["compile_flags"]["src/models/common/dflash2/load.cpp"] = df_fl
        after_split["compile_flags"]["src/models/common/dflash2/forward.cpp"] = df_fl
        after_split["ctest_tests"].append("models_new_unit")
        after_split_json = work / "after_split.json"
        after_split_json.write_text(json.dumps(after_split), encoding="utf-8")

        cmp_ok = _run_cli([
            "compare", "--before", str(before_json), "--after", str(after_split_json),
            "--rename-map", r"src\models\common\spill_moe_avx512.cpp=src\models\common\spill\avx512.cpp",
            "--rename-map", "src/models/common/dflash2.cpp=src/models/common/dflash2/load.cpp,src/models/common/dflash2/forward.cpp",
        ])
        assert cmp_ok.returncode == 0, f"expected PASS:\n{cmp_ok.stdout}\n{cmp_ok.stderr}"
        assert "(+1 new)" in cmp_ok.stdout, cmp_ok.stdout

        bad_simd = copy.deepcopy(after_split)
        bad_simd["compile_flags"]["src/models/common/spill/avx512.cpp"] = [
            f for f in avx_fl if f != "-mavx512f"
        ]
        bad_simd_json = work / "bad_simd.json"
        bad_simd_json.write_text(json.dumps(bad_simd), encoding="utf-8")
        cmp_simd = _run_cli([
            "compare", "--before", str(before_json), "--after", str(bad_simd_json),
            "--rename-map", "src/models/common/spill_moe_avx512.cpp=src/models/common/spill/avx512.cpp",
            "--rename-map", "src/models/common/dflash2.cpp=src/models/common/dflash2/load.cpp,src/models/common/dflash2/forward.cpp",
        ])
        assert cmp_simd.returncode == 1, cmp_simd.stdout
        assert "spill/avx512.cpp" in cmp_simd.stdout and "-mavx512f" in cmp_simd.stdout, cmp_simd.stdout

        bad_missing_k = copy.deepcopy(before)
        bad_missing_k["cuda_kernels"] = {}
        ok, rep = rp.compare_snapshots(before, bad_missing_k, {})
        assert not ok and any("missing kernel" in ln for ln in rep), rep

        reg_k = copy.deepcopy(before)
        kname = next(iter(reg_k["cuda_kernels"]))
        reg_k["cuda_kernels"][kname]["regs"] += 4
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=False)
        assert not ok and any("regs 40->44" in ln for ln in rep), rep
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=True)
        assert ok, rep
        reg_k["cuda_kernels"][kname]["stl"] = 2
        ok, rep = rp.compare_snapshots(before, reg_k, {}, allow_reg_delta=True)
        assert not ok and any("stl 0->2" in ln for ln in rep), rep

        bad_ctest = copy.deepcopy(before)
        bad_ctest["ctest_tests"] = ["core_math"]
        ok, rep = rp.compare_snapshots(before, bad_ctest, {})
        assert not ok and any("models_qwen4" in ln for ln in rep), rep

        bad_drop_mt = copy.deepcopy(before)
        bad_drop_mt["ctest_labels"]["core_math"] = ["cpu"]
        ok, rep = rp.compare_snapshots(before, bad_drop_mt, {})
        assert not ok and any("core_math" in ln and "mt" in ln for ln in rep), rep

        bad_drop_san = copy.deepcopy(before)
        bad_drop_san["ctest_labels"]["l0_batch"] = ["l0"]
        ok, rep = rp.compare_snapshots(before, bad_drop_san, {})
        assert not ok and any("l0_batch" in ln and "sanitizer_kernel" in ln for ln in rep), rep

        ok_extra_lbl = copy.deepcopy(before)
        ok_extra_lbl["ctest_labels"]["models_qwen4"] = ["cpu", "mt"]
        ok, rep = rp.compare_snapshots(before, ok_extra_lbl, {})
        assert ok, rep

        bad_mark = copy.deepcopy(before)
        bad_mark["source_markers"]["perf_note"] = 0
        bad_mark["source_markers"]["register_model"] = 0
        ok, rep = rp.compare_snapshots(before, bad_mark, {})
        assert not ok and any("perf_note" in ln for ln in rep) and any("register_model" in ln for ln in rep), rep

        bad_sym = copy.deepcopy(before)
        bad_sym["exported_symbols"]["seppia_T"] = []
        ok_nonstrict, _ = rp.compare_snapshots(before, bad_sym, {}, strict_symbols=False)
        ok_strict, rep_strict = rp.compare_snapshots(before, bad_sym, {}, strict_symbols=True)
        assert ok_nonstrict and not ok_strict and any("register_all" in ln for ln in rep_strict), rep_strict

        for field in ("compile_flags", "cuda_kernels", "ctest_tests", "ctest_labels", "source_markers"):
            dropped = copy.deepcopy(before)
            dropped[field] = None
            ok_d, rep_d = rp.compare_snapshots(before, dropped, {})
            assert not ok_d, f"{field}=None must fail: {rep_d}"
            omitted = copy.deepcopy(before)
            omitted.pop(field, None)
            ok_o, rep_o = rp.compare_snapshots(before, omitted, {})
            assert not ok_o, f"omitted {field} must fail: {rep_o}"

        dropped_sym = copy.deepcopy(before)
        dropped_sym["exported_symbols"] = None
        ok_ds_ns, _ = rp.compare_snapshots(before, dropped_sym, {}, strict_symbols=False)
        ok_ds_s, _ = rp.compare_snapshots(before, dropped_sym, {}, strict_symbols=True)
        assert ok_ds_ns and not ok_ds_s

        zero_before = {"source_markers": {"perf_note": 0, "nvtx": 0, "register_model": 0, "files_scanned": 5}}
        zero_after = {"source_markers": {"perf_note": 0, "nvtx": 0, "register_model": 0, "files_scanned": 0}}
        ok_z, rep_z = rp.compare_snapshots(zero_before, zero_after, {})
        assert not ok_z and any("scanned 0" in ln for ln in rep_z), rep_z

        ok_empty, rep_empty = rp.compare_snapshots({}, {}, {})
        assert not ok_empty and any("no checkable" in ln for ln in rep_empty), rep_empty


def test_test_and_prod_consolidation_modes() -> None:
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        good_matrix = work / "matrix_ok.json"
        good_matrix.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "PASS",
                    "missing_cells": 0,
                    "missing_binaries": [],
                    "invalid_entries": 0,
                    "total_entries": 12,
                }
            ),
            encoding="utf-8",
        )
        good_purge = work / "purge_ok.json"
        good_purge.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "killed_by_old": 25,
                    "killed_by_new": 27,
                    "uncovered_by_new": [],
                    "covered_branches_old": 400,
                    "covered_branches_new": 420,
                    "equiv_ok_before": 1,
                    "equiv_ok_after": 1,
                }
            ),
            encoding="utf-8",
        )
        bad_purge = work / "purge_bad.json"
        bad_purge.write_text(json.dumps({"status": "PASS", "killed_by_old": 0}), encoding="utf-8")

        before = {
            "compile_flags": {
                "src/models/qwen4/mtp/slots.cpp": ["-O3"],
                "src/models/qwen35/mtp/slots.cpp": ["-O3"],
                "src/engine/fake.cpp": ["-O3"],
                "tests/l0/old_clone.cpp": ["-O3", "-fno-fast-math", "-ffp-contract=off"],
                "tests/l0/surviving.cpp": ["-O3", "-fno-fast-math", "-ffp-contract=off"],
            },
            "ctest_tests": ["cpu_a", "cpu_b", "l0_old", "l0_surviving", "l0_life"],
            "ctest_labels": {
                "cpu_a": ["cpu", "mt"],
                "cpu_b": ["cpu"],
                "l0_old": ["l0", "sanitizer_kernel"],
                "l0_surviving": ["l0", "sanitizer_kernel"],
                "l0_life": ["l0", "sanitizer_lifecycle"],
            },
            "source_markers": {
                "perf_note": 4,
                "nvtx": 2,
                "register_model": 6,
                "files_scanned": 10,
                "perf_note_tags": ["mtp_batch_embed_host", "unpinned_host"],
            },
        }

        # 1. --allow-test-consolidation fails without receipts
        after_tc = copy.deepcopy(before)
        after_tc["compile_flags"].pop("tests/l0/old_clone.cpp")
        after_tc["ctest_tests"] = ["cpu_a", "l0_surviving", "l0_life"]
        after_tc["ctest_labels"] = {
            "cpu_a": ["cpu", "mt"],
            "l0_surviving": ["l0", "sanitizer_kernel"],
            "l0_life": ["l0", "sanitizer_lifecycle"],
        }
        ok, rep = rp.compare_snapshots(before, after_tc, {}, allow_test_consolidation=True)
        assert not ok and any("--matrix-receipt" in ln for ln in rep), rep

        # Fails with vacuous purge receipt
        ok, rep = rp.compare_snapshots(
            before, after_tc, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=bad_purge
        )
        assert not ok and any("invalid purge receipt" in ln for ln in rep), rep

        # Passes with both valid receipts
        ok, rep = rp.compare_snapshots(
            before, after_tc, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert ok, rep

        # Fails if conserved label class (sanitizer_lifecycle) is emptied
        emptied_lbl = copy.deepcopy(after_tc)
        emptied_lbl["ctest_labels"].pop("l0_life")
        ok, rep = rp.compare_snapshots(
            before, emptied_lbl, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert not ok and any("sanitizer_lifecycle" in ln for ln in rep), rep

        # Fails if surviving L0 test drops -fno-fast-math / -ffp-contract=off
        bad_fp = copy.deepcopy(after_tc)
        bad_fp["compile_flags"]["tests/l0/surviving.cpp"] = ["-O3"]
        ok, rep = rp.compare_snapshots(
            before, bad_fp, {}, allow_test_consolidation=True, matrix_receipt=good_matrix, purge_receipt=good_purge
        )
        assert not ok and any("-fno-fast-math" in ln for ln in rep), rep

        # 2. --allow-prod-consolidation with --deleted-tu, N:1 --rename-map, and unique perf_note_tags
        after_pc = copy.deepcopy(before)
        after_pc["compile_flags"].pop("src/engine/fake.cpp")
        after_pc["compile_flags"].pop("src/models/qwen4/mtp/slots.cpp")
        after_pc["compile_flags"].pop("src/models/qwen35/mtp/slots.cpp")
        after_pc["compile_flags"]["src/models/common/spec/mtp.cpp"] = ["-O3"]
        after_pc["source_markers"]["perf_note"] = 2
        after_pc["source_markers"]["perf_note_tags"] = ["mtp_batch_embed_host", "unpinned_host"]
        rmap = {
            "src/models/qwen4/mtp/slots.cpp": ["src/models/common/spec/mtp.cpp"],
            "src/models/qwen35/mtp/slots.cpp": ["src/models/common/spec/mtp.cpp"],
        }
        ok, rep = rp.compare_snapshots(
            before, after_pc, rmap, allow_prod_consolidation=True, deleted_tus={"src/engine/fake.cpp"}
        )
        assert ok, rep

        # Fails if a unique perf_note tag disappears
        drop_tag = copy.deepcopy(after_pc)
        drop_tag["source_markers"]["perf_note_tags"] = ["unpinned_host"]
        ok, rep = rp.compare_snapshots(
            before, drop_tag, rmap, allow_prod_consolidation=True, deleted_tus={"src/engine/fake.cpp"}
        )
        assert not ok and any("mtp_batch_embed_host" in ln for ln in rep), rep

        # Fails if register_model drops
        drop_reg = copy.deepcopy(after_pc)
        drop_reg["source_markers"]["register_model"] = 5
        ok, rep = rp.compare_snapshots(
            before, drop_reg, rmap, allow_prod_consolidation=True, deleted_tus={"src/engine/fake.cpp"}
        )
        assert not ok and any("register_model" in ln for ln in rep), rep


def main() -> int:
    test_windows_paths_and_flag_extraction()
    test_source_markers_ignore_comments_strings_and_include_guards()
    test_cuda_kernels_overloads_and_anon_ns_normalization()
    test_end_to_end_snapshot_and_compare_cases()
    test_test_and_prod_consolidation_modes()
    print("PASS test_check_refactor_parity (5/5 suites)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
