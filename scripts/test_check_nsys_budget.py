#!/usr/bin/env python3
"""Self-tests for scripts/check_nsys_budget.py; zero GPU or external trace files required."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_nsys_budget as cnb  # noqa: E402


def _make_nsys_db(
    path: Path,
    kernels: list[tuple[int, int, str, str, int]],
    runtimes: list[tuple[int, int, str]],
    memcpys: list[tuple[int, int, int, int, int]] | None = None,
    drivers: list[tuple[int, int, str]] | None = None,
    gpu_cc: tuple[int, int] | None = (8, 9),
    include_driver_table: bool = True,
) -> Path:
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER, graphId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, nameId INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device'), (2, 'CUDA_MEMCPY_KIND_DTOH', 'Device-to-Host'), (8, 'CUDA_MEMCPY_KIND_DTOD', 'Device-to-Device');
        INSERT INTO ENUM_CUDA_MEM_KIND VALUES (0, 'CUDA_MEMOPR_MEMORY_KIND_PAGEABLE', 'Pageable'), (1, 'CUDA_MEMOPR_MEMORY_KIND_PINNED', 'Pinned'), (2, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE', 'Device');
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER, srcKind INTEGER
        );
        """
    )
    if include_driver_table:
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start INTEGER, end INTEGER, nameId INTEGER)")
    if gpu_cc is not None:
        con.execute(
            "CREATE TABLE TARGET_INFO_GPU (id INTEGER, computeCapabilityMajor INTEGER, computeCapabilityMinor INTEGER)"
        )
        con.execute("INSERT INTO TARGET_INFO_GPU VALUES (0, ?, ?)", (gpu_cc[0], gpu_cc[1]))
    str_map: dict[str, int] = {}

    def sid(val: str) -> int:
        if val not in str_map:
            idx = len(str_map) + 1
            str_map[val] = idx
            con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (idx, val))
        return str_map[val]

    for s, e, sn, dn, gid in kernels:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
            (s, e, sid(sn), sid(dn), gid),
        )
    for s, e, api in runtimes:
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (s, e, sid(api)))
    for s, e, nbytes, ckind, skind in memcpys or []:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)",
            (s, e, nbytes, ckind, skind),
        )
    if include_driver_table:
        for s, e, api in drivers or []:
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (?, ?, ?)", (s, e, sid(api)))
    con.commit()
    con.close()
    return path


def _build_clean_trace(
    path: Path,
    *,
    rounds: int = 4,
    layers: int = 4,
    moe_up_us: int = 500,
    q4_topk_us: int = 120,
    dflash_bulk_us: int = 0,
    extra_decode_kernels: list[tuple[str, str, int, int]] | None = None,
    extra_decode_apis: list[tuple[str, int]] | None = None,
    extra_decode_memcpys: list[tuple[int, int, int]] | None = None,
    startup_runtimes: list[tuple[int, int, str]] | None = None,
    startup_drivers: list[tuple[int, int, str]] | None = None,
    gpu_cc: tuple[int, int] | None = (8, 9),
    include_driver_table: bool = True,
    include_init_prefill: bool = True,
) -> Path:
    kernels: list[tuple[int, int, str, str, int]] = []
    runtimes: list[tuple[int, int, str]] = list(startup_runtimes or [])
    drivers: list[tuple[int, int, str]] = list(startup_drivers or [])
    t = 1_000_000_000  # 1.0s

    # Warmup burst before a 300ms gap
    kernels.append((t, t + 100_000, "repack_s8tc_kernel", "seppia::kernels::dense::repack_s8tc_kernel", 0))
    runtimes.append((t, t + 50_000, "cudaGraphInstantiate_v12000"))
    t += 300_100_000  # >200ms warmup gap

    # Legitimate initial prompt prefill right before decode begins
    if include_init_prefill:
        for sn, dn in (
            ("prefill_chunk32_kernel", "seppia::kernels::gdn::prefill_chunk32_kernel"),
            ("wgemm_q8_kernel", "seppia::kernels::moe::wgemm_q8_kernel"),
            ("dequant_s8tc_bf16_kernel", "seppia::kernels::dense::dequant_s8tc_bf16_kernel"),
            ("Kernel2", "void cutlass::Kernel2<cutlass_80_bf16>()"),
        ):
            kernels.append((t, t + 500_000, sn, dn, 0))
            runtimes.append((t, t + 10_000, "cudaLaunchKernel_v7000"))
            t += 500_000

    # Clean graphed decode rounds
    for _ in range(rounds):
        runtimes.append((t, t + 50_000, "cudaGraphLaunch_v10000"))
        for _ in range(layers):
            for sn, dn, us in (
                ("moe_up_s8tc_persistent_kernel", "seppia::kernels::moe::moe_up_s8tc_persistent_kernel", moe_up_us),
                ("moe_down_s8tc_persistent_kernel", "seppia::kernels::moe::moe_down_s8tc_persistent_kernel", 250),
                ("conv1d_recurrent_deferred_norm_gated_128_tree_kernel", "seppia::kernels::gdn::conv1d_recurrent_deferred_norm_gated_128_tree_kernel", 200),
                ("s8tc_gemv_16r_sk_kernel", "seppia::kernels::dense::s8tc_gemv_16r_sk_kernel", 300),
                ("hc_post_combine_vec8_kernel", "seppia::models::qwen4::hc_post_combine_vec8_kernel", 80),
                ("gqa_decode_tc_coop_kernel", "seppia::kernels::attn::gqa_decode_tc_coop_kernel", 100),
            ):
                kernels.append((t, t + us * 1000, sn, dn, 1))
                t += us * 1000
        kernels.append((t, t + 150_000, "pruned_head_kernel", "seppia::kernels::head::pruned::pruned_head_kernel", 1))
        t += 150_000
        kernels.append((t, t + q4_topk_us * 1000, "q4_topk_kernel", "seppia::dflash2::kernels::q4_topk_kernel", 1))
        t += q4_topk_us * 1000
        if dflash_bulk_us > 0:
            kernels.append((t, t + dflash_bulk_us * 1000, "int4_g32_gemv_kernel", "seppia::dflash2::kernels::int4_g32_gemv_kernel", 1))
            t += dflash_bulk_us * 1000
        # Small 80us gap between rounds to test gap accounting
        t += 80_000

    for sn, dn, us, gid in extra_decode_kernels or []:
        kernels.append((t, t + us * 1000, sn, dn, gid))
        t += us * 1000
    for api, us in extra_decode_apis or []:
        runtimes.append((t - 500_000, t - 500_000 + us * 1000, api))

    memcpys: list[tuple[int, int, int, int, int]] = []
    for nbytes, ckind, skind in extra_decode_memcpys or []:
        memcpys.append((t - 400_000, t - 390_000, nbytes, ckind, skind))

    return _make_nsys_db(
        path,
        kernels,
        runtimes,
        memcpys,
        drivers=drivers,
        gpu_cc=gpu_cc,
        include_driver_table=include_driver_table,
    )


def test_clean_pass_with_warmup_and_initial_prefill_trimmed() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_clean_") as td:
        db = _build_clean_trace(Path(td) / "clean.sqlite", rounds=5, layers=4)
        rc = cnb.main(["--sqlite", str(db), "--layers", "4", "--expect-pruned-head", "--strict"])
        assert rc == 0, f"clean trace must pass --strict, got rc={rc}"
        rep = cnb.analyze_sqlite(db, layers=4, expect_pruned_head=True)
        assert rep["passed"]
        assert rep["rounds"] == 5.0
        assert rep["window"]["initial_prefill_trimmed_ms"] >= 2.0
        assert rep["categories"]["other"]["total_ms"] == 0.0
        assert rep["categories"]["moe_up"]["ms_per_round"] == 2.0
        assert rep["api"]["live_graph_inst"] == 0
        assert rep["idle_gaps_over_threshold"] >= 4


def test_forbidden_fallback_kernels() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_forbid_") as td:
        db = _build_clean_trace(
            Path(td) / "bad.sqlite",
            rounds=2,
            layers=4,
            extra_decode_kernels=[
                ("pad_bf16_n_kernel", "seppia::kernels::dense::pad_bf16_n_kernel", 100, 0),
                ("dequant_8bit_rows_kernel", "seppia::kernels::dense::dequant_8bit_rows_kernel", 100, 0),
                ("dequant_s8tc_bf16_kernel", "seppia::kernels::dense::dequant_s8tc_bf16_kernel", 100, 0),
                ("Kernel2", "void cutlass::Kernel2<cutlass_80_bf16>()", 100, 0),
                ("ampere_s16816gemm_bf16_64x64", "ampere_s16816gemm_bf16_64x64_tn", 100, 0),
                ("s8tc_q6k_argmax_stage1_kernel", "seppia::kernels::dense::s8tc_q6k_argmax_stage1_kernel", 200, 1),
                ("prefill_scan_wy_kernel", "seppia::kernels::gdn::prefill_scan_wy_kernel", 300, 0),
                ("wgemm_q8_kernel", "seppia::kernels::moe::wgemm_q8_kernel", 400, 0),
            ],
        )
        rep = cnb.analyze_sqlite(db, layers=4, gdn_layers=2, expect_pruned_head=True)
        gates = {v["gate"] for v in rep["violations"]}
        for expected in (
            "forbidden:pad_bf16_n",
            "forbidden:dequant_decode",
            "forbidden:cublaslt_decode",
            "forbidden:unpruned_head",
            "forbidden:decode_prefill_gdn",
            "forbidden:decode_prefill_moe",
            "decode_prefills",
        ):
            assert expected in gates, f"missing expected gate {expected} in {gates}"
        assert rep["decode_prefill_storms"] == 1

        # Without --expect-pruned-head, unpruned_head is not a violation
        rep_no_pruned = cnb.analyze_sqlite(db, layers=4, gdn_layers=2, expect_pruned_head=False)
        assert "forbidden:unpruned_head" not in {v["gate"] for v in rep_no_pruned["violations"]}

        # Custom --forbid-pattern and --allow-pattern
        clean_db = _build_clean_trace(Path(td) / "clean2.sqlite", rounds=2, layers=4)
        assert cnb.main(["--sqlite", str(clean_db), "--layers", "4", "--forbid-pattern", "q4_topk", "--strict"]) == 1
        assert (
            cnb.main(
                [
                    "--sqlite",
                    str(clean_db),
                    "--layers",
                    "4",
                    "--forbid-pattern",
                    "q4_topk",
                    "--allow-pattern",
                    "q4_topk",
                    "--strict",
                ]
            )
            == 0
        )


def test_live_graph_inst_device_sync_and_eager_storm() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_api_") as td:
        apis = [
            ("cudaGraphInstantiate_v12000", 2500),
            ("cudaDeviceSynchronize_v3020", 1200),
            ("cudaEventSynchronize_v3020", 5000),
        ] + [("cudaLaunchKernelExC_v11060", 10)] * 80
        db = _build_clean_trace(Path(td) / "api.sqlite", rounds=2, layers=4, extra_decode_apis=apis)
        rep = cnb.analyze_sqlite(db, layers=4, max_event_sync_ms=2.0, max_eager_per_round=25.0)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"live_graph_inst", "device_sync", "event_sync_ms", "eager_per_round"} <= gates, f"got {gates}"
        assert cnb.main(["--sqlite", str(db), "--layers", "4", "--strict"]) == 1


def test_baseline_save_and_regression_diff() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_base_") as td:
        base_db = _build_clean_trace(Path(td) / "base.sqlite", rounds=4, layers=4, moe_up_us=500)
        base_json = Path(td) / "baseline.json"
        rc_save = cnb.main(["--sqlite", str(base_db), "--layers", "4", "--save-baseline", str(base_json), "--strict"])
        assert rc_save == 0 and base_json.is_file()

        # Small +0.4% bump passes default 1.0% threshold
        ok_db = _build_clean_trace(Path(td) / "ok.sqlite", rounds=4, layers=4, moe_up_us=502)
        assert cnb.main(["--sqlite", str(ok_db), "--layers", "4", "--baseline", str(base_json)]) == 0

        # +2.0% moe_up bump fails default 1.0% threshold (even without --max-regress-pct or --strict)
        bump_2pct_db = _build_clean_trace(Path(td) / "bump2.sqlite", rounds=4, layers=4, moe_up_us=510)
        assert cnb.main(["--sqlite", str(bump_2pct_db), "--layers", "4", "--baseline", str(base_json)]) == 1

        # +10% moe_up bump fails default 1.0% threshold and populates baseline_diff regressions
        slow_db = _build_clean_trace(Path(td) / "slow.sqlite", rounds=4, layers=4, moe_up_us=550)
        out_json = Path(td) / "diff.json"
        rc_slow = cnb.main(
            [
                "--sqlite",
                str(slow_db),
                "--layers",
                "4",
                "--baseline",
                str(base_json),
                "--json",
                str(out_json),
            ]
        )
        assert rc_slow == 1
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["baseline_diff"]["max_regress_pct"] == 1.0
        reg_names = {r["name"] for r in data["baseline_diff"]["regressions"]}
        assert "moe_up" in reg_names and "TOTAL_GPU" in reg_names, f"expected moe_up+TOTAL_GPU regressions, got {reg_names}"


def test_middle_pct_and_error_handling() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_win_") as td:
        db = _build_clean_trace(Path(td) / "win.sqlite", rounds=6, layers=4)
        full = cnb.analyze_sqlite(db, layers=4, middle_pct=100.0)
        mid = cnb.analyze_sqlite(db, layers=4, middle_pct=50.0)
        assert mid["window"]["wall_ms"] < full["window"]["wall_ms"] * 0.6
        assert cnb.main(["--sqlite", str(Path(td) / "missing.sqlite")]) == 2


def test_mega_graph_break_pageable_h2d_and_cuda_alloc() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_fastpath_") as td:
        # Clean trace passes --expect-mega-graph with pinned H2D (srcKind=1) and 0 allocs
        clean_db = _build_clean_trace(
            Path(td) / "mega_clean.sqlite",
            rounds=4,
            layers=4,
            extra_decode_memcpys=[(256, 1, 1)],  # HtoD from Pinned (srcKind=1) -> OK
        )
        assert cnb.main(["--sqlite", str(clean_db), "--layers", "4", "--expect-mega-graph", "--strict"]) == 0

        # Broken trace: 2x graph launches/round (Mega-Graph split), pageable H2D (srcKind=0), cudaMalloc/cudaFree
        broken_db = _build_clean_trace(
            Path(td) / "mega_broken.sqlite",
            rounds=4,
            layers=4,
            extra_decode_apis=[
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaMalloc_v3020", 300),
                ("cudaFree_v3020", 200),
            ],
            extra_decode_memcpys=[(64, 1, 0), (128, 1, 0)],  # HtoD from Pageable (srcKind=0)
        )
        rep = cnb.analyze_sqlite(broken_db, layers=4, expect_mega_graph=True)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"mega_graph_break", "pageable_h2d", "cuda_alloc"} <= gates, f"got {gates}"
        assert rep["graphs_per_round"] == 2.0
        assert rep["api"]["pageable_h2d_count"] == 2
        assert rep["api"]["pageable_h2d_bytes"] == 192
        assert rep["api"]["cuda_alloc"] == 2
        assert cnb.main(["--sqlite", str(broken_db), "--layers", "4", "--expect-mega-graph", "--strict"]) == 1


def test_wave2a_kernel_classification() -> None:
    assert cnb.classify_kernel("q8_tc_gemm_bf16_kernel") == "dense"
    assert cnb.classify_kernel("small_gemm_q8_0_gated_mix_kernel") == "dense"
    assert cnb.classify_kernel("gqa_prefill_sparse_grouped_u8_i8tc_kernel") == "qsa_attn"
    assert cnb.classify_kernel("moe_up_shared_s8tc_kernel") == "moe_up"
    assert cnb.classify_kernel("moe_down_shared_s8tc_kernel") == "moe_down"
    assert cnb.classify_kernel("mtp_gather_slot_hc_kernel") == "dflash2"
    assert cnb.classify_kernel("mtp_sample_batch_step_tokens_kernel") == "dflash2"
    assert cnb.classify_kernel("q4_topk_kernel") == "dflash2"
    assert cnb.classify_kernel("q6k_topk_kernel") == "dflash2"


def test_startup_host_register_and_vmm_ioctl_storms() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_startup_") as td:
        tmp = Path(td)
        pre_t = 100_000_000
        hr_db = _build_clean_trace(
            tmp / "host_reg.sqlite",
            rounds=2,
            layers=4,
            startup_runtimes=[(pre_t, pre_t + 5_600_000_000, "cudaHostRegister_v4000")],
        )
        rep = cnb.analyze_sqlite(hr_db, layers=4, max_host_register_ms=1500.0)
        assert rep["startup"]["host_register_calls"] == 1
        assert rep["startup"]["host_register_ms"] >= 5599.0
        assert not rep["passed"]
        assert any(v["gate"] == "startup_host_register_ms" for v in rep["violations"])
        assert (
            cnb.main(["--sqlite", str(hr_db), "--layers", "4", "--max-host-register-ms", "1500", "--strict"])
            == 1
        )

        vmm_calls: list[tuple[int, int, str]] = []
        base_t = 200_000_000
        for i in range(23_226):
            t0 = base_t + i * 10
            vmm_calls.append((t0, t0 + 5, "cuMemCreate"))
            vmm_calls.append((t0 + 5, t0 + 7, "cuMemMap"))
            vmm_calls.append((t0 + 7, t0 + 9, "cuMemSetAccess"))
        vmm_db = _build_clean_trace(tmp / "vmm_storm.sqlite", rounds=2, layers=4, startup_drivers=vmm_calls)
        vrep = cnb.analyze_sqlite(vmm_db, layers=4, max_vmm_handles=500)
        assert vrep["startup"]["vmm_create_calls"] == 23_226
        assert vrep["startup"]["vmm_map_calls"] == 23_226
        assert vrep["startup"]["vmm_set_access_calls"] == 23_226
        assert any(v["gate"] == "startup_vmm_handles" for v in vrep["violations"])
        assert cnb.main(["--sqlite", str(vmm_db), "--layers", "4", "--max-vmm-handles", "500", "--strict"]) == 1

        no_drv_db = _build_clean_trace(tmp / "no_drv.sqlite", rounds=2, layers=4, include_driver_table=False)
        rep_soft = cnb.analyze_sqlite(no_drv_db, layers=4, strict_startup=False)
        assert rep_soft["passed"]
        assert not rep_soft["startup"]["has_driver_table"]
        assert rep_soft["startup"]["warnings"]
        assert cnb.main(["--sqlite", str(no_drv_db), "--layers", "4", "--strict"]) == 0
        assert cnb.main(["--sqlite", str(no_drv_db), "--layers", "4", "--strict-startup", "--strict"]) == 1


def test_arch_and_layer_mismatch_fail_closed_exit_2() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_arch_") as td:
        tmp = Path(td)
        db_89 = _build_clean_trace(tmp / "sm89.sqlite", rounds=3, layers=4, gpu_cc=(8, 9))
        db_86 = _build_clean_trace(tmp / "sm86.sqlite", rounds=3, layers=4, gpu_cc=(8, 6))
        base_89 = tmp / "base_sm89.json"
        assert cnb.main(["--sqlite", str(db_89), "--layers", "4", "--save-baseline", str(base_89), "--strict"]) == 0
        saved = json.loads(base_89.read_text(encoding="utf-8"))
        assert saved["gpu_arch"] == "sm_89"

        assert cnb.main(["--sqlite", str(db_86), "--layers", "4", "--baseline", str(base_89)]) == 2

        db_120 = _build_clean_trace(tmp / "sm120.sqlite", rounds=3, layers=4, gpu_cc=(12, 0))
        base_120a = tmp / "base_sm120a.json"
        assert (
            cnb.main(["--sqlite", str(db_120), "--layers", "4", "--arch", "sm_120a", "--save-baseline", str(base_120a)])
            == 0
        )
        assert cnb.main(["--sqlite", str(db_120), "--layers", "4", "--arch", "sm_120", "--baseline", str(base_120a)]) == 2

        assert cnb.main(["--sqlite", str(db_89), "--layers", "4", "--gdn-layers", "20", "--baseline", str(base_89)]) == 2


def test_per_kernel_regression_catches_diluted_q4_topk() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_kern_") as td:
        tmp = Path(td)
        base_db = _build_clean_trace(
            tmp / "base.sqlite", rounds=4, layers=4, q4_topk_us=150, dflash_bulk_us=3000
        )
        reg_db = _build_clean_trace(
            tmp / "reg.sqlite", rounds=4, layers=4, q4_topk_us=210, dflash_bulk_us=3000
        )
        base_json = tmp / "base.json"
        out_json = tmp / "diff.json"
        assert cnb.main(["--sqlite", str(base_db), "--layers", "4", "--save-baseline", str(base_json)]) == 0
        rc = cnb.main(
            [
                "--sqlite",
                str(reg_db),
                "--layers",
                "4",
                "--baseline",
                str(base_json),
                "--max-regress-pct",
                "3.0",
                "--json",
                str(out_json),
            ]
        )
        assert rc == 1, f"diluted +40% q4_topk regression must fail, got rc={rc}"
        out_data = json.loads(out_json.read_text(encoding="utf-8"))
        diff = out_data["baseline_diff"]
        cat_status = {r["name"]: r["status"] for r in diff["rows"]}
        assert cat_status["dflash2"] == "OK", f"expected dflash2 category to be diluted OK, got {cat_status}"
        reg_names = {r["name"] for r in diff["regressions"]}
        assert "kernel:q4_topk_kernel" in reg_names, f"expected kernel:q4_topk_kernel regression, got {reg_names}"
        report_txt = cnb.format_report(out_data, diff)
        assert "kernel:q4_topk_kernel" in report_txt


def _build_nvtx_sync_db(
    path: Path,
    *,
    nvtx_schema: str,
    nvtx_events: list[tuple[int, int, str, int]],
    sync_events: list[tuple[int, int, str, int]],
) -> Path:
    db = _build_clean_trace(path, rounds=2, layers=4)
    con = sqlite3.connect(str(db))
    con.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_RUNTIME ADD COLUMN globalTid INTEGER")
    con.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid = 1001")

    max_sid = int(con.execute("SELECT COALESCE(MAX(id), 0) FROM StringIds").fetchone()[0])
    str_map: dict[str, int] = {
        str(val): int(idx) for idx, val in con.execute("SELECT id, value FROM StringIds")
    }

    def sid(val: str) -> int:
        nonlocal max_sid
        if val not in str_map:
            max_sid += 1
            str_map[val] = max_sid
            con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (max_sid, val))
        return str_map[val]

    if nvtx_schema == "text":
        con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, globalTid INTEGER)")
        for s, e, lbl, tid in nvtx_events:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", (s, e, lbl, tid))
    elif nvtx_schema == "textId":
        con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, textId INTEGER, globalTid INTEGER)")
        for s, e, lbl, tid in nvtx_events:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", (s, e, sid(lbl), tid))
    elif nvtx_schema == "both":
        con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, globalTid INTEGER)")
        for idx, (s, e, lbl, tid) in enumerate(nvtx_events):
            if idx % 2 == 0:
                con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL, ?)", (s, e, lbl, tid))
            else:
                con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?, ?)", (s, e, sid(lbl), tid))

    for s, e, api, tid in sync_events:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, nameId, globalTid) VALUES (?, ?, ?, ?)",
            (s, e, sid(api), tid),
        )
    con.commit()
    con.close()
    return db


def test_forbid_nvtx_sync_dual_schema_tid_isolation_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_nvtx_") as td:
        tmp = Path(td)
        base_t = 1_310_000_000

        no_nvtx = _build_clean_trace(tmp / "no_nvtx.sqlite", rounds=2, layers=4)
        rep_missing = cnb.analyze_sqlite(no_nvtx, layers=4, forbid_nvtx_sync=[r"^stage_ple_tree_async$"])
        assert not rep_missing["passed"]
        assert any(v["gate"] == "nvtx_events_table_missing" for v in rep_missing["violations"])
        assert cnb.main(["--sqlite", str(no_nvtx), "--layers", "4", "--forbid-ple-sync"]) == 1

        for schema in ("text", "textId", "both"):
            clean_db = _build_nvtx_sync_db(
                tmp / f"clean_{schema}.sqlite",
                nvtx_schema=schema,
                nvtx_events=[
                    (base_t, base_t + 50_000, "stage_ple_tree_async", 1001),
                    (base_t + 100_000, base_t + 150_000, "stage_ple_tree_async", 1001),
                    (base_t + 200_000, base_t + 260_000, "draft_tree_async", 1001),
                ],
                sync_events=[
                    (base_t + 10_000, base_t + 20_000, "cudaEventSynchronize_v3020", 2002),
                    (base_t + 60_000, base_t + 70_000, "cudaEventSynchronize_v3020", 1001),
                ],
            )
            rep_ok = cnb.analyze_sqlite(
                clean_db,
                layers=4,
                forbid_nvtx_sync=[r"^stage_ple_tree_async$", r"^draft_tree_async$"],
            )
            assert rep_ok["passed"], f"schema={schema} expected PASS, got {rep_ok['violations']}"
            assert len(rep_ok["nvtx_sync_checks"]) == 2
            assert rep_ok["nvtx_sync_checks"][0]["matched_ranges"] == 2
            assert rep_ok["nvtx_sync_checks"][0]["sync_count"] == 0
            assert (
                cnb.main([
                    "--sqlite", str(clean_db), "--layers", "4",
                    "--forbid-ple-sync",
                    "--forbid-nvtx-sync", r"^draft_tree_async$",
                    "--strict",
                ])
                == 0
            )

            rep_zero = cnb.analyze_sqlite(clean_db, layers=4, forbid_nvtx_sync=[r"^nonexistent_nvtx_range$"])
            assert not rep_zero["passed"]
            assert any(v["gate"] == "nvtx_sync_no_ranges" for v in rep_zero["violations"])
            assert (
                cnb.main([
                    "--sqlite", str(clean_db), "--layers", "4",
                    "--forbid-nvtx-sync", r"^nonexistent_nvtx_range$",
                ])
                == 1
            )

            bad_db = _build_nvtx_sync_db(
                tmp / f"bad_{schema}.sqlite",
                nvtx_schema=schema,
                nvtx_events=[
                    (base_t, base_t + 50_000, "stage_ple_tree_async", 1001),
                    (base_t + 200_000, base_t + 260_000, "draft_tree_async", 1001),
                ],
                sync_events=[
                    (base_t + 10_000, base_t + 20_000, "cudaEventSynchronize_v3020", 1001),
                ],
            )
            rep_bad = cnb.analyze_sqlite(
                bad_db,
                layers=4,
                forbid_nvtx_sync=[r"^stage_ple_tree_async$", r"^draft_tree_async$"],
            )
            assert not rep_bad["passed"]
            assert any(v["gate"] == "nvtx_forbidden_sync" for v in rep_bad["violations"])
            assert rep_bad["nvtx_sync_checks"][0]["sync_count"] == 1
            assert rep_bad["nvtx_sync_checks"][1]["sync_count"] == 0
            assert cnb.main(["--sqlite", str(bad_db), "--layers", "4", "--forbid-ple-sync"]) == 1

            bad_second = _build_nvtx_sync_db(
                tmp / f"bad2_{schema}.sqlite",
                nvtx_schema=schema,
                nvtx_events=[
                    (base_t, base_t + 50_000, "stage_ple_tree_async", 1001),
                    (base_t + 200_000, base_t + 260_000, "draft_tree_async", 1001),
                ],
                sync_events=[
                    (base_t + 210_000, base_t + 220_000, "cudaStreamSynchronize_v3020", 1001),
                ],
            )
            assert (
                cnb.main([
                    "--sqlite", str(bad_second), "--layers", "4",
                    "--forbid-nvtx-sync", r"^stage_ple_tree_async$",
                    "--forbid-nvtx-sync", r"^draft_tree_async$",
                ])
                == 1
            )


def test_default_nvtx_sync_vmm_sync_per_remap_and_live_graph_inst_on_admit() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_m5a_gates_") as td:
        tmp = Path(td)
        base_t = 1_310_000_000

        default_nvtx_ok = _build_nvtx_sync_db(
            tmp / "default_nvtx_ok.sqlite",
            nvtx_schema="both",
            nvtx_events=[
                (base_t, base_t + 30_000, "stage_ple_tree_async", 1001),
                (base_t + 40_000, base_t + 70_000, "decode_step", 1001),
                (base_t + 80_000, base_t + 110_000, "verify_step", 1001),
            ],
            sync_events=[
                (base_t + 10_000, base_t + 20_000, "cudaStreamSynchronize_v3020", 9999),
            ],
        )
        assert cnb.main(["--sqlite", str(default_nvtx_ok), "--layers", "4", "--forbid-nvtx-sync", "--strict"]) == 0

        default_nvtx_bad = _build_nvtx_sync_db(
            tmp / "default_nvtx_bad.sqlite",
            nvtx_schema="text",
            nvtx_events=[
                (base_t, base_t + 30_000, "decode_step", 1001),
            ],
            sync_events=[
                (base_t + 10_000, base_t + 20_000, "cudaStreamSynchronize_v3020", 1001),
            ],
        )
        assert cnb.main(["--sqlite", str(default_nvtx_bad), "--layers", "4", "--forbid-nvtx-sync"]) == 1

        # --max-vmm-sync-per-remap via NVTX ranges
        vmm_nvtx_ok = _build_nvtx_sync_db(
            tmp / "vmm_nvtx_ok.sqlite",
            nvtx_schema="text",
            nvtx_events=[
                (base_t, base_t + 50_000, "vmm_remap", 1001),
                (base_t + 100_000, base_t + 150_000, "kv_grow", 1001),
            ],
            sync_events=[
                (base_t + 5_000, base_t + 10_000, "cudaStreamSynchronize_v3020", 1001),
                (base_t + 105_000, base_t + 110_000, "cudaDeviceSynchronize_v3020", 1001),
            ],
        )
        assert cnb.main(["--sqlite", str(vmm_nvtx_ok), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 0

        vmm_nvtx_bad = _build_nvtx_sync_db(
            tmp / "vmm_nvtx_bad.sqlite",
            nvtx_schema="text",
            nvtx_events=[(base_t, base_t + 50_000, "vmm_remap", 1001)],
            sync_events=[
                (base_t + 5_000, base_t + 10_000, "cudaStreamSynchronize_v3020", 1001),
                (base_t + 15_000, base_t + 20_000, "cudaEventSynchronize_v3020", 1001),
                (base_t + 25_000, base_t + 30_000, "cudaDeviceSynchronize_v3020", 1001),
            ],
        )
        rep_vmm_bad = cnb.analyze_sqlite(vmm_nvtx_bad, layers=4, max_vmm_sync_per_remap=2.0)
        assert not rep_vmm_bad["passed"]
        assert any(v["gate"] == "vmm_sync_per_remap" for v in rep_vmm_bad["violations"])
        assert cnb.main(["--sqlite", str(vmm_nvtx_bad), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 1

        # --max-vmm-sync-per-remap via driver cuMemUnmap fallback + fail-closed on missing driver table
        vmm_drv_bad = _build_clean_trace(
            tmp / "vmm_drv_bad.sqlite",
            rounds=2,
            layers=4,
            extra_decode_apis=[
                ("cudaStreamSynchronize_v3020", 10),
                ("cudaStreamSynchronize_v3020", 10),
                ("cudaDeviceSynchronize_v3020", 10),
            ],
        )
        con = sqlite3.connect(str(vmm_drv_bad))
        max_sid = int(con.execute("SELECT MAX(id) FROM StringIds").fetchone()[0]) + 1
        con.execute("INSERT INTO StringIds VALUES (?, 'cuMemUnmap')", (max_sid,))
        w_start = int(con.execute("SELECT MAX(start) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]) - 200_000
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (?, ?, ?)", (w_start, w_start + 5_000, max_sid))
        con.commit()
        con.close()
        assert cnb.main(["--sqlite", str(vmm_drv_bad), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 1

        no_drv = _build_clean_trace(tmp / "vmm_no_drv.sqlite", rounds=2, layers=4, include_driver_table=False)
        rep_no_drv = cnb.analyze_sqlite(no_drv, layers=4, max_vmm_sync_per_remap=2.0)
        assert any(v["gate"] == "vmm_sync_driver_table_missing" for v in rep_no_drv["violations"])
        assert cnb.main(["--sqlite", str(no_drv), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 1

        # --forbid-live-graph-inst-on-admit: warmup OK, admit-window or decode inst RED
        clean_admit = _build_clean_trace(tmp / "clean_admit.sqlite", rounds=2, layers=4)
        assert cnb.main(["--sqlite", str(clean_admit), "--layers", "4", "--forbid-live-graph-inst-on-admit", "--strict"]) == 0

        bad_admit = _build_clean_trace(tmp / "bad_admit.sqlite", rounds=2, layers=4)
        con = sqlite3.connect(str(bad_admit))
        inst_sid = int(con.execute("SELECT id FROM StringIds WHERE value='cudaGraphInstantiate_v12000'").fetchone()[0])
        # Inject cudaGraphInstantiate during initial prefill/admit (after 300ms warmup gap, before decode)
        admit_t = 1_300_200_000
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (admit_t, admit_t + 50_000, inst_sid))
        con.commit()
        con.close()
        rep_bad_admit = cnb.analyze_sqlite(bad_admit, layers=4, forbid_live_graph_inst_on_admit=True)
        assert not rep_bad_admit["passed"]
        assert any(v["gate"] == "live_graph_inst_on_admit" for v in rep_bad_admit["violations"])
        assert cnb.main(["--sqlite", str(bad_admit), "--layers", "4", "--forbid-live-graph-inst-on-admit"]) == 1


def test_driver_sync_in_nvtx_zero_remap_fail_closed_and_admit_union_report() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_m5a_bug9_") as td:
        tmp = Path(td)
        base_t = 1_310_000_000

        # BUG 9a: cuStreamSynchronize / cuCtxSynchronize in CUPTI_ACTIVITY_KIND_DRIVER inside forbidden NVTX range
        for drv_api in ("cuStreamSynchronize", "cuCtxSynchronize"):
            drv_db = _build_nvtx_sync_db(
                tmp / f"drv_{drv_api}.sqlite",
                nvtx_schema="text",
                nvtx_events=[(base_t, base_t + 50_000, "decode_step", 1001)],
                sync_events=[],
            )
            con = sqlite3.connect(str(drv_db))
            con.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_DRIVER ADD COLUMN globalTid INTEGER")
            max_sid = int(con.execute("SELECT MAX(id) FROM StringIds").fetchone()[0]) + 1
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (max_sid, drv_api))
            # Different globalTid must NOT trigger false positive
            con.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER (start, end, nameId, globalTid) VALUES (?, ?, ?, ?)",
                (base_t + 5_000, base_t + 10_000, max_sid, 2002),
            )
            con.commit()
            con.close()
            rep_other_tid = cnb.analyze_sqlite(drv_db, layers=4, forbid_nvtx_sync=[r"^decode_step$"])
            assert rep_other_tid["passed"], f"other globalTid should pass: {rep_other_tid['violations']}"

            con = sqlite3.connect(str(drv_db))
            con.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER (start, end, nameId, globalTid) VALUES (?, ?, ?, ?)",
                (base_t + 15_000, base_t + 20_000, max_sid, 1001),
            )
            con.commit()
            con.close()
            rep_same_tid = cnb.analyze_sqlite(drv_db, layers=4, forbid_nvtx_sync=[r"^decode_step$"])
            assert not rep_same_tid["passed"], f"expected {drv_api} inside NVTX range to fail"
            assert any(v["gate"] == "nvtx_forbidden_sync" for v in rep_same_tid["violations"])
            assert drv_api in rep_same_tid["nvtx_sync_checks"][0]["sync_apis"]
            assert cnb.main(["--sqlite", str(drv_db), "--layers", "4", "--forbid-nvtx-sync", r"^decode_step$"]) == 1

        # BUG 9b: --max-vmm-sync-per-remap with 0 remap calls must fail closed (both sync_count=1 and sync_count=0)
        zero_remap_with_sync = _build_clean_trace(
            tmp / "zero_remap_sync.sqlite",
            rounds=2,
            layers=4,
            extra_decode_apis=[("cudaStreamSynchronize_v3020", 10)],
        )
        rep_zr_sync = cnb.analyze_sqlite(zero_remap_with_sync, layers=4, max_vmm_sync_per_remap=2.0)
        assert not rep_zr_sync["passed"]
        assert any(v["gate"] == "vmm_sync_no_remaps" for v in rep_zr_sync["violations"])
        assert rep_zr_sync["vmm_sync_check"]["remap_count"] == 0
        assert rep_zr_sync["vmm_sync_check"]["sync_count"] >= 1
        assert rep_zr_sync["vmm_sync_check"]["sync_per_remap"] is None
        assert cnb.main(["--sqlite", str(zero_remap_with_sync), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 1

        zero_remap_zero_sync = _build_clean_trace(tmp / "zero_remap_nosync.sqlite", rounds=2, layers=4)
        rep_zr_zero = cnb.analyze_sqlite(zero_remap_zero_sync, layers=4, max_vmm_sync_per_remap=2.0)
        assert not rep_zr_zero["passed"]
        assert any(v["gate"] == "vmm_sync_no_remaps" for v in rep_zr_zero["violations"])
        assert cnb.main(["--sqlite", str(zero_remap_zero_sync), "--layers", "4", "--max-vmm-sync-per-remap", "2"]) == 1

        # CUT 6: Set union for live_graph_inst_on_admit (1 in window + 1 distinct in NVTX outside window == 2)
        union_db = _build_nvtx_sync_db(
            tmp / "admit_union.sqlite",
            nvtx_schema="text",
            nvtx_events=[(500_000_000, 500_100_000, "prefill_admit", 1001)],
            sync_events=[],
        )
        con = sqlite3.connect(str(union_db))
        inst_sid = int(con.execute("SELECT id FROM StringIds WHERE value='cudaGraphInstantiate_v12000'").fetchone()[0])
        # Event 1: outside burst window, inside NVTX admit range
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, nameId, globalTid) VALUES (?, ?, ?, ?)",
            (500_010_000, 500_020_000, inst_sid, 1001),
        )
        # Event 2: inside admit/decode burst window, outside NVTX admit range
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME (start, end, nameId, globalTid) VALUES (?, ?, ?, ?)",
            (1_300_200_000, 1_300_250_000, inst_sid, 1001),
        )
        con.commit()
        con.close()
        rep_union = cnb.analyze_sqlite(
            union_db,
            layers=4,
            max_vmm_sync_per_remap=2.0,
            forbid_live_graph_inst_on_admit=True,
        )
        chk = rep_union["admit_graph_inst_check"]
        assert chk["window_inst_count"] == 1
        assert chk["nvtx_admit_inst_count"] == 1
        assert chk["inst_count"] == 2, f"expected set union count 2, got {chk}"

        report_txt = cnb.format_report(rep_union)
        assert "VMM Sync Check:" in report_txt
        assert "Admit Graph Inst Check:" in report_txt
        assert "inst=2 (window=1, nvtx_admit=1" in report_txt


def test_fail_closed_missing_cupti_tables_and_dropped_driver_table() -> None:
    with tempfile.TemporaryDirectory(prefix="seppia_nsys_tables_") as td:
        base_db = _build_clean_trace(Path(td) / "base.sqlite", layers=4)
        base_rep = cnb.analyze_sqlite(base_db, layers=4)
        assert base_rep["passed"], base_rep["violations"]

        # Drop CUPTI_ACTIVITY_KIND_RUNTIME -> must fail closed.
        no_rt_db = Path(td) / "no_rt.sqlite"
        _build_clean_trace(no_rt_db, layers=4)
        con = sqlite3.connect(str(no_rt_db))
        con.execute("DROP TABLE CUPTI_ACTIVITY_KIND_RUNTIME")
        con.commit()
        con.close()
        rep_no_rt = cnb.analyze_sqlite(no_rt_db, layers=4)
        assert not rep_no_rt["passed"]
        assert any(v["gate"] == "runtime_table_missing" for v in rep_no_rt["violations"]), rep_no_rt["violations"]

        # Drop CUPTI_ACTIVITY_KIND_MEMCPY -> must fail closed when max_pageable_h2d >= 0.
        no_mc_db = Path(td) / "no_mc.sqlite"
        _build_clean_trace(no_mc_db, layers=4)
        con = sqlite3.connect(str(no_mc_db))
        con.execute("DROP TABLE CUPTI_ACTIVITY_KIND_MEMCPY")
        con.commit()
        con.close()
        rep_no_mc = cnb.analyze_sqlite(no_mc_db, layers=4)
        assert not rep_no_mc["passed"]
        assert any(v["gate"] == "memcpy_table_missing" for v in rep_no_mc["violations"]), rep_no_mc["violations"]

        # Baseline had has_driver_table=True, current drops it -> compare_baseline must fail closed.
        no_drv_db = _build_clean_trace(Path(td) / "no_drv.sqlite", layers=4, include_driver_table=False)
        cur_no_drv = cnb.analyze_sqlite(no_drv_db, layers=4)
        diff = cnb.compare_baseline(cur_no_drv, base_rep)
        assert not diff["passed"], diff
        assert any(r["name"] == "startup:driver_table_missing" for r in diff["regressions"]), diff["regressions"]


def test_engine_prepare_nvtx_excludes_short_gap_warmup() -> None:
    with tempfile.TemporaryDirectory(prefix="seppia_nsys_prepare_") as td:
        db = Path(td) / "short_gap.sqlite"
        kernels: list[tuple[int, int, str, str, int]] = []
        runtimes: list[tuple[int, int, str]] = []
        t = 1_000_000_000
        prepare_start = t
        for _ in range(12):
            runtimes.append((t, t + 50_000, "cudaGraphInstantiate_v12000"))
            kernels.append((t, t + 100_000, "wgemm_q8_kernel", "seppia::kernels::moe::wgemm_q8_kernel", 0))
            kernels.append((t + 100_000, t + 200_000, "moe_up_s8tc_persistent_kernel", "seppia::kernels::moe::moe_up_s8tc_persistent_kernel", 1))
            t += 250_000
        prepare_end = t

        # Only 50 ms gap (< 200 ms default warmup_gap_ms) before decode starts.
        t = prepare_end + 50_000_000
        decode_start = t
        for _ in range(3):
            runtimes.append((t, t + 40_000, "cudaGraphLaunch_v10000"))
            for _ in range(4):
                kernels.append((t, t + 200_000, "moe_up_s8tc_persistent_kernel", "seppia::kernels::moe::moe_up_s8tc_persistent_kernel", 1))
                t += 200_000
                kernels.append((t, t + 100_000, "moe_down_s8tc_persistent_kernel", "seppia::kernels::moe::moe_down_s8tc_persistent_kernel", 1))
                t += 100_000
            kernels.append((t, t + 100_000, "pruned_head_kernel", "seppia::kernels::head::pruned::pruned_head_kernel", 1))
            t += 100_000

        _make_nsys_db(db, kernels, runtimes)
        con = sqlite3.connect(str(db))
        con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, globalTid INTEGER)")
        con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?)", (prepare_start, prepare_end, "engine_prepare", 1))
        con.commit()
        con.close()

        rep = cnb.analyze_sqlite(db, layers=4, expect_pruned_head=True)
        assert rep["passed"], f"engine_prepare NVTX anchor must exclude startup burst: {rep['violations']}"
        assert rep["window"]["window_start_ns"] >= decode_start
        assert rep["api"]["live_graph_inst"] == 0
        assert rep["rounds"] == 3.0


def test_multifamily_classification_rounds_and_blackwell_fallbacks() -> None:
    # 1. Multi-family kernel classification (Muse-Glimmer, NemoChonk, Inkling-2, DeepSeek, MTP)
    assert cnb.classify_kernel("swa_ring_write_one_kernel") == "swa_attn"
    assert cnb.classify_kernel("ring_gather_kernel") == "swa_attn"
    assert cnb.classify_kernel("rel_logits_kernel") == "swa_attn"
    assert cnb.classify_kernel("post_norm_add_pre_norm_bf16_kernel") == "hc_norm"
    assert cnb.classify_kernel("gdp_decode_kernel") == "gdp"
    assert cnb.classify_kernel("gdp_mamba2_norm_gate_kernel") == "gdp"
    assert cnb.classify_kernel("mla_decode_kernel", "seppia::kernels::attn::mla_decode_kernel") == "mla_attn"
    assert cnb.classify_kernel("sparse_indexer_kernel", "seppia::kernels::attn::sparse_indexer_kernel") == "mla_attn"
    assert cnb.classify_kernel("markov_decode_kernel") == "dspark"
    assert cnb.classify_kernel("tree_greedy_accept_kernel") == "dspark"
    assert cnb.classify_kernel("gemv_int4_g64_kernel") == "dspark"
    assert cnb.classify_kernel("fuse_engram_gate_kernel") == "hc_norm"
    assert cnb.classify_kernel("dequant_engram_mxfp4_kernel") == "hc_norm"
    assert cnb.classify_kernel("mhc_post_expand_kernel") == "hc_norm"
    assert cnb.classify_kernel("imrope_neox_bf16_kernel") == "hc_norm"
    assert cnb.classify_kernel("vit_attn_tc_hd96_bf16_f32accum_kernel") == "vision"
    assert cnb.classify_kernel("nvfp4_gemv_kernel") == "dense"
    assert cnb.classify_kernel("mxfp4_gemm_kernel") == "dense"
    assert cnb.classify_kernel("exl3_gemv_kernel") == "dense"
    assert cnb.classify_kernel("wgemm_nvfp4_120a_kernel") == "moe_up"
    assert cnb.classify_kernel("wgemm_fp8_kernel") == "moe_up"
    assert cnb.classify_kernel("mtp_draft_step_kernel") == "dflash2"

    with tempfile.TemporaryDirectory(prefix="nsys_multi_") as td:
        tmp = Path(td)

        # 2. Dense Muse-Glimmer trace (0 moe_up, 52 layers, no --layers passed):
        #    rounds auto-derived from cudaGraphLaunch, 0ms in "other".
        mg_kernels: list[tuple[int, int, str, str, int]] = []
        mg_runtimes: list[tuple[int, int, str]] = []
        t = 1_000_000_000
        for _ in range(3):
            mg_runtimes.append((t, t + 20_000, "cudaGraphLaunch_v12000"))
            for _ in range(4):
                for sn, dn, us in (
                    ("swa_ring_write_one_kernel", "seppia::models::muse_glimmer::swa_ring_write_one_kernel", 80),
                    ("gqa_decode_paged_kernel", "seppia::kernels::attn::gqa_decode_paged_kernel", 120),
                    ("post_norm_add_pre_norm_bf16_kernel", "seppia::models::muse_glimmer::post_norm_add_pre_norm_bf16_kernel", 40),
                    ("fp8_gemv_kernel", "seppia::kernels::dense::fp8_gemv_kernel", 300),
                ):
                    mg_kernels.append((t, t + us * 1000, sn, dn, 1))
                    t += us * 1000
            mg_kernels.append((t, t + 100_000, "pruned_head_kernel", "seppia::kernels::head::pruned_head_kernel", 1))
            t += 150_000
        mg_db = _make_nsys_db(tmp / "muse_glimmer.sqlite", mg_kernels, mg_runtimes, gpu_cc=(12, 0))
        rep_mg = cnb.analyze_sqlite(mg_db)
        assert rep_mg["passed"], rep_mg["violations"]
        assert rep_mg["rounds"] == 3.0 and rep_mg["rounds_source"] == "cuda_graph_launch"
        assert rep_mg["categories"]["other"]["total_ms"] == 0.0
        assert rep_mg["categories"]["swa_attn"]["total_ms"] > 0.0
        assert rep_mg["categories"]["dense"]["total_ms"] > 0.0
        assert rep_mg["categories"]["hc_norm"]["total_ms"] > 0.0

        # 3. NemoChonk GDP + 52-layer MoE trace WITHOUT --layers: must NOT divide by Qwen4 40!
        nc_kernels: list[tuple[int, int, str, str, int]] = []
        nc_runtimes: list[tuple[int, int, str]] = []
        t = 1_000_000_000
        for _ in range(2):
            nc_runtimes.append((t, t + 20_000, "cudaGraphLaunch_v12000"))
            for _ in range(52):
                nc_kernels.append((t, t + 100_000, "moe_up_s8tc_kernel", "seppia::kernels::moe::moe_up_s8tc_kernel", 1))
                t += 100_000
                nc_kernels.append((t, t + 80_000, "moe_down_s8tc_kernel", "seppia::kernels::moe::moe_down_s8tc_kernel", 1))
                t += 80_000
                nc_kernels.append((t, t + 60_000, "gdp_decode_kernel", "seppia::models::nemochonk::gdp_decode_kernel", 1))
                t += 60_000
            t += 100_000
        nc_db = _make_nsys_db(tmp / "nemochonk.sqlite", nc_kernels, nc_runtimes, gpu_cc=(8, 9))
        rep_nc_auto = cnb.analyze_sqlite(nc_db)
        assert rep_nc_auto["passed"], rep_nc_auto["violations"]
        assert rep_nc_auto["rounds"] == 2.0 and rep_nc_auto["rounds_source"] == "cuda_graph_launch"
        assert rep_nc_auto["categories"]["gdp"]["total_ms"] > 0.0
        assert rep_nc_auto["categories"]["other"]["total_ms"] == 0.0

        # --plan-json resolves total_layers=52 cleanly
        plan_p = tmp / "plan.json"
        plan_p.write_text(json.dumps({"total_layers": 52, "is_feasible": True}), encoding="utf-8")
        rep_nc_plan = cnb.analyze_sqlite(nc_db, plan_json=plan_p)
        assert rep_nc_plan["passed"] and rep_nc_plan["layers"] == 52 and rep_nc_plan["rounds"] == 2.0
        assert rep_nc_plan["rounds_source"] == "moe_up_per_layer"
        assert cnb.main(["--sqlite", str(nc_db), "--plan-json", str(plan_p), "--strict"]) == 0

        # NVTX decode_step / verify_step takes priority over graph launch / layer division
        con = sqlite3.connect(str(nc_db))
        con.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, globalTid INTEGER)")
        con.execute("INSERT INTO NVTX_EVENTS VALUES (1000000000, 1005000000, 'decode_step', 1)")
        con.execute("INSERT INTO NVTX_EVENTS VALUES (1005000000, 1010000000, 'verify_step', 1)")
        con.execute("INSERT INTO NVTX_EVENTS VALUES (1010000000, 1015000000, 'decode_step', 1)")
        con.commit()
        con.close()
        rep_nvtx_rnd = cnb.analyze_sqlite(nc_db)
        assert rep_nvtx_rnd["rounds"] == 3.0 and rep_nvtx_rnd["rounds_source"] == "nvtx_step"

        # 4. Broadened cublaslt_decode catches Ada sm89, Blackwell sm120, CUTLASS 3.x, nvjet fallbacks
        for label, sn, dn in (
            ("sm89_gemm", "sm89_xmma_gemm_bf16_bf16", "sm89_xmma_gemm_bf16_bf16_tn"),
            ("ada_gemm", "ada_bf16_s16816gemm_64x64", "ada_bf16_s16816gemm_64x64_tn"),
            ("sm120_gemm", "sm120_xmma_gemm_f8_bf16", "sm120_xmma_gemm_f8_bf16_tn"),
            ("cutlass3x", "cutlass3x_sm120_tensorop_gemm", "void cutlass::device_kernel<cutlass3x_sm120_tensorop_gemm>()"),
            ("nvjet", "nvjet_sm120_tst_128x64_gemm", "nvjet_sm120_tst_128x64_gemm"),
        ):
            fb_db = _build_clean_trace(
                tmp / f"fb_{label}.sqlite",
                rounds=2,
                layers=4,
                extra_decode_kernels=[(sn, dn, 100, 1)],
            )
            rep_fb = cnb.analyze_sqlite(fb_db, layers=4)
            gates = {v["gate"] for v in rep_fb["violations"]}
            assert "forbidden:cublaslt_decode" in gates, f"{label} escaped cublaslt_decode: {gates}"


def main() -> int:
    test_clean_pass_with_warmup_and_initial_prefill_trimmed()
    test_forbidden_fallback_kernels()
    test_live_graph_inst_device_sync_and_eager_storm()
    test_baseline_save_and_regression_diff()
    test_middle_pct_and_error_handling()
    test_mega_graph_break_pageable_h2d_and_cuda_alloc()
    test_wave2a_kernel_classification()
    test_startup_host_register_and_vmm_ioctl_storms()
    test_arch_and_layer_mismatch_fail_closed_exit_2()
    test_per_kernel_regression_catches_diluted_q4_topk()
    test_forbid_nvtx_sync_dual_schema_tid_isolation_and_fail_closed()
    test_default_nvtx_sync_vmm_sync_per_remap_and_live_graph_inst_on_admit()
    test_driver_sync_in_nvtx_zero_remap_fail_closed_and_admit_union_report()
    test_fail_closed_missing_cupti_tables_and_dropped_driver_table()
    test_engine_prepare_nvtx_excludes_short_gap_warmup()
    test_multifamily_classification_rounds_and_blackwell_fallbacks()
    print("PASS test_check_nsys_budget (16/16)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
