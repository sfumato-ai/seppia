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

        # Small +1% bump passes 3.0% threshold
        ok_db = _build_clean_trace(Path(td) / "ok.sqlite", rounds=4, layers=4, moe_up_us=505)
        assert cnb.main(["--sqlite", str(ok_db), "--layers", "4", "--baseline", str(base_json), "--max-regress-pct", "3.0"]) == 0

        # +10% moe_up bump fails 3.0% threshold even without --strict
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
                "--max-regress-pct",
                "3.0",
                "--json",
                str(out_json),
            ]
        )
        assert rc_slow == 1
        data = json.loads(out_json.read_text(encoding="utf-8"))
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
        # 5,600 ms cudaHostRegister occurring BEFORE KERNEL.MIN(start) = 1_000_000_000 ns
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

        # 23,226 cuMemCreate / cuMemMap / cuMemSetAccess calls during [trace_t0, decode_w0)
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

        # Missing CUPTI_ACTIVITY_KIND_DRIVER fails closed under --strict-startup, passes gracefully when off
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

        # sm_86 compared against sm_89 baseline MUST fail closed with exit 2
        assert cnb.main(["--sqlite", str(db_86), "--layers", "4", "--baseline", str(base_89)]) == 2

        # sm_120 vs sm_120a distinguished cleanly via --arch override -> exit 2
        db_120 = _build_clean_trace(tmp / "sm120.sqlite", rounds=3, layers=4, gpu_cc=(12, 0))
        base_120a = tmp / "base_sm120a.json"
        assert (
            cnb.main(["--sqlite", str(db_120), "--layers", "4", "--arch", "sm_120a", "--save-baseline", str(base_120a)])
            == 0
        )
        assert cnb.main(["--sqlite", str(db_120), "--layers", "4", "--arch", "sm_120", "--baseline", str(base_120a)]) == 2

        # layers / gdn_layers mismatch -> exit 2
        assert cnb.main(["--sqlite", str(db_89), "--layers", "4", "--gdn-layers", "20", "--baseline", str(base_89)]) == 2


def test_per_kernel_regression_catches_diluted_q4_topk() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_kern_") as td:
        tmp = Path(td)
        # dflash2 category is dominated by int4_g32_gemv (3.0ms), while q4_topk is 0.15ms.
        # A +40% regression on q4_topk (+0.06ms) is only +1.9% of dflash2 (< 3% category bar!),
        # so ONLY per-kernel hot_kernels diff catches it.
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
        diff = json.loads(out_json.read_text(encoding="utf-8"))["baseline_diff"]
        cat_status = {r["name"]: r["status"] for r in diff["rows"]}
        assert cat_status["dflash2"] == "OK", f"expected dflash2 category to be diluted OK, got {cat_status}"
        reg_names = {r["name"] for r in diff["regressions"]}
        assert "kernel:q4_topk_kernel" in reg_names, f"expected kernel:q4_topk_kernel regression, got {reg_names}"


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
    print("PASS test_check_nsys_budget (10/10)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
