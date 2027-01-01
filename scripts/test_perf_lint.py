#!/usr/bin/env python3
"""Self-tests for scripts/perf_lint.py; no compiler, CUDA toolkit, or GPU required."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint  # noqa: E402


def write_case(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_note_shadowing_scans_unmasked_strings() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_note_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/qwen4/forward.cpp",
            "\n".join(
                [
                    'perf::state().note("decode_graph", "OFF(fallback)");',
                    'perf::state().note("l2_hints", "disabled");',
                    'perf::state().note("moe_mma", "off");',
                    'perf::state().note("mega_graph", "off");',
                    'perf::state().note("l2_persist", "off");',
                    'perf::state().note("spill_mode", "gpu");',
                    'perf::state().note("spill_hit", "50%");',
                    'perf::state().note("cpu_misses", "1");',
                    'perf::state().note("promotions", "1");',
                    'perf::state().note("m_cross", "128");',
                    'perf::state().note("decode_graph_error", "cudaErrorStreamCaptureUnsupported");',
                    '// perf::state().note("decode_graph", "comment_ignored");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        shadow = [f for f in findings if f.rule == "note-shadowing-perf-field"]
        assert [f.line for f in shadow] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], (
            f"expected lines [1..10], got {shadow}"
        )


def test_raw_seppia_perf_log() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_raw_") as td:
        root = Path(td)
        bad_model = write_case(
            root,
            "src/models/qwen4/qwen4.cpp",
            "\n".join(
                [
                    'log::info("[seppia:perf] manual=1");',
                    'log::warn("[seppia:perf:warn] manual");',
                    '// log::info("[seppia:perf] comment_ignored");',
                    'log::info("qwen4: normal_info_ok");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad_model, root=root)
        raw = [f for f in findings if f.rule == "raw-seppia-perf-log"]
        assert [f.line for f in raw] == [1, 2], f"expected lines [1, 2], got {raw}"

        ok_core = write_case(
            root,
            "src/core/perf.cpp",
            'log::warn("[seppia:perf:warn] " + warns);\n',
        )
        core_raw = [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "raw-seppia-perf-log"]
        assert not core_raw, f"core/perf.cpp must be allowed to emit [seppia:perf], got {core_raw}"


def test_comment_and_string_masking_bypasses_fixed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_mask_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/sample.cpp",
            "\n".join(
                [
                    'log::info("https://example.com"); cudaDeviceSynchronize();',
                    "/* inline comment */ cudaDeviceSynchronize();",
                    "/* multiline",
                    "   cudaDeviceSynchronize();",
                    "*/ cudaDeviceSynchronize();",
                    'log::info("cudaDeviceSynchronize()");',
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "device-sync"]
        assert [f.line for f in hits] == [1, 2, 5], f"expected lines [1, 2, 5], got {hits}"


def test_hot_sync_memcpy_and_memset() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_memcpy_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/hot.cpp",
            "\n".join(
                [
                    "CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));",
                    "CUDA_CHECK(cudaMemset(dst, 0, n));",
                    "CUDA_CHECK(cudaMemcpy2D(dst, dp, src, sp, w, h, cudaMemcpyDeviceToHost));",
                    "CUDA_CHECK(cudaMemset2D(dst, dp, 0, w, h));",
                    "CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));",
                    "CUDA_CHECK(cudaMemsetAsync(dst, 0, n, stream));",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "hot-path-sync-alloc"]
        assert [f.line for f in hits] == [1, 2, 3, 4], f"expected lines [1, 2, 3, 4], got {hits}"


def test_unchecked_cuda_and_null_host_func() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_err_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/engine/example.cpp",
            "\n".join(
                [
                    "void f(cudaStream_t s, cudaEvent_t ev, cudaGraphExec_t exec, cudaGraph_t g) {",
                    "  cudaEventRecord(ev, s);",
                    "  if (true) cudaStreamWaitEvent(s, ev, 0);",
                    "  (void)cudaGraphLaunch(exec, s);",
                    "  static_cast<void>(cublasLtMatmul(a, b, c));",
                    "  cudaGraphInstantiate(&exec, g, 0);",
                    "  cudaLaunchHostFunc(nullptr, fn, arg);",
                    "  CUDA_CHECK(cudaLaunchHostFunc(0, fn, arg));",
                    "  CUDA_CHECK(",
                    "      cudaEventRecord(ev, s));",
                    "  kernels::blas::check(",
                    "      cublasLtMatmul(a, b, c));",
                    "  const cudaError_t err =",
                    "      cudaGraphInstantiate(&exec, g, 0);",
                    "  if (",
                    "      cudaEventRecord(ev, s) != cudaSuccess) { (void)cudaGetLastError(); }",
                    "  cudaEventDestroy(ev);",
                    "  (void)cudaGetLastError();",
                    "  CUDA_CHECK(cudaLaunchHostFunc(s, fn, arg));",
                    "  return cublasLtMatmul(a, b, c);",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(case, root=root)
        unchecked = [f for f in findings if f.rule == "unchecked-cuda-error"]
        null_stream = [f for f in findings if f.rule == "default-stream-host-func"]
        assert [f.line for f in unchecked] == [2, 3, 4, 5, 6, 7], f"expected unchecked [2..7], got {unchecked}"
        assert [f.line for f in null_stream] == [7, 8], f"expected null_stream [7, 8], got {null_stream}"


def test_sticky_pin_narrow_io_and_opt_data() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_rules_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/checks.cpp",
            "\n".join(
                [
                    "void f(void* dst, std::size_t n) {",
                    "  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return; }",
                    "  if (cudaGetDevice(&dev) != cudaSuccess) return;",
                    "  cudaHostAlloc(&dst, n, 0);",
                    "  auto a = cuda::try_pin(n);",
                    "  auto b = cuda::try_pin(n, 0);",
                    "  cuda::PinnedHost c(n);",
                    "  cuda::PinnedHost d(n, cuda::k_default_pin_headroom_bytes);",
                    '  FILE* fp = std::fopen("x", "wb");',
                    "  std::memcpy(dst, opt->data(), n);",
                    "  if (guarded) std::memcpy(dst, guarded->data(), n);",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(case, root=root)
        by_rule: dict[str, list[int]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("sticky-cuda-error") == [3], f"sticky-cuda-error: {by_rule}"
        assert by_rule.get("raw-host-pin") == [4], f"raw-host-pin: {by_rule}"
        assert by_rule.get("zero-headroom-pin") == [6, 7], f"zero-headroom-pin: {by_rule}"
        assert by_rule.get("win32-narrow-fopen-or-rename") == [9], f"win32-narrow: {by_rule}"
        assert by_rule.get("unguarded-optional-data") == [10], f"unguarded-optional-data: {by_rule}"


def test_family_kernel_dir() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_family_k_") as td:
        root = Path(td)
        ok_cases = (
            "src/models/common/dflash2_kernels.cu",
            "src/models/common/vision_kernels.cuh",
            "src/models/qwen4/kernels/ops.cu",
            "src/models/qwen4/kernels/vision/vision.cu",
        )
        for rel in ok_cases:
            p = write_case(root, rel, "__global__ void k() {}\n")
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "family-kernel-dir"]
            assert not hits, f"{rel} should pass family-kernel-dir, got {hits}"

        bad_cases = (
            "src/models/qwen4/kernels.cu",
            "src/models/qwen4/sub/foo.cu",
            "src/models/deepseek/helper.cuh",
        )
        for rel in bad_cases:
            p = write_case(root, rel, "__global__ void k() {}\n")
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "family-kernel-dir"]
            assert len(hits) == 1, f"{rel} must fail family-kernel-dir, got {hits}"


def test_engine_loop_and_is_kernel_coverage() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_loop_") as td:
        root = Path(td)
        loop_body = "void f(cudaStream_t s, std::size_t n) {\n  cudaStreamSynchronize(s);\n  cuda::PinnedHost p(n);\n}\n"
        for rel in ("src/engine/loop_decode.cpp", "src/engine/loop_tier.cpp", "src/engine/loop/decode.cpp"):
            p = write_case(root, rel, loop_body)
            rules = {f.rule for f in perf_lint.scan_file(p, root=root)}
            assert "hot-path-sync-alloc" in rules, f"{rel} must hit HOT_DIRS, got {rules}"
            assert "unbounded-pin" in rules, f"{rel} must hit PIN_DIRS, got {rules}"

        loopback = write_case(root, "src/engine/loopback.cpp", loop_body)
        lb_rules = {f.rule for f in perf_lint.scan_file(loopback, root=root)}
        assert "hot-path-sync-alloc" not in lb_rules, f"loopback.cpp must not match loop prefix, got {lb_rules}"
        assert "unbounded-pin" not in lb_rules, f"loopback.cpp must not match PIN_DIRS, got {lb_rules}"

        dflash = write_case(root, "src/models/common/dflash2_kernels.cu", "__device__ int g_mailbox[64];\n")
        dflash_rules = {f.rule for f in perf_lint.scan_file(dflash, root=root)}
        assert "static-device-mailbox" in dflash_rules, f"dflash2_kernels.cu must hit is_kernel, got {dflash_rules}"

        nested = write_case(
            root,
            "src/kernels/attn/gqa/decode.cu",
            (
                '#include "nn/ctx.h"\n'
                "__device__ int g_box[64];\n"
                "__global__ void bad_k() {}\n"
                "void launch(cudaStream_t s) { launch_pdl(bad_k, 1, 1, 0, true, s); }\n"
            ),
        )
        nested_findings, _ = perf_lint.scan_tree(root)
        nested_rules = {f.rule for f in nested_findings if f.file == "src/kernels/attn/gqa/decode.cu"}
        assert "layer-include-leak" in nested_rules, f"nested kernel must hit layer-include-leak, got {nested_rules}"
        assert "static-device-mailbox" in nested_rules, f"nested kernel must hit static-device-mailbox, got {nested_rules}"
        assert "pdl-missing-wait" in nested_rules, f"nested kernel must hit pdl-missing-wait, got {nested_rules}"


def test_perf_lint_pdl_noncoherent_ldg() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_pdl_ldg_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/moe/bad_pdl.cu",
            "\n".join(
                [
                    "__device__ int bad_helper(const int* p) { return __ldg(p); }",
                    "__device__ int good_helper(const int* p) { return pdl_load_gpu_relaxed_i32(p); }",
                    "__global__ void bad_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = __ldg(wl);",
                    "  float b = load_ro_f32(wts);",
                    "  int c = bad_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void good_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = pdl_load_gpu_relaxed_i32(wl);",
                    "  float b = pdl_load_gpu_relaxed_f32(wts);",
                    "  int c = good_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void non_pdl_kernel(const int* p) { (void)__ldg(p); }",
                    "void run(cudaStream_t s, bool en, const int* wl, const float* wts, const float* wf) {",
                    "  pdl_launch(bad_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(good_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(non_pdl_kernel, dim3(1), dim3(32), 0, s, false, wl);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        pdl_ldg = [f for f in findings if f.rule == "pdl-noncoherent-ldg"]
        assert sorted(f.line for f in pdl_ldg) == [1, 5, 6], f"expected lines [1, 5, 6], got {pdl_ldg}"


def test_cuda_coherence_and_tok_gather_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_hazards_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/dense/hazards.cu",
            "\n".join(
                [
                    "__global__ void bad_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    "}",
                    "__global__ void good_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");',
                    "}",
                    "__global__ void bad_splitk(uint32_t* split_done, uint32_t* done_ctas, int bx) {",
                    "  atomicAdd(split_done + bx, 1u);",
                    "  atomicAdd(done_ctas, 1u);",
                    "}",
                    "__global__ void good_splitk(uint32_t* split_done, int bx) {",
                    "  (void)splitk_arrive_last_u32(split_done, bx, 4);",
                    "}",
                    "__global__ void bad_embed(const int64_t* tokens, const float* table, float* out) {",
                    "  const int64_t tok = tokens[blockIdx.x];",
                    "  const float* row = table + static_cast<std::size_t>(tok) * 64;",
                    "  out[blockIdx.x] = row[threadIdx.x];",
                    "}",
                    "__global__ void good_embed(const int64_t* tokens, const float* table, int vocab, float* out) {",
                    "  const int64_t tok = tokens[blockIdx.x];",
                    "  if (static_cast<uint64_t>(tok) >= static_cast<uint64_t>(vocab)) return;",
                    "  const float* row = table + static_cast<std::size_t>(tok) * 64;",
                    "  out[blockIdx.x] = row[threadIdx.x];",
                    "}",
                    "__global__ void good_seq_pos(const float* embed, int tokens, float* out) {",
                    "  const int tok = static_cast<int>(blockIdx.x);",
                    "  if (tok >= tokens) return;",
                    "  const float* src = embed + static_cast<std::size_t>(tok) * 64;",
                    "  out[tok] = src[threadIdx.x];",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("cluster-relaxed-after-dsmem") == [4], f"cluster: {by_rule}"
        assert by_rule.get("splitk-relaxed-done") == [12, 13], f"splitk: {by_rule}"
        assert by_rule.get("unguarded-tok-gather") == [20], f"tok-gather: {by_rule}"


def test_model_fastpath_contract_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_fastpath_") as td:
        root = Path(td)
        # 1. host-embed-skip-trymap: bad (try_pin + embed_on_host without try_map) vs good (tries try_map first)
        write_case(
            root,
            "src/models/badfam/load.cpp",
            "\n".join(
                [
                    "void load_bad(Weights* w, std::size_t n) {",
                    "  if (w->embed_on_host) {",
                    "    if (auto pin = cuda::try_pin(n)) { w->embed_pinned = std::move(*pin); }",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/load.cpp",
            "\n".join(
                [
                    "void load_good(Weights* w, std::size_t n) {",
                    "  if (auto mapped = cuda::try_map(n)) {",
                    "    w->embed_on_host = false;",
                    "  } else if (auto pin = cuda::try_pin(n)) {",
                    "    w->embed_on_host = true;",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )

        write_case(
            root,
            "src/models/common/stage.h",
            "template <class W> void upload_host_embedding(W& w) {\n"
            "  auto pin = cuda::try_pin(n); w.embed_pinned = std::move(*pin);\n"
            "  auto late = cuda::try_map(n);\n"
            "}\n"
            "void unguarded(Weights& w) {\n"
            "  auto pin = cuda::try_pin(n); w.embed_on_host = true;\n"
            "}\n"
            "void guarded(Weights& w) {\n"
            "  if (auto map = cuda::try_map(n)) return;\n"
            "  auto pin = cuda::try_pin(n); w.embed_on_host = true;\n"
            "}\n",
        )
        write_case(
            root,
            "src/models/goodfam/load_shared.cpp",
            "void load_shared(Weights& w) {\n"
            "  if (on_host) model::upload_host_embedding(w); else w.embed_on_host = false;\n"
            "  auto ple = cuda::try_pin(bytes);\n"
            "}\n"
            "void load_experts() { auto pin = cuda::try_pin(n); }\n",
        )

        # 2 & 3. hot-stack-h2d and hot-device-buffer-alloc (bad hot functions vs good setup/pinned/noted paths)
        write_case(
            root,
            "src/models/badfam/forward.cpp",
            "\n".join(
                [
                    "void BadRuntime::init_pool(std::size_t n, cudaStream_t s) {",
                    "  state_->buf = cuda::DeviceBuffer(n);",
                    "  std::vector<int32_t> init_v(4);",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, init_v.data(), 16, cudaMemcpyHostToDevice, s));",
                    "}",
                    "void BadRuntime::prefill(int32_t tok, const SlotInput& si, cudaStream_t s) {",
                    "  cuda::DeviceBuffer tmp(1024);",
                    "  std::array<int32_t, 4> host_toks{};",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_toks.data(), 16, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &tok, 4, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &si.new_page_id, 4, cudaMemcpyHostToDevice, s));",
                    "  StepInDev &in = stage_deferred_in();",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &in.tree_spec, 64, cudaMemcpyHostToDevice, s));",
                    "  perf::state().note(\"pageable_h2d\", \"explicit fallback\");",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_toks.data(), 16, cudaMemcpyHostToDevice, s));",
                    "}",
                    "void BadRuntime::decode_comment_bypass(int32_t tok, cudaStream_t s) {",
                    "  // pageable_h2d comment must NOT suppress hot-stack-h2d",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &tok, 4, cudaMemcpyHostToDevice, s));",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/forward.cpp",
            "\n".join(
                [
                    "void GoodRuntime::decode_staged(cudaStream_t s) {",
                    "  StepInDev &in = stage_deferred_in();",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &in.tree_spec, 64, cudaMemcpyHostToDevice, s));",
                    "}",
                ]
            )
            + "\n",
        )

        # 4. dead-l2-persist-member + paged-runtime-missing-copy-kv-pages
        write_case(
            root,
            "src/models/badfam/internal.h",
            "\n".join(
                [
                    "struct State {",
                    "  cuda::L2PersistPartition l2_persist_partition;",
                    "};",
                    "class BadRuntime : public Model {",
                    "  void set_slot_pages(int32_t slot_id, std::span<const int32_t> pages) override;",
                    "};",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/internal.h",
            "\n".join(
                [
                    "struct State {",
                    "  cuda::L2PersistPartition l2_persist_partition;",
                    "};",
                    "class GoodRuntime : public Model {",
                    "  void set_slot_pages(int32_t slot_id, std::span<const int32_t> pages) override;",
                    "  void copy_kv_pages(std::span<const int32_t> dst, std::span<const int32_t> src) override;",
                    "};",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/goodfam.cpp",
            "\n".join(
                [
                    "void GoodRuntime::init_l2(std::size_t n, cudaStream_t s) {",
                    "  state_->l2_persist_partition = cuda::L2PersistPartition(n);",
                    "  (void)cuda::apply_l2_access_window(s, spec);",
                    "}",
                ]
            )
            + "\n",
        )

        # 5. silent-graph-disable (including comment-bypass resistance & use_mega = false)
        write_case(
            root,
            "src/models/badfam/batch.cpp",
            "\n".join(
                [
                    "void BadRuntime::run_step_eager(int m) {",
                    "  graphs_enabled_ = false;",
                    "}",
                    "void BadRuntime::step_batch(int slot_id) {",
                    "  // perf::state().note(\"graph_bypass\", \"commented out must not silence\");",
                    "  if (slot_id > 0) graphs_enabled_ = false;",
                    "  use_mega = false;",
                    "}",
                    "BatchSpec BadRuntime::batch_spec() const {",
                    "  return BatchSpec{.supports_device_drafts = false};",
                    "}",
                    "void BadRuntime::step_with_note(int slot_id) {",
                    "  if (slot_id > 0) {",
                    '    perf::state().note("graph_bypass", "multislot");',
                    "    graphs_enabled_ = false;",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )

        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))

        assert by_rule.get("host-embed-skip-trymap") == [
            ("src/models/badfam/load.cpp", 3),
            ("src/models/common/stage.h", 2),
            ("src/models/common/stage.h", 6),
        ], by_rule
        assert by_rule.get("hot-device-buffer-alloc") == [("src/models/badfam/forward.cpp", 7)], by_rule
        assert by_rule.get("hot-stack-h2d") == [
            ("src/models/badfam/forward.cpp", 9),
            ("src/models/badfam/forward.cpp", 10),
            ("src/models/badfam/forward.cpp", 11),
            ("src/models/badfam/forward.cpp", 19),
        ], by_rule
        assert by_rule.get("dead-l2-persist-member") == [("src/models/badfam/internal.h", 2)], by_rule
        assert by_rule.get("paged-runtime-missing-copy-kv-pages") == [("src/models/badfam/internal.h", 5)], by_rule
        assert by_rule.get("silent-graph-disable") == [
            ("src/models/badfam/batch.cpp", 6),
            ("src/models/badfam/batch.cpp", 7),
            ("src/models/badfam/batch.cpp", 10),
        ], by_rule
        assert not [f for f in findings if f.file.startswith("src/models/goodfam/")], findings


def test_sys_mapped_host_coherence_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_sys_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/kernels/moe/bad_ring.cu",
            "\n".join(
                [
                    "__device__ uint32_t load_acq(const uint32_t* p) {",
                    '    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;',
                    "}",
                    "__device__ void store_rel(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__global__ void ring_publish(Args a, int tid) {",
                    "    a.dev_scratch[tid] = tid;",
                    "    *a.seq_dev = 1u;",
                    "    a.ids_host_dev[tid] = tid;",
                    "    float* dst = a.x_host_dev + tid;",
                    "    dst[0] = 1.0f;",
                    "    a.ctrl->meta = 42u;",
                    "    *a.ctrl = 7u;",
                    "    __threadfence_system();",
                    "    store_rel(&a.ctrl->ticket, 1u);",
                    "}",
                    "__global__ void ring_consume(Args a, int tid) {",
                    "    while (load_acq(&a.ctrl->done) == 0u) {}",
                    "    float x = __ldcv(a.out_host_dev + tid);",
                    "    float y = __ldg(a.out_host_dev + tid + 1);",
                    "    a.out_gpu[tid] = x + y;",
                    "}",
                ]
            )
            + "\n",
        )
        bad_hits, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in bad_hits:
            if f.file == "src/kernels/moe/bad_ring.cu":
                by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("sys-release-plain-store") == [10, 12, 13, 14], by_rule
        assert by_rule.get("sys-acquire-weak-load") == [20, 21], by_rule

        bad.unlink()
        good = write_case(
            root,
            "src/kernels/moe/good_ring.cu",
            "\n".join(
                [
                    "__device__ uint32_t load_acq(const uint32_t* p) {",
                    '    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;',
                    "}",
                    "__device__ void store_rel(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__device__ void store_sys_f32(float* p, float v) {",
                    '    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v));',
                    "}",
                    "__device__ void store_sys_u32(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__device__ float load_sys_f32(const float* p) {",
                    '    float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;',
                    "}",
                    "__global__ void ring_publish(Args a, int tid) {",
                    "    a.dev_scratch[tid] = tid;",
                    "    float* dst = a.x_host_dev + tid;",
                    "    store_sys_f32(dst, 1.0f);",
                    "    store_sys_u32(&a.ctrl->meta, 42u);",
                    "    __threadfence_system();",
                    "    store_rel(&a.ctrl->ticket, 1u);",
                    "}",
                    "__global__ void ring_consume(Args a, int tid) {",
                    "    while (load_acq(&a.ctrl->done) == 0u) {}",
                    "    float x = load_sys_f32(a.out_host_dev + tid);",
                    "    a.out_gpu[tid] = x;",
                    "}",
                ]
            )
            + "\n",
        )
        good_hits, _ = perf_lint.scan_tree(root)
        assert not good_hits, f"clean .sys ring should pass with 0 violations, got {good_hits}"


def test_model_leak_muse_and_shared_layers() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_leak_") as td:
        root = Path(td)
        for rel in (
            "src/kernels/norm/bad.cu", "src/nn/bad.cpp", "src/text/bad.cpp", "src/models/common/bad.cpp",
            "src/lora/bad.cpp", "src/weights/bad.cpp", "src/core/bad.cpp", "src/cuda/bad.cpp",
            "src/mem/bad.cpp", "src/tier/bad.cpp", "src/spec/bad.cpp", "src/moe/bad.cpp",
            "src/vision/bad.cpp", "src/engine/bad.cpp", "src/serve/bad.cpp", "include/seppia/bad.h",
        ):
            p = write_case(
                root,
                rel,
                "\n".join(
                    [
                        "bool f(int x) {",
                        "  if (is_muse_arch(x)) return true;",
                        "  if (museum_count > 0) return false;",
                        "  return muse_scale > 0;",
                        "}",
                    ]
                )
                + "\n",
            )
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "model-leak-identifier"]
            assert [f.line for f in hits] == [2, 4], f"{rel} expected [2, 4], got {hits}"
            assert all("in None" not in f.message for f in hits), hits

        for rel in ("src/models/common/registry.cpp", "src/models/common/model.h"):
            p = write_case(root, rel, "enum class ArchFamily { qwen4, muse, nemochonk };\n")
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "model-leak-identifier"]
            assert not hits, f"{rel} must be exempt from model-leak-identifier, got {hits}"

        legacy_ok = write_case(
            root,
            "src/lora/stack_parse.cpp",
            "void parse(const ModelConfig& cfg = ModelConfig::inkling2_mini());\n",
        )
        assert not [f for f in perf_lint.scan_file(legacy_ok, root=root) if f.rule == "model-leak-identifier"]

        legacy_grown = write_case(
            root,
            "src/lora/stack_parse.cpp",
            "\n".join(
                [
                    "void parse(const ModelConfig& cfg = ModelConfig::inkling2_mini());",
                    "void parse2(const ModelConfig& cfg = ModelConfig::qwen4_default());",
                ]
            )
            + "\n",
        )
        grown_hits = [f for f in perf_lint.scan_file(legacy_grown, root=root) if f.rule == "model-leak-identifier"]
        assert [f.line for f in grown_hits] == [2], f"expected grown hit on line 2, got {grown_hits}"

        legacy_clean = write_case(root, "src/lora/stack_parse.cpp", "void parse(const ModelConfig& cfg);\n")
        assert legacy_clean.is_file()
        stale_hits, _ = perf_lint.scan_tree(root, check_stale_allowlists=True)
        stale_files = {f.file for f in stale_hits if f.rule == "stale-model-leak-allowlist"}
        assert "src/lora/stack_parse.cpp" in stale_files, (
            f"expected stale allowlist for cleaned stack_parse.cpp, got {stale_files}"
        )
        legacy_clean.unlink()
        missing_hits, _ = perf_lint.scan_tree(root, check_stale_allowlists=True)
        missing_files = {f.file for f in missing_hits if f.rule == "stale-model-leak-allowlist"}
        assert "src/lora/stack_parse.cpp" in missing_files, (
            f"expected stale allowlist for missing stack_parse.cpp, got {missing_files}"
        )


def test_model_subdir_hot_paths() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_subdir_hot_") as td:
        root = Path(td)
        hot_body = "\n".join(
            [
                "void step(int32_t tok, cudaStream_t s) {",
                "  cuda::DeviceBuffer tmp(1024);",
                "  CUDA_CHECK(cudaMemcpyAsync(dst, &tok, 4, cudaMemcpyHostToDevice, s));",
                "}",
            ]
        ) + "\n"
        for rel in (
            "src/models/badfam/mtp/forward.cpp",
            "src/models/badfam/mtp/slots.cpp",
            "src/models/badfam/dspark/forward.cpp",
            "src/models/badfam/dspark/slots.cpp",
        ):
            p = write_case(root, rel, hot_body)
            rules = {f.rule for f in perf_lint.scan_file(p, root=root)}
            assert "hot-device-buffer-alloc" in rules and "hot-stack-h2d" in rules, (
                f"{rel} must be scanned as hot path, got {rules}"
            )
        for rel in (
            "src/models/badfam/mtp/load.cpp",
            "src/models/badfam/dspark/load.cpp",
        ):
            p = write_case(root, rel, hot_body)
            rules = {f.rule for f in perf_lint.scan_file(p, root=root)}
            assert "hot-device-buffer-alloc" not in rules and "hot-stack-h2d" not in rules, (
                f"{rel} must be excluded from hot-path checks, got {rules}"
            )


def test_dispatch_monotonicity_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_dispatch_") as td:
        root = Path(td)

        # 1. neg-capability-dispatch: catches B1, B3, B4 (if & bool decl), skips early-return rejects, load/probe, comments, perf-lint-ok
        write_case(
            root,
            "src/nn/bad_dispatch.cpp",
            "\n".join(
                [
                    "int pick(const Facts& facts, const Policy& policy, const Dense& w, int m) {",
                    "  if (!facts.has_fp8 && kernels::dense::supports_q8_tc_gemm(w, m, facts)) {",
                    "    return 1;",
                    "  }",
                    "  if (!policy.has_fp8 &&",
                    "      kernels::moe::wgemm_int8_supported(fmt, layout, true, policy, shape)) {",
                    "    return 2;",
                    "  }",
                    "  if (!has_bias &&",
                    "      !kernels::dense::supports_block_gemm_120a(w, m, facts, paths) &&",
                    "      kernels::dense::supports_mx_mma_pair(w, w, m, facts, paths)) {",
                    "    return 3;",
                    "  }",
                    "  const bool fused = !kernels::dense::supports_block_gemm_120a(w, m, facts, paths) &&",
                    "                     kernels::dense::supports_mx_mma_pair(w, w, m, facts, paths);",
                    "  // if (!policy.has_fp8 && kernels::moe::wgemm_int8_supported(fmt, layout, true, policy, shape)) return 9;",
                    "  if (!policy.has_fp8 && kernels::moe::wgemm_int8_supported(fmt, layout, true, policy, shape)) { // perf-lint-ok: explicit test",
                    "    return 4;",
                    "  }",
                    "  if (!policy.block_scaled_mma && kernels::dense::supports_mx_mma(w, m, facts, paths)) return false;",
                    "  if (!facts.has_fp8 || m < 64) return 0;",
                    "  if (!policy.block_scaled_mma) return false;",
                    "  return fused ? 5 : 0;",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/qwen4/load.cpp",
            "void load(const Facts& f, const Dense& w, int m) {\n"
            "  if (!f.has_block_scaled_mma && supports_q8_tc_gemm(w, m, f)) {}\n"
            "}\n",
        )
        write_case(
            root,
            "src/models/qwen4/probe.cpp",
            "void probe(const Facts& f, const Dense& w, int m) {\n"
            "  if (!f.has_fp8 && supports_q8_tc_gemm(w, m, f)) {}\n"
            "}\n",
        )

        # 2. raw-sm-dispatch: catches cc == 86/89/120, cc >= 120, cc_major >= 12 in host code; allows __CUDA_ARCH__, device bodies, allowlist, capability floors
        write_case(
            root,
            "src/models/nemochonk/mtp/load.cpp",
            "\n".join(
                [
                    "void pack(const Facts& f) {",
                    "  if (f.has_block_scaled_mma || f.cc_major >= 12) {}",
                    "  if (f.cc() == 89) {}",
                    "  if (f.cc() == 86) {}",
                    "  if (f.cc() == 120) {}",
                    "  if (f.cc_major >= 8) {}",
                    "  if (f.cc() >= 89) {}",
                    "  if (f.cc() == 89) {} // perf-lint-ok: test override",
                    "  // if (f.cc_major >= 12) {}",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/kernels/attn/bad_sm.cu",
            "\n".join(
                [
                    "__global__ void dev_k(int cc) {",
                    "  if (cc >= 120) {}",
                    "}",
                    "void host_launch(int cc) {",
                    "  if (cc >= 120) {}",
                    "  if (cached_device_cc() >= 120) {}",
                    "#if defined(__CUDA_ARCH__)",
                    "  if (cc >= 120) {}",
                    "#else",
                    "  if (cc >= 120) {}",
                    "#endif",
                    "  if (cc >= 80) {}",
                    "  if (cc >= 89) {}",
                    "}",
                ]
            )
            + "\n",
        )
        for allowed_rel in (
            "src/cuda/device.cpp",
            "src/mem/profile.cpp",
            "src/kernels/blas/blas.cpp",
        ):
            write_case(
                root,
                allowed_rel,
                "bool ok(int cc) { return cc == 86 || cc == 89 || cc >= 120; }\n",
            )

        # 3. ternary-bf16-shortcircuit: catches B2 ternary returns to bf16/bf16_dequant in src/nn/
        write_case(
            root,
            "src/nn/bad_ternary.cpp",
            "\n".join(
                [
                    "Kind pick(int tokens, bool cond) {",
                    "  if (cond) return tokens >= 16 ? Kind::nvfp4 : Kind::bf16;",
                    "  if (cond) {",
                    "    return tokens > 8 ? Kind::mxfp8_120a",
                    "                      : Kind::bf16;",
                    "  }",
                    "  if (cond) return tokens >= 16 ? LinearPath::q8_tc : LinearPath::bf16_dequant;",
                    "  if (cond) return tokens >= 16 ? Kind::bf16 : Kind::fp8;",
                    "  // return tokens >= 16 ? Kind::nvfp4 : Kind::bf16;",
                    "  if (cond) return tokens >= 16 ? Kind::nvfp4 : Kind::bf16; // perf-lint-ok: test",
                    "  return tokens > 8 ? Kind::fp8 : Kind::q8;",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/qwen4/other.cpp",
            "Kind outside_nn(int tokens) { return tokens >= 16 ? Kind::nvfp4 : Kind::bf16; }\n",
        )

        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))

        assert by_rule.get("neg-capability-dispatch") == [
            ("src/nn/bad_dispatch.cpp", 2),
            ("src/nn/bad_dispatch.cpp", 5),
            ("src/nn/bad_dispatch.cpp", 9),
            ("src/nn/bad_dispatch.cpp", 14),
        ], f"neg-capability-dispatch: {by_rule}"

        assert by_rule.get("raw-sm-dispatch") == [
            ("src/kernels/attn/bad_sm.cu", 5),
            ("src/kernels/attn/bad_sm.cu", 6),
            ("src/kernels/attn/bad_sm.cu", 10),
            ("src/models/nemochonk/mtp/load.cpp", 2),
            ("src/models/nemochonk/mtp/load.cpp", 3),
            ("src/models/nemochonk/mtp/load.cpp", 4),
            ("src/models/nemochonk/mtp/load.cpp", 5),
        ], f"raw-sm-dispatch: {by_rule}"

        assert by_rule.get("ternary-bf16-shortcircuit") == [
            ("src/nn/bad_ternary.cpp", 2),
            ("src/nn/bad_ternary.cpp", 4),
            ("src/nn/bad_ternary.cpp", 7),
            ("src/nn/bad_ternary.cpp", 8),
        ], f"ternary-bf16-shortcircuit: {by_rule}"


def test_silent_skip_test_loop_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_skip_") as td:
        root = Path(td)
        write_case(
            root,
            "tests/l0/bad_skip.cpp",
            "\n".join(
                [
                    "void t() {",
                    "  for (auto& tc : cases) {",
                    "    if (!kernels::dense::supports_block_gemm_120a(w, tc.m, f, p)) continue;",
                    "  }",
                    "  if (kernels::dense::supports_block_gemm_120a(w, 16, f, p)) {",
                    "    run();",
                    "  }",
                    "  if (kernels::dense::supports_mx_mma(w, 2, f, p)) {",
                    "    run_fast();",
                    "  } else {",
                    "    run_ref();",
                    "  }",
                    "  const bool expect_supported = f.has_block_scaled_mma;",
                    "  SEPPIA_TEST_EQ(kernels::dense::supports_block_gemm_120a(w, 16, f, p), expect_supported);",
                    "  if (!expect_supported) return;",
                    "  if (!kernels::dense::supports_block_gemm_120a(w, 16, f, p)) continue;",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        hits = [(f.file, f.line) for f in findings if f.rule == "silent-skip-test-loop"]
        assert hits == [
            ("tests/l0/bad_skip.cpp", 3),
            ("tests/l0/bad_skip.cpp", 5),
        ], f"unexpected silent-skip-test-loop hits: {hits}"


def test_wave_u_contract_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_wave_u_") as td:
        root = Path(td)
        write_case(
            root,
            "src/models/qwen4/bad_moe.cpp",
            "\n".join(
                [
                    "int a = kernels::moe::k_max_decode_m;",
                    "int b = kernels::moe::k_mxfp4_max_decode_m;",
                    "int c = kernels::moe::k_mxfp4_max_slots;",
                    "int d = kernels::moe::k_nvfp4_max_decode_m;",
                    "int e = kernels::moe::k_s8tc_max_decode_m;",
                    "int f = kernels::moe::k_down_tiles;",
                    "int ok_local = k_max_decode_m;",
                    "int ok_ssot = kernels::moe::decode_chunk_limit(shape);",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/nemochonk/bad_repack.cpp",
            "\n".join(
                [
                    "void f(const weights::Dense& src, void* dst, Stream s) {",
                    "  cuda::DeviceBuffer tmp(1024);",
                    "  kernels::dense::pack_dense_to_q4_0(src, tmp.data(), s);",
                    "  kernels::dense::repack_to_s8tc(tmp.data(), dst, s);",
                    "  kernels::dense::repack_to_s8tc(temp_stage.data(), dst, s);",
                    "  kernels::dense::split_q8_0(raw_tmp.data(), dst, s);",
                    "  kernels::dense::pack_dense_to_q4_0_s8tc_chunked(src, dst, s);",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/common/stage.cpp",
            "\n".join(
                [
                    "void chunked(void* dst, Stream s) {",
                    "  cuda::DeviceBuffer stage_buf(1024);",
                    "  kernels::dense::repack_to_s8tc(stage_buf.data(), dst, s);",
                    "  kernels::dense::split_q8_0(stage_buf.data(), dst, s);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))

        assert by_rule.get("model-raw-moe-chunk-limit") == [
            ("src/models/qwen4/bad_moe.cpp", 1),
            ("src/models/qwen4/bad_moe.cpp", 2),
            ("src/models/qwen4/bad_moe.cpp", 3),
            ("src/models/qwen4/bad_moe.cpp", 4),
            ("src/models/qwen4/bad_moe.cpp", 5),
            ("src/models/qwen4/bad_moe.cpp", 6),
        ], f"model-raw-moe-chunk-limit: {by_rule}"

        assert by_rule.get("unchunked-s8tc-repack") == [
            ("src/models/nemochonk/bad_repack.cpp", 4),
            ("src/models/nemochonk/bad_repack.cpp", 5),
            ("src/models/nemochonk/bad_repack.cpp", 6),
        ], f"unchunked-s8tc-repack: {by_rule}"


def test_wave_r3_graph_fallback_and_family_perf_gates() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_r3_") as td:
        root = Path(td)
        write_case(
            root,
            "src/models/badfam/badfam.cpp",
            "\n".join(
                [
                    "void register_family() {",
                    "  register_factory(ArchFamily::unknown, nullptr);",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/badfam/forward.cpp",
            "\n".join(
                [
                    "void step(cudaStream_t s) {",
                    "  const auto replay = model::capture_or_replay(cache, key, s, emit);",
                    "  if (replay.status == model::GraphReplay::fallback) emit();",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/goodfam.cpp",
            "\n".join(
                [
                    "void init(const RuntimeConfig& cfg) {",
                    "  init_perf_gates(cfg.facts, cfg.profile.precision.paths, true, false, true);",
                    "}",
                    "void register_family() {",
                    "  register_factory(ArchFamily::unknown, nullptr);",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/goodfam/forward.cpp",
            "\n".join(
                [
                    "void step(cudaStream_t s) {",
                    "  const auto replay = model::capture_or_replay(cache, key, s, emit);",
                    "  if (replay.status == model::GraphReplay::fallback) {",
                    '    perf::state().note("decode_graph_fallback", "capture failed");',
                    "    emit();",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))
        assert by_rule.get("silent-graph-fallback") == [
            ("src/models/badfam/forward.cpp", 3)
        ], f"silent-graph-fallback: {by_rule}"
        assert by_rule.get("missing-family-perf-gates") == [
            ("src/models/badfam/badfam.cpp", 1)
        ], f"missing-family-perf-gates: {by_rule}"


def test_raw_mem_get_info_guardrail() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_meminfo_") as td:
        root = Path(td)
        for rel in (
            "src/models/muse_glimmer/state.cpp",
            "src/engine/live.cpp",
            "src/tier/host_ram.cpp",
            "src/cuda/heap.cpp",
            "src/cuda/check.h",
            "src/cuda/device.cpp",
            "include/seppia/mem.h",
        ):
            p = write_case(
                root,
                rel,
                "void f(std::size_t* a, std::size_t* b) {\n  cudaMemGetInfo(a, b);\n  cuMemGetInfo(a, b);\n}\n",
            )
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "raw-mem-get-info"]
            assert [h.line for h in hits] == [2, 3], f"{rel}: expected raw-mem-get-info on [2, 3], got {hits}"

        p_ok = write_case(
            root,
            "src/cuda/probe.cpp",
            "void f(std::size_t* a, std::size_t* b) {\n  cudaMemGetInfo(a, b);\n  cuMemGetInfo(a, b);\n}\n",
        )
        hits_ok = [f for f in perf_lint.scan_file(p_ok, root=root) if f.rule == "raw-mem-get-info"]
        assert not hits_ok, f"src/cuda/probe.cpp must not hit raw-mem-get-info, got {hits_ok}"


def test_static_gpu_buffer_rule() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_static_gpu_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/kernels/attn/bad_static.cu",
            "\n".join(
                [
                    "namespace {",
                    "cuda::DeviceBuffer g_anon_buf;",
                    "std::array<cuda::Arena, k_max_cuda_devices> g_anon_arr;",
                    "struct CleanHolder {",
                    "  cuda::DeviceBuffer member_buf;",
                    "  std::array<cuda::Event, 2> member_ev;",
                    "  static cuda::Graph create(Stream s);",
                    "  static cuda::Heap make_fallback() noexcept;",
                    "};",
                    "void f() {",
                    "  static cuda::DeviceBuffer s_dev;",
                    "  static cuda::Arena s_arena;",
                    "  static cuda::Heap s_heap;",
                    "  static cuda::PinnedHost s_pin;",
                    "  static cuda::MappedHost s_map;",
                    "  static cuda::OwnedStream s_stream;",
                    "  static cuda::Event s_event;",
                    "  static cuda::Graph s_graph;",
                    "  static std::array<cuda::DeviceBuffer, k_max_cuda_devices> s_arr;",
                    "  static std::vector<cuda::PinnedHost> s_vec;",
                    "  static std::unique_ptr<cuda::Arena> s_uptr;",
                    "  static std::optional<cuda::Graph> s_opt;",
                    "  cuda::DeviceBuffer local_ok;",
                    "  std::array<cuda::Event, 2> local_arr_ok;",
                    "  // static cuda::DeviceBuffer comment_ignored;",
                    "}",
                    "}  // namespace",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "static-gpu-buffer"]
        expected = [2, 3, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
        assert [h.line for h in hits] == expected, f"expected {expected}, got {hits}"

        cold_core = write_case(
            root,
            "src/core/graph_cache.cpp",
            "void f() { static cuda::DeviceBuffer ok_in_core; }\n",
        )
        core_hits = [
            f for f in perf_lint.scan_file(cold_core, root=root) if f.rule == "static-gpu-buffer"
        ]
        assert not core_hits, f"src/core/ must not hit static-gpu-buffer, got {core_hits}"


def test_pp_branch_header_and_launch_dense_pdl() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_pdl_dense_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/dense/swallow_case.cu",
            "\n".join(
                [
                    "#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13",
                    "__global__ void __launch_bounds__(256, 4) k_first(const int* x) {",
                    "#else",
                    "__global__ void __launch_bounds__(256) k_first(const int* x) {",
                    "#endif",
                    "  pdl_wait();",
                    "  (void)x;",
                    "}",
                    "__global__ void k_second_bad(const int* x, int* out) {",
                    "  pdl_wait();",
                    "  out[0] = __ldg(x);",
                    "}",
                    "__global__ void k_cluster_bad(const int* x, int* out) {",
                    "  out[0] = __ldg(x);",
                    "}",
                    "void run(cudaStream_t s, bool use_pdl, const int* x, int* out) {",
                    "  launch_dense(k_first, dim3(1), 256, 0, 1, false, use_pdl, s, x);",
                    "  launch_dense(k_second_bad, dim3(1), 256, 0, 1, false, use_pdl, s, x, out);",
                    "  pdl_cluster_launch(k_cluster_bad, dim3(2), dim3(256), 2u, 0, s, use_pdl, x, out);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))
        assert by_rule.get("pdl-noncoherent-ldg") == [
            ("src/kernels/dense/swallow_case.cu", 11),
            ("src/kernels/dense/swallow_case.cu", 14),
        ], f"expected pdl-noncoherent-ldg on lines 11 and 14, got {by_rule}"
        assert by_rule.get("pdl-missing-wait") == [
            ("src/kernels/dense/swallow_case.cu", 19),
        ], f"expected pdl-missing-wait on line 19, got {by_rule}"


def test_s1_raw_device_vram_info() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s1_") as td:
        root = Path(td)
        for rel in (
            "src/models/qwen4/state.cpp",
            "src/nn/linear.cpp",
            "src/tier/host.cpp",
            "src/engine/live.cpp",
            "src/lora/fold.cpp",
            "src/weights/edit_upload.cpp",
        ):
            p = write_case(
                root,
                rel,
                "\n".join(
                    [
                        "void f(int dev, std::size_t* a, std::size_t* b) {",
                        "  (void)cuda::device_vram_info(dev);",
                        "  (void)cuda::try_device_vram_info(dev);",
                        "  cudaMemGetInfo(a, b);",
                        "  cuMemGetInfo(a, b);",
                        "  (void)cuda::telemetry_vram_info(dev);",
                        "  (void)cuda::available_vram_above_floor(dev, 1024);",
                        "}",
                    ]
                )
                + "\n",
            )
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "raw-device-vram-info"]
            assert [h.line for h in hits] == [2, 3, 4, 5], f"{rel}: {hits}"

        for rel in ("src/cuda/probe.cpp", "src/cuda/device.cpp", "src/cli/doctor.cpp"):
            p = write_case(
                root,
                rel,
                "void f(int d) { (void)cuda::device_vram_info(d); (void)cuda::try_device_vram_info(d); }\n",
            )
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "raw-device-vram-info"]
            assert not hits, f"{rel} should be allowed, got {hits}"


def test_s2_raw_ram_available_bytes() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s2_") as td:
        root = Path(td)
        write_case(
            root,
            "CMakeLists.txt",
            "seppia_static_library(seppia_models_plan\n  src/models/common/custom_host_only.cpp\n)\n",
        )
        bad_cuda = write_case(
            root,
            "src/models/qwen4/load.cpp",
            "\n".join(
                [
                    "void f() {",
                    "  (void)os::ram_available_bytes();",
                    "  (void)os::host_capacity();",
                    "  (void)os::host_mem_info();",
                    "  (void)os::ram_total_bytes();",
                    "  (void)cuda::available_ram_above_floor(0);",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad_cuda, root=root) if f.rule == "raw-ram-available-bytes"]
        assert [h.line for h in hits] == [2, 3, 4], hits

        bad_kernel = write_case(
            root,
            "src/kernels/dense/op.cu",
            "void f() { (void)os::ram_available_bytes(); (void)os::host_mem_info(); }\n",
        )
        khits = [f for f in perf_lint.scan_file(bad_kernel, root=root) if f.rule == "raw-ram-available-bytes"]
        assert [h.line for h in khits] == [1, 1], khits

        live_file = write_case(
            root,
            "src/engine/live.cpp",
            "\n".join(
                [
                    "void probe_live_hardware() {",
                    "  auto m = os::host_mem_info();",
                    "  (void)m;",
                    "}",
                    "void bad() {",
                    "  (void)os::ram_available_bytes();",
                    "  (void)os::host_capacity();",
                    "}",
                ]
            )
            + "\n",
        )
        lhits = [f for f in perf_lint.scan_file(live_file, root=root) if f.rule == "raw-ram-available-bytes"]
        assert [h.line for h in lhits] == [6, 7], lhits

        tier_file = write_case(
            root,
            "src/tier/make.cpp",
            "\n".join(
                [
                    "void ok() { (void)vram::probe_host_budget(os::host_mem_info()); }",
                    "void bad() { (void)os::ram_available_bytes(); (void)os::host_capacity(); }",
                ]
            )
            + "\n",
        )
        thits = [f for f in perf_lint.scan_file(tier_file, root=root) if f.rule == "raw-ram-available-bytes"]
        assert [h.line for h in thits] == [2], thits

        for ok_rel in (
            "src/models/qwen4/load_host.cpp",
            "src/models/common/custom_host_only.cpp",
            "src/models/common/host_table.cpp",
            "src/cli/doctor.cpp",
        ):
            p = write_case(
                root,
                ok_rel,
                "void f() { (void)os::ram_available_bytes(); (void)os::host_mem_info(); }\n",
            )
            ok_hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "raw-ram-available-bytes"]
            assert not ok_hits, f"{ok_rel} should be allowed, got {ok_hits}"


def test_s3_arena_double_peak_assign() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s3_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/qwen4/state.cpp",
            "\n".join(
                [
                    "void f(cuda::Arena& a, std::size_t n, Stream s) {",
                    "  a = cuda::Arena(n);",
                    "  a = cuda::Arena{};",
                    "  a = cuda::Arena();",
                    "  auto fresh = cuda::Arena(n);",
                    "  a.resize(n, s);",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "arena-double-peak-assign"]
        assert [h.line for h in hits] == [2], hits

        storage_case = write_case(
            root,
            "src/core/bad_arena.h",
            "\n".join(
                [
                    "struct BadArena {",
                    "  cuda::DeviceBuffer storage_;",
                    "  void bad_resize(std::size_t n) {",
                    "    storage_ = DeviceBuffer(n);",
                    "  }",
                    "  void good_resize(std::size_t n) {",
                    "    storage_.reset();",
                    "    if (n > 0) storage_ = DeviceBuffer(n);",
                    "  }",
                    "  void good_empty_check(std::size_t n) {",
                    "    SEPPIA_CHECK(!storage_, \"must be empty\");",
                    "    storage_ = DeviceBuffer(n);",
                    "  }",
                    "};",
                ]
            )
            + "\n",
        )
        shits = [f for f in perf_lint.scan_file(storage_case, root=root) if f.rule == "arena-double-peak-assign"]
        assert [h.line for h in shits] == [4], shits


def test_s4_discarded_raii_guard() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s4_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/guards.cpp",
            "\n".join(
                [
                    "void f(const ReclaimTargets& t, admission::Ledger& ledger, SpillMoe* spill, Stream s) {",
                    "  (void)reclaim_vram(t, 1024);",
                    "  static_cast<void>(admission::Ledger::Budget(ledger, {}));",
                    "  (void)spill->begin_prefill(64, 1024, s, 64);",
                    "  reclaim_vram(t, 1024);",
                    "  admission::Ledger::Budget(ledger, {});",
                    "  spill->begin_prefill(64, 1024, s, 64);",
                    "  (void)reclaim_vram_host(ops, 1024, 0);",
                    "  VramLoan loan = reclaim_vram(t, 1024);",
                    "  admission::Ledger::Budget ok_budget(ledger, {});",
                    "  SpillMoe::PrefillGuard ok_guard = spill->begin_prefill(64, 1024, s, 64);",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "discarded-raii-guard"]
        assert [h.line for h in hits] == [2, 3, 4, 5, 6, 7], hits

        bad_loan = write_case(root, "src/models/common/vram_reclaim_bad.h", "class VramLoan { public: VramLoan() = default; };\n")
        bl_hits = [f for f in perf_lint.scan_file(bad_loan, root=root) if f.rule == "discarded-raii-guard"]
        assert [h.line for h in bl_hits] == [1], bl_hits

        good_loan = write_case(root, "src/models/common/vram_reclaim_ok.h", "class [[nodiscard]] VramLoan { public: VramLoan() = default; };\n")
        gl_hits = [f for f in perf_lint.scan_file(good_loan, root=root) if f.rule == "discarded-raii-guard"]
        assert not gl_hits, gl_hits


def test_s5_drafter_missing_clear_caches() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s5_") as td:
        root = Path(td)
        write_case(
            root,
            "src/models/common/spec/suffix_hybrid.h",
            "template <class Inner, class Base = draft::Drafter>\n"
            "class SuffixHybridMixin : public Base {\n"
            "  void reset(Stream s) override {}\n"
            "};\n",
        )
        write_case(
            root,
            "src/models/common/spec/suffix_drafter.cpp",
            "class SuffixDrafter final : public Drafter {\n"
            "  Kind kind() const noexcept override { return Kind::suffix; }\n"
            "};\n",
        )
        write_case(
            root,
            "src/models/alpha/dspark.h",
            "class DeviceDrafter : public Drafter {\n"
            "  virtual const void* prop() const noexcept = 0;\n"
            "};\n"
            "class BadDspark final : public DeviceDrafter {\n"
            "  cuda::Heap heap_;\n"
            "  const void* prop() const noexcept override { return nullptr; }\n"
            "};\n"
            "class GoodDspark final : public DeviceDrafter {\n"
            "  cuda::Heap heap_;\n"
            "  const void* prop() const noexcept override { return nullptr; }\n"
            "  void clear_caches() override;\n"
            "};\n"
            "class GoodHybrid final : public SuffixHybridMixin<GoodDspark> {};\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        hits = [(f.file, f.line) for f in findings if f.rule == "drafter-missing-clear-caches"]
        assert hits == [
            ("src/models/alpha/dspark.h", 4),
            ("src/models/common/spec/suffix_hybrid.h", 2),
        ], hits


def test_s6_wddm_compile_time_windows() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s6_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/common/elastic_vmm.cpp",
            "\n".join(
                [
                    "void f(bool& is_wddm, bool& vmm_ram_parking, std::size_t r, std::size_t c, std::size_t g) {",
                    "  if constexpr (os::k_is_windows) { return; }",
                    "  is_wddm = os::k_is_windows;",
                    "  vmm_ram_parking = !os::k_is_windows;",
                    "  (void)choose_vmm_grow_step_bytes(r, c, g, os::k_is_windows, true);",
                    "  is_wddm = facts.is_wddm;",
                    "  (void)choose_vmm_grow_step_bytes(r, c, g, is_wddm, true);",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "wddm-compile-time-windows"]
        assert [h.line for h in hits] == [2, 3, 4, 5], hits

        for ok_rel, content in (
            ("src/core/os/mem.cpp", "void f() { if constexpr (os::k_is_windows) {} }\n"),
            ("src/gpu/vram.cpp", "void f() { if (os::k_is_windows) { /* LUID check */ } }\n"),
            ("src/engine/live.cpp", "void f() { HostSnapshot h{.is_windows = os::k_is_windows}; (void)h; }\n"),
            ("src/core/memory.cpp", "void f() { if (!os::k_is_windows) return; os::trim_working_set(); }\n"),
        ):
            p = write_case(root, ok_rel, content)
            ok_hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "wddm-compile-time-windows"]
            assert not ok_hits, f"{ok_rel} should be allowed, got {ok_hits}"


def test_s7_graph_clear_missing_stream() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s7_") as td:
        root = Path(td)
        write_case(
            root,
            "src/models/alpha/internal.h",
            "\n".join(
                [
                    "struct Alpha {",
                    "  model::GraphCache<int, int, 8> custom_graphs_;",
                    "  std::vector<cuda::Graph> bucket_graphs_;",
                    "};",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/models/alpha/forward.cpp",
            "\n".join(
                [
                    "void Alpha::bad_clears(Stream s, cuda::Graph& g) {",
                    "  custom_graphs_.clear();",
                    "  custom_graphs_.clear(nullptr);",
                    "  step_graphs_.clear(0);",
                    "  bucket_graphs_.clear();",
                    "  custom_graphs_.clear(s);",
                    "  try { g.launch(s); } catch (const admission::Exhausted&) {",
                    "    g.reset();",
                    "  }",
                    "}",
                    "void Alpha::good_catch(Stream s, cuda::Graph& g) {",
                    "  try { g.launch(s); } catch (const admission::Exhausted&) {",
                    "    g.reset();",
                    "    cuda::trim_device_mem_pools(s);",
                    "  }",
                    "}",
                    "void Alpha::clear_caches() {",
                    "  commit_graph_.reset();",
                    "}",
                    "void Alpha::recapture_in_place(Stream s) {",
                    "  greedy_graph_.reset();",
                    "  greedy_graph_ = cuda::Graph::capture(s, [&] {});",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        hits = [(f.file, f.line) for f in findings if f.rule == "graph-clear-missing-stream"]
        assert hits == [
            ("src/models/alpha/forward.cpp", 2),
            ("src/models/alpha/forward.cpp", 3),
            ("src/models/alpha/forward.cpp", 4),
            ("src/models/alpha/forward.cpp", 8),
            ("src/models/alpha/forward.cpp", 18),
        ], hits


def test_s8_seppia_check_host_memory() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s8_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/alpha/load.cpp",
            "\n".join(
                [
                    "void f(std::size_t n) {",
                    '  SEPPIA_CHECK(os::has_ram_headroom(n, 1024), "no ram");',
                    "  auto pin = cuda::try_pin(n);",
                    '  SEPPIA_CHECK(pin.has_value(), "failed to pin buffer");',
                    '  SEPPIA_CHECK(false, "cannot pin host table");',
                    '  SEPPIA_CHECK(n > 0, "invalid count");',
                    "  if (!pin) throw admission::Exhausted({admission::ResourceKind::pin}, \"pin\");",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "seppia-check-host-memory"]
        assert [h.line for h in hits] == [2, 4, 5], hits

        ok_core = write_case(
            root,
            "src/core/memory.cpp",
            'void f(std::size_t n) { SEPPIA_CHECK(os::has_ram_headroom(n, 0), "core ok"); }\n',
        )
        assert not [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "seppia-check-host-memory"]


def test_s9_fatal_cuda_error_completeness() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s9_") as td:
        root = Path(td)
        write_case(
            root,
            "src/cuda/error.h",
            "constexpr bool is_fatal_cuda_error_code(int c) noexcept {\n"
            "  switch (c) { case 700: return true; default: return false; }\n"
            "}\n",
        )
        write_case(
            root,
            "src/cuda/check.h",
            "constexpr bool is_fatal_error(cudaError_t e) noexcept {\n"
            "  return is_fatal_cuda_error_code(static_cast<int>(e));\n"
            "}\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        hits = [(f.file, f.line) for f in findings if f.rule == "fatal-cuda-error-completeness"]
        assert hits == [
            ("src/cuda/error.h", 1),
            ("src/cuda/check.h", 1),
        ], hits

        write_case(
            root,
            "src/cuda/error.h",
            "constexpr bool is_fatal_cuda_error_code(int c) noexcept {\n"
            "  switch (c) { case 700: case 702: return true; default: return false; }\n"
            "}\n",
        )
        write_case(
            root,
            "src/cuda/check.h",
            "static_assert(static_cast<int>(cudaErrorLaunchTimeout) == 702);\n"
            "constexpr bool is_fatal_error(cudaError_t e) noexcept {\n"
            "  return is_fatal_cuda_error_code(static_cast<int>(e));\n"
            "}\n",
        )
        findings_ok, _ = perf_lint.scan_tree(root)
        assert not [f for f in findings_ok if f.rule == "fatal-cuda-error-completeness"], findings_ok


def test_s10_verify_inside_exhausted_catch() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s10_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/engine/live.cpp",
            "\n".join(
                [
                    "void f(admission::Ledger& ledger, admission::Resource dev) {",
                    "  ledger.verify();",
                    "  try { work(); } catch (const admission::Exhausted&) {",
                    "    ledger.verify();",
                    "    ledger.verify({&dev, 1});",
                    "  }",
                    "  auto on_exhausted = [&] {",
                    "    ledger.verify();",
                    "  };",
                    "  retry_on_pressure(plan, open, [&] { ledger.verify(); });",
                    "  retry_on_pressure(plan, open, [&] { ledger.verify({&dev, 1}); });",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "verify-inside-exhausted-catch"]
        assert [h.line for h in hits] == [4, 8, 10], hits


def test_s11_zero_shortfall_collapse() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_s11_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/gpu/placement.cpp",
            "\n".join(
                [
                    "std::size_t f(const admission::Exhausted& e) {",
                    "  auto a = e.shortfall_bytes.value_or(0);",
                    "  auto b = e.shortfall_bytes.value_or(0ull);",
                    "  auto c = e.shortfall_bytes.value_or(std::size_t{0});",
                    "  auto ok = e.shortfall_bytes.value_or(1);",
                    "  return a + b + c + ok;",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "zero-shortfall-collapse"]
        assert [h.line for h in hits] == [2, 3, 4], hits


def test_s12_zero_floor_vram_query_and_nn_static_gpu_buffer() -> None:
    assert not perf_lint.STATIC_GPU_BUFFER_LEGACY_ALLOWLIST, (
        f"STATIC_GPU_BUFFER_LEGACY_ALLOWLIST must stay empty, got {perf_lint.STATIC_GPU_BUFFER_LEGACY_ALLOWLIST}"
    )
    with tempfile.TemporaryDirectory(prefix="perf_lint_s12_") as td:
        root = Path(td)
        bad_model = write_case(
            root,
            "src/models/qwen4/state.cpp",
            "\n".join(
                [
                    "void f(std::size_t floor_b) {",
                    "  (void)cuda::available_vram_above_floor(-1, 0);",
                    "  (void)cuda::try_available_vram_above_floor(-1, 0u);",
                    "  (void)cuda::try_available_vram_above_floor(-1);",
                    "  (void)cuda::available_vram_above_floor(-1, floor_b);",
                    "  (void)cuda::try_available_vram_above_floor(-1, floor_b);",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad_model, root=root) if f.rule == "zero-floor-vram-query"]
        assert [h.line for h in hits] == [2, 3, 4], hits

        ok_engine = write_case(
            root,
            "src/engine/live.cpp",
            "void f(int dev) { (void)cuda::try_available_vram_above_floor(dev, 0); }\n",
        )
        assert not [f for f in perf_lint.scan_file(ok_engine, root=root) if f.rule == "zero-floor-vram-query"]

        nn_buf = write_case(
            root,
            "src/nn/linear.cpp",
            "\n".join(
                [
                    "namespace {",
                    "cuda::Arena g_nn_arena;",
                    "void run() {",
                    "  static cuda::DeviceBuffer s_nn_tmp;",
                    "  cuda::DeviceBuffer ok_local;",
                    "}",
                    "}  // namespace",
                ]
            )
            + "\n",
        )
        nn_hits = [f for f in perf_lint.scan_file(nn_buf, root=root) if f.rule == "static-gpu-buffer"]
        assert [h.line for h in nn_hits] == [2, 4], nn_hits


def test_raw_memcpy_batch() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_memcpy_batch_") as td:
        root = Path(td)
        bad_spill = write_case(
            root,
            "src/models/common/spill/forward.cpp",
            "\n".join(
                [
                    "cudaMemcpyBatchAsync(dsts, srcs, lens, n, &attr, &idx, 1u, stream);",
                    "// cudaMemcpyBatchAsync(dsts, srcs, lens, n, &attr, &idx, 1u, stream);",
                    'log::info("cudaMemcpyBatchAsync");',
                ]
            )
            + "\n",
        )
        spill_hits = [f for f in perf_lint.scan_file(bad_spill, root=root) if f.rule == "raw-memcpy-batch"]
        assert [h.line for h in spill_hits] == [1], spill_hits

        bad_hdr = write_case(
            root,
            "include/seppia/raw_dma.h",
            "inline void f() { cudaMemcpyBatchAsync(a, b, c, 1, &attr, &idx, 1u, s); }\n",
        )
        hdr_hits = [f for f in perf_lint.scan_file(bad_hdr, root=root) if f.rule == "raw-memcpy-batch"]
        assert [h.line for h in hdr_hits] == [1], hdr_hits

        ok_core = write_case(
            root,
            "src/cuda/dma.cpp",
            "cudaError_t err = cudaMemcpyBatchAsync(d, s, n, c, &a, &i, 1, st);\n",
        )
        core_hits = [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "raw-memcpy-batch"]
        assert not core_hits, core_hits


def test_unchecked_json_parse() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_json_parse_") as td:
        root = Path(td)
        bad_cli = write_case(
            root,
            "src/cli/bad.cpp",
            "\n".join(
                [
                    "auto a = nlohmann::json::parse(raw);",
                    "auto b = nlohmann::ordered_json::parse(raw);",
                    "auto c = Json::parse(raw);",
                    "auto d = JsonT::parse(raw);",
                    "auto e = OJson::parse(raw);",
                    "auto ok = parse::json_checked<nlohmann::json>(raw);",
                    "auto ok2 = parse::try_json_checked<nlohmann::json>(raw);",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad_cli, root=root) if f.rule == "unchecked-json-parse"]
        assert [h.line for h in hits] == [1, 2, 3, 4, 5], hits

        ok_leaf = write_case(
            root,
            "src/core/json.h",
            "template <class JsonT> JsonT f(std::string_view r) { return JsonT::parse(r); }\n",
        )
        leaf_hits = [f for f in perf_lint.scan_file(ok_leaf, root=root) if f.rule == "unchecked-json-parse"]
        assert not leaf_hits, leaf_hits


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["kernel_files"] == 0


def test_dynamic_runtime_families_model_leak() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_dynfam_") as td:
        root = Path(td)
        (root / "CMakeLists.txt").write_text("set(SEPPIA_RUNTIME_FAMILIES zebra)\n", encoding="utf-8")
        nn_dir = root / "src" / "nn"
        nn_dir.mkdir(parents=True, exist_ok=True)
        (nn_dir / "leak.cpp").write_text("bool f() { return is_zebra(x); }\n", encoding="utf-8")
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        assert any(f.rule == "model-leak-identifier" and "zebra" in f.message for f in findings), findings


def test_serve_env_leak() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_serve_env_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/serve/bad_env.cpp",
            "\n".join(
                [
                    "extern char** environ;",
                    "extern char** _environ;",
                    "extern char** __environ;",
                    "void f() {",
                    '  (void)getenv("API_KEY");',
                    '  (void)std::getenv("SECRET");',
                    '  (void)secure_getenv("TOKEN");',
                    '  (void)_wgetenv(L"KEY");',
                    '  (void)_dupenv_s(nullptr, nullptr, "K");',
                    '  (void)GetEnvironmentVariableA("K", nullptr, 0);',
                    '  (void)GetEnvironmentVariableW(L"K", nullptr, 0);',
                    '  (void)GetEnvironmentStringsW();',
                    "  (void)environ;",
                    "  (void)_environ;",
                    "  (void)__environ;",
                    '  (void)os::env_var("K");',
                    '  (void)seppia::env::str("K");',
                    '  (void)env::flag("K");',
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "serve-env-leak"]
        expected = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
        assert [f.line for f in hits] == expected, f"expected lines {expected}, got {hits}"
        assert all("M7_SERVE_ENV_LEAK" in f.message for f in hits), hits

        good_serve = write_case(
            root,
            "src/serve/good_env.cpp",
            "\n".join(
                [
                    "void g() {",
                    "  int environment = 42;",
                    "  int my_environ_flag = environment;",
                    "  (void)os::cuda_visible_devices();",
                    "  std::array<std::byte, 8> raw{};",
                    "  os::random_bytes(raw);",
                    '  const char* s = "getenv(SECRET) environ";',
                    "  (void)my_environ_flag; (void)s;",
                    "}",
                ]
            )
            + "\n",
        )
        good_hits = [f for f in perf_lint.scan_file(good_serve, root=root) if f.rule == "serve-env-leak"]
        assert not good_hits, f"unexpected serve-env-leak in good_env.cpp: {good_hits}"

        allowed_cli = write_case(
            root,
            "src/cli/serve.cpp",
            'void h() { (void)std::getenv("SEPPIA_API_KEY"); (void)os::env_var("K"); }\n',
        )
        cli_hits = [f for f in perf_lint.scan_file(allowed_cli, root=root) if f.rule == "serve-env-leak"]
        assert not cli_hits, f"src/cli/ must not hit serve-env-leak: {cli_hits}"


def test_c2a_device_dma_doorbell_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_c2a_") as td:
        root = Path(td)
        p_set = write_case(root, "src/cuda/bad_dev.cpp", "void f() { cudaSetDevice(0); }\n")
        assert any(f.rule == "raw-set-device" for f in perf_lint.scan_file(p_set, root=root))
        p_set_ok = write_case(root, "src/cuda/check.h", "void f() { cudaSetDevice(0); }\n")
        assert not any(f.rule == "raw-set-device" for f in perf_lint.scan_file(p_set_ok, root=root))

        p_leak_core = write_case(root, "src/core/bad_inc.cpp", '#include "cuda/check.h"\n#include "mem/layout.h"\n')
        assert [f.line for f in perf_lint.scan_file(p_leak_core, root=root) if f.rule == "layer-include-leak"] == [1, 2]
        p_leak_mem = write_case(root, "src/mem/bad_inc.cpp", '#include "cuda/buffer.h"\n')
        assert [f.line for f in perf_lint.scan_file(p_leak_mem, root=root) if f.rule == "layer-include-leak"] == [1]
        p_leak_cuda = write_case(root, "src/cuda/bad_inc.cpp", '#include "kernels/common/l2.cuh"\n')
        assert [f.line for f in perf_lint.scan_file(p_leak_cuda, root=root) if f.rule == "layer-include-leak"] == [1]

        p_stream = write_case(root, "src/models/common/bad_stream.h", "struct X { Stream last_stream_ = nullptr; };\n")
        assert any(f.rule == "raw-nonowning-stream-member" for f in perf_lint.scan_file(p_stream, root=root))

        p_bell = write_case(
            root,
            "src/models/common/spill/bad_bell.cpp",
            "void f(Bell* b) { b->ring_ticket = 1; b->abort = 1; window_active.store(false); }\n",
        )
        bell_hits = [f for f in perf_lint.scan_file(p_bell, root=root) if f.rule == "raw-doorbell-protocol"]
        assert bell_hits, f"expected raw-doorbell-protocol hit, got {bell_hits}"
        p_bell_method_ok = write_case(root, "src/models/qwen4/ok_bell.cpp", "void f(Spill* s) { s->abort(); }\n")
        assert not any(f.rule == "raw-doorbell-protocol" for f in perf_lint.scan_file(p_bell_method_ok, root=root))

        p_304 = write_case(
            root,
            "src/cuda/error.h",
            "PinStatus f(int c) { switch(c) { case 304: return PinStatus::exhausted; default: return PinStatus::ok; } }\n",
        )
        assert any(f.rule == "driver-error-non-device-error" for f in perf_lint.scan_file(p_304, root=root))
        p_drv = write_case(
            root,
            "src/cuda/heap.cpp",
            'void check_driver(CUresult r) { if (r) throw std::runtime_error("bad"); }\n',
        )
        assert any(f.rule == "driver-error-non-device-error" for f in perf_lint.scan_file(p_drv, root=root))

        p_drain = write_case(root, "src/tier/dup_drain.cpp", "struct StreamDrain { Stream s; };\n")
        assert any(f.rule == "local-stream-drain-dup" for f in perf_lint.scan_file(p_drain, root=root))

        p_ring = write_case(
            root,
            "src/tier/bad_ring.cpp",
            "struct R { std::array<cuda::PinnedHost, 2> slots; std::array<cuda::Event, 2> ring_ev; };\n",
        )
        assert any(f.rule == "direct-pinned-ring-bypass" for f in perf_lint.scan_file(p_ring, root=root))

        p_verify = write_case(root, "src/models/common/bad_verify.cpp", "void f() { memory_ledger().verify(); }\n")
        assert any(f.rule == "unscoped-ledger-verify" for f in perf_lint.scan_file(p_verify, root=root))

        p_tl = write_case(
            root,
            "src/nn/bad_tl.cpp",
            "void f() { thread_local cuda::PinnedRing<float> tl_ring; }\n",
        )
        assert any(f.rule == "static-gpu-buffer" for f in perf_lint.scan_file(p_tl, root=root))

        p_noexcept = write_case(
            root,
            "src/cuda/buffer.cpp",
            "void DeviceBuffer::reset() noexcept { DeviceGuard g(device_); }\n",
        )
        assert any(
            f.rule == "throwing-device-guard-in-noexcept" for f in perf_lint.scan_file(p_noexcept, root=root)
        )


def test_c2b_capacity_os_mem_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_c2b_") as td:
        root = Path(td)
        p_vram = write_case(root, "src/mem/plan.cpp", "void f() { (void)cuda::device_vram_info(0); }\n")
        assert any(f.rule == "raw-vram-info-sizing" for f in perf_lint.scan_file(p_vram, root=root))

        p_probe = write_case(root, "src/models/qwen4/probe.cpp", "void f() { (void)os::host_mem_info(); }\n")
        assert any(f.rule == "probe-live-os-query" for f in perf_lint.scan_file(p_probe, root=root))

        p_mem = write_case(
            root,
            "src/core/os/mem.cpp",
            "bool f(HostMemInfo mem) { if (mem.total_bytes == 0) return true; return false; }\n",
        )
        mem_rules = {f.rule for f in perf_lint.scan_file(p_mem, root=root)}
        assert "fail-open-ram-headroom" in mem_rules, mem_rules

        p_pair = write_case(
            root,
            "src/mem/bad_pair.cpp",
            "void f() { auto t = os::ram_total_bytes(); auto a = os::ram_available_bytes(); (void)t; (void)a; }\n",
        )
        assert any(f.rule == "raw-os-ram-pair" for f in perf_lint.scan_file(p_pair, root=root))
        p_cuda_pair = write_case(
            root,
            "src/cuda/bad_pair.cpp",
            "void f() { auto t = os::ram_total_bytes(); auto a = os::ram_available_bytes(); (void)t; (void)a; }\n",
        )
        assert any(f.rule == "raw-os-ram-pair" for f in perf_lint.scan_file(p_cuda_pair, root=root))

        write_case(
            root,
            "tests/cpu/mem/bad_slack.cpp",
            "void f(std::size_t used, std::size_t raw_free) { SEPPIA_TEST_CHECK(used <= raw_free + (std::size_t{64} << 30)); }\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        assert any(f.rule == "conservation-slack-ban" for f in findings), findings


def test_c4a_sync_pdl_l2_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_c4a_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/dense/bad_c4a.cu",
            "\n".join(
                [
                    "__global__ void bad_coop_k(uint32_t* cnt) {",
                    "  pdl_wait();",
                    "  pdl_launch_dependents();",
                    "  barrier_wait(cnt, 4u);",
                    "}",
                    "__global__ void bad_spin_k(const uint32_t* p, uint32_t* htbl, uint32_t* cnt, void* buf) {",
                    "  while (ld_acquire_u32(p) == 0u) {}",
                    "  while (true) {",
                    "    uint32_t cur = atomicCAS(&htbl[0], 0xFFFFFFFFu, 1u);",
                    "    if (cur == 0xFFFFFFFFu) break;",
                    "  }",
                    "  atomicAdd(cnt, 1u);",
                    "  discard_range_128b(buf, 256, 0, 1);",
                    '  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;");',
                    "}",
                    "void bad_launch(cudaStream_t s, uint32_t* cnt) {",
                    "  static const int occ = cached_occupancy_blocks(bad_coop_k, 0, 256);",
                    "  (void)occ;",
                    "  launch_dense(bad_coop_k, dim3(4), 256, 0, 1, false, true, s, cnt);",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/kernels/dense/good_c4a.cu",
            "\n".join(
                [
                    "__global__ void good_coop_k(sync::CoopGrid coop, uint32_t* cnt) {",
                    "  pdl_wait();",
                    "  sync::coop_barrier_wait(coop, cnt, 4u);",
                    "  sync::pdl_trigger_safe();",
                    "}",
                    "__global__ void good_spin_k(const uint32_t* p, uint32_t* htbl, uint32_t* cnt, void* buf) {",
                    "  sync::bounded_spin_wait([&] { return sync::ld_acquire_gpu_u32(p) != 0u; });",
                    "  sync::bounded_hash_insert(htbl, 63u, 0xFFFFFFFFu, ~0xFu, 16u, 1u, 0u, 64);",
                    "  uint32_t s_last = 0u;",
                    "  l2::discard_after_last_cta(cnt, 4u, &s_last, buf, 256, 0, 1);",
                    "}",
                    "void good_launch(cudaStream_t s, uint32_t* cnt) {",
                    "  const int occ = sync::max_active_blocks_per_sm(reinterpret_cast<const void*>(good_coop_k), 256, 0);",
                    "  (void)occ;",
                    "  sync::try_launch_coop(good_coop_k, dim3(4), dim3(256), 0, s, true, cnt);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        bad_rules = {f.rule for f in findings if f.file == "src/kernels/dense/bad_c4a.cu"}
        good_rules = {f.rule for f in findings if f.file == "src/kernels/dense/good_c4a.cu"}
        for expected in (
            "pdl-trigger-before-barrier",
            "non-coop-cross-cta-wait",
            "unbounded-spin-wait",
            "unbounded-hash-probe",
            "global-atomic-discard-order",
            "raw-l2-cache-hint-ptx",
            "single-device-static-cuda-cache",
        ):
            assert expected in bad_rules, f"missing {expected} in {bad_rules}"
        assert not good_rules, f"good_c4a.cu must pass cleanly, got {good_rules}"


def test_c4b_numerics_quant_switch_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_c4b_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/attn/bad_c4b.cu",
            "\n".join(
                [
                    "__device__ void bad_rope_fn(int pair, float pos) {",
                    "  const float freq = __expf(float(pair) * -0.1f);",
                    "  float s, c; __sincosf(pos * freq, &s, &c);",
                    "  (void)(s + c);",
                    "}",
                    "__device__ void bad_num_fn(float x, float amax, float l_tot, uint32_t w, __half* dst) {",
                    "  *dst = __float2half_rn(x);",
                    "  uint32_t h2 = bf16x2_to_f16x2(w);",
                    "  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;",
                    "  const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;",
                    "  (void)(h2 + inv_d + inv_l);",
                    "}",
                    "int bad_fmt_switch(weights::QuantFormat f) {",
                    "  switch (f) {",
                    "    case weights::QuantFormat::q4_0: return 32;",
                    "    default: return 0;",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "src/kernels/attn/good_c4b.cu",
            "\n".join(
                [
                    "__device__ void good_rope_fn(int pair, double pos) {",
                    "  const double freq = rope_base_inv_freq_f64(pair, -0.1);",
                    "  float s, c; rope_sincos_exact(pos * freq, s, c);",
                    "  (void)(s + c);",
                    "}",
                    "__device__ void good_num_fn(float x, float amax, float l_tot, uint32_t w, __half* dst) {",
                    "  *dst = f32_to_f16_sat(x);",
                    "  uint32_t h2 = bf16x2_to_f16x2_sat(w);",
                    "  float d = 0.0f, inv_d = 0.0f;",
                    "  (void)safe_quant_scale<127>(amax, d, inv_d);",
                    "  const float inv_l = safe_inv_l(l_tot);",
                    "  (void)(h2 + inv_d + inv_l);",
                    "}",
                    "int good_fmt_query(weights::QuantFormat f) {",
                    "  return weights::format_spec(f).qk;",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        bad_rules = {f.rule for f in findings if f.file == "src/kernels/attn/bad_c4b.cu"}
        good_rules = {f.rule for f in findings if f.file == "src/kernels/attn/good_c4b.cu"}
        for expected in (
            "bare-rope-approx",
            "unclamped-f16-store",
            "unguarded-quant-inv-scale",
            "unguarded-softmax-inv",
            "scattered-format-switch",
        ):
            assert expected in bad_rules, f"missing {expected} in {bad_rules}"
        assert not good_rules, f"good_c4b.cu must pass cleanly, got {good_rules}"


def test_c3_kv_tier_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_c3_") as td:
        root = Path(td)

        # 1. kv-unmanaged-page-release
        p1_bad = write_case(root, "src/engine/loop.cpp", "void f() { kv_pool_.release_slot(0); }\n")
        assert any(f.rule == "kv-unmanaged-page-release" for f in perf_lint.scan_file(p1_bad, root=root))
        p1_ok = write_case(root, "src/engine/kv_state.cpp", "void f() { kv_pool_.release_slot(0); }\n")
        assert not any(f.rule == "kv-unmanaged-page-release" for f in perf_lint.scan_file(p1_ok, root=root))

        # 2. kv-scattered-invalidate-or-fence
        p2_bad = write_case(
            root,
            "src/engine/live.cpp",
            "void f() { flush_invalidated_kv_pages(); runtime_->invalidate_kv_pages(p); ops_.fence_park_reads(); }\n",
        )
        r2 = [f for f in perf_lint.scan_file(p2_bad, root=root) if f.rule == "kv-scattered-invalidate-or-fence"]
        assert len(r2) == 3, r2
        p2_ok = write_case(root, "src/engine/loop_tier.cpp", "void f() { kv_state_.fence_park_reads(); }\n")
        assert not any(f.rule == "kv-scattered-invalidate-or-fence" for f in perf_lint.scan_file(p2_ok, root=root))

        # 3. kv-untransacted-vmm-shrink
        p3_bad = write_case(root, "src/engine/loop.cpp", "void f() { runtime_.shrink_kv_pages(4); }\n")
        assert any(f.rule == "kv-untransacted-vmm-shrink" for f in perf_lint.scan_file(p3_bad, root=root))
        p3_ok = write_case(root, "src/engine/loop.cpp", "void f() { sync_shrink_kv_pages(4); }\n")
        assert not any(f.rule == "kv-untransacted-vmm-shrink" for f in perf_lint.scan_file(p3_ok, root=root))

        # 4. kv-legacy-parallel-fsm
        p4_bad = write_case(
            root,
            "src/engine/old.cpp",
            "struct SealCheckpoint {}; struct IdleSlot0 {}; int k_spill_id_bit = 1; void g(disk::OpenOptions o);\n",
        )
        r4 = [f for f in perf_lint.scan_file(p4_bad, root=root) if f.rule == "kv-legacy-parallel-fsm"]
        assert len(r4) == 4, r4

        # 5. tier-enospc-buffered-fallback
        p5_bad = write_case(
            root,
            "src/tier/disk.cpp",
            "bool stage() { if (write_direct_file()) return true; return write_buffered_file(); }\n",
        )
        assert any(f.rule == "tier-enospc-buffered-fallback" for f in perf_lint.scan_file(p5_bad, root=root))
        p5_ok = write_case(
            root,
            "src/tier/disk_ok.cpp",
            "WriteStatus stage() { auto s = write_direct_file(); if (s == WriteStatus::enospc) return s; return write_buffered_file(); }\n",
        )
        assert not any(f.rule == "tier-enospc-buffered-fallback" for f in perf_lint.scan_file(p5_ok, root=root))

        # 6. tier-atomic-replace-no-dir-fsync
        p6_bad_fs = write_case(
            root,
            "src/core/os/fs.cpp",
            "void atomic_replace(const Path& a, const Path& b) { std::rename(a, b); }\n",
        )
        assert any(
            f.rule == "tier-atomic-replace-no-dir-fsync" for f in perf_lint.scan_file(p6_bad_fs, root=root)
        )
        p6_bad_tier = write_case(
            root,
            "src/tier/bad_rename.cpp",
            "void f() { std::filesystem::rename(a, b); }\n",
        )
        assert any(
            f.rule == "tier-atomic-replace-no-dir-fsync" for f in perf_lint.scan_file(p6_bad_tier, root=root)
        )

        # 7. tier-dma-missing-drain-guard
        p7_bad = write_case(
            root,
            "src/tier/bad_dma.cpp",
            "void f(Stream s) { copy_spans_d2h(dst, src, s); }\n",
        )
        assert any(f.rule == "tier-dma-missing-drain-guard" for f in perf_lint.scan_file(p7_bad, root=root))
        p7_ok = write_case(
            root,
            "src/tier/ok_dma.cpp",
            "void f(Stream s) { cuda::StreamDrain drain(s); copy_spans_d2h(dst, src, s); drain.disarm(); }\n",
        )
        assert not any(f.rule == "tier-dma-missing-drain-guard" for f in perf_lint.scan_file(p7_ok, root=root))

        # 8. tier-gpu-wait-before-host-read
        p8_bad = write_case(
            root,
            "src/tier/bad_wait.cpp",
            "bool restore_chunked(uint64_t id, Stream s) { wait_slot_locked(id, s); read_chunk(); return true; }\n",
        )
        assert any(f.rule == "tier-gpu-wait-before-host-read" for f in perf_lint.scan_file(p8_bad, root=root))
        p8_ok = write_case(
            root,
            "src/tier/ok_wait.cpp",
            "bool restore_chunked(uint64_t id, Stream s, bool requires_host_visible_sync) {\n"
            "  if (requires_host_visible_sync) sync_slot_locked(id); else wait_slot_locked(id, s);\n"
            "  read_chunk(); return true;\n"
            "}\n",
        )
        assert not any(f.rule == "tier-gpu-wait-before-host-read" for f in perf_lint.scan_file(p8_ok, root=root))

        # 9. tier-mmap-mutable-cache
        p9_bad = write_case(
            root,
            "src/tier/disk.cpp",
            "void f() { os::MappedFile m(p); (void)m; }\n",
        )
        assert any(f.rule == "tier-mmap-mutable-cache" for f in perf_lint.scan_file(p9_bad, root=root))


def test_c1a_family_collapse_rules() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. step-key-incomplete (custom GraphCache key + incomplete StepKey struct)
        p1_bad = write_case(
            root,
            "src/models/alpha/internal.h",
            "struct CustomKey { int rows; };\n"
            "model::GraphCache<CustomKey, std::monostate, 8> step_graphs_;\n",
        )
        assert any(f.rule == "step-key-incomplete" for f in perf_lint.scan_file(p1_bad, root=root))
        p1_bad2 = write_case(
            root,
            "src/models/common/bad_key.h",
            "struct StepKey { uint16_t bucket_rows = 0; };\n",
        )
        assert any(f.rule == "step-key-incomplete" for f in perf_lint.scan_file(p1_bad2, root=root))
        p1_ok = write_case(
            root,
            "src/models/alpha/ok_key.h",
            "cuda::GraphCache<nn::StepKey, std::monostate> step_graphs_{8};\n",
        )
        assert not any(f.rule == "step-key-incomplete" for f in perf_lint.scan_file(p1_ok, root=root))

        # 2. spill-window-unguarded
        p2_bad = write_case(
            root,
            "src/models/alpha/forward.cpp",
            "void f(SpillMoe* spill_moe, Stream s) { spill_moe->begin_window(s); spill_moe->after_graph_launch(s); }\n",
        )
        assert any(f.rule == "spill-window-unguarded" for f in perf_lint.scan_file(p2_bad, root=root))
        p2_ok = write_case(
            root,
            "src/models/common/step.cpp",
            "void f(SpillMoe* spill_moe, Stream s) { spill_moe->begin_window(s); spill_moe->after_graph_launch(s); }\n",
        )
        assert not any(f.rule == "spill-window-unguarded" for f in perf_lint.scan_file(p2_ok, root=root))

        # 3. family-pageable-slot-pages
        p3_bad = write_case(
            root,
            "src/models/alpha/batch.cpp",
            "void set_slot_pages(void* dst, std::span<const int32_t> page_ids, Stream s) {\n"
            "    CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), 16, cudaMemcpyHostToDevice, s));\n"
            "}\n",
        )
        assert any(f.rule == "family-pageable-slot-pages" for f in perf_lint.scan_file(p3_bad, root=root))
        p3_ok = write_case(
            root,
            "src/models/common/kv_lifecycle.cpp",
            "void set_slot_pages(void* dst, std::span<const int32_t> page_ids, Stream s) {\n"
            "    CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), 16, cudaMemcpyHostToDevice, s));\n"
            "}\n",
        )
        assert not any(f.rule == "family-pageable-slot-pages" for f in perf_lint.scan_file(p3_ok, root=root))

        # 4. loader-missing-drain
        p4_bad = write_case(
            root,
            "src/models/alpha/load.cpp",
            "void load() { cuda::DeviceBuffer tmp(1024); (void)tmp; }\n",
        )
        assert any(f.rule == "loader-missing-drain" for f in perf_lint.scan_file(p4_bad, root=root))
        p4_bad2 = write_case(
            root,
            "src/models/alpha/state.cpp",
            "struct SleepState { std::vector<int> sleep_backup; };\n",
        )
        assert any(f.rule == "loader-missing-drain" for f in perf_lint.scan_file(p4_bad2, root=root))
        p4_ok = write_case(
            root,
            "src/models/alpha/ok_load.cpp",
            "void load(models::Loader& ld) { ld.flush(); }\n",
        )
        assert not any(f.rule == "loader-missing-drain" for f in perf_lint.scan_file(p4_ok, root=root))

        # 5. graph-live-capture-post-seal
        p5_bad = write_case(
            root,
            "src/models/alpha/forward.cpp",
            "void step() { step_graphs_.prepare(0, [&] {}); }\n",
        )
        assert any(f.rule == "graph-live-capture-post-seal" for f in perf_lint.scan_file(p5_bad, root=root))
        p5_ok = write_case(
            root,
            "src/models/common/step.h",
            "void warm() { cache.prepare(0, [&] {}); }\n",
        )
        assert not any(f.rule == "graph-live-capture-post-seal" for f in perf_lint.scan_file(p5_ok, root=root))


def test_c1b_spec_drafter_rules() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. deferred-flush-unpinned-h2d
        p1_bad = write_case(
            root,
            "src/models/nemochonk/state.cpp",
            "void flush(cudaStream_t s) {\n"
            "    cudaMemcpyAsync(dst, &pending_gdn_commit_, sizeof(int), cudaMemcpyHostToDevice, s);\n"
            "    cudaMemcpyAsync(dst, pending_slots_.data(), 16, cudaMemcpyHostToDevice, s);\n"
            "}\n",
        )
        r1 = [f for f in perf_lint.scan_file(p1_bad, root=root) if f.rule == "deferred-flush-unpinned-h2d"]
        assert len(r1) == 2, f"expected 2 deferred-flush-unpinned-h2d findings, got {r1}"
        p1_ok = write_case(
            root,
            "src/models/common/pending_commits.cpp",
            "void flush(cudaStream_t s) {\n"
            "    cudaMemcpyAsync(dst, &pending_staging_, sizeof(int), cudaMemcpyHostToDevice, s);\n"
            "}\n",
        )
        assert not any(f.rule == "deferred-flush-unpinned-h2d" for f in perf_lint.scan_file(p1_ok, root=root))

        # 2. stale-slot-cap-literal
        p2_bad = write_case(
            root,
            "src/spec/mtp.cpp",
            'void f(int active_slots) {\n'
            '    if (active_slots > 16) perf::state().note("mtp_slots_exceeded_16: exceeded 16");\n'
            '}\n',
        )
        r2 = [f for f in perf_lint.scan_file(p2_bad, root=root) if f.rule == "stale-slot-cap-literal"]
        assert len(r2) == 2, f"expected 2 stale-slot-cap-literal findings, got {r2}"
        p2_ok = write_case(
            root,
            "src/spec/mtp.cpp",
            'void f(int active_slots) {\n'
            '    if (active_slots > k_mtp_max_batch_slots) perf::state().note("mtp_slots_cap");\n'
            '}\n',
        )
        assert not any(f.rule == "stale-slot-cap-literal" for f in perf_lint.scan_file(p2_ok, root=root))

        # 3. sparse-scratch-probe-list
        p3_bad = write_case(
            root,
            "src/models/qwen4/mtp/load.cpp",
            "void alloc() {\n"
            "    for (int m : {1, 2, 4, 8, 16, 32}) { (void)m; }\n"
            "    constexpr int probe_rows[] = {8, 16, 32};\n"
            "    (void)probe_rows;\n"
            "}\n",
        )
        r3 = [f for f in perf_lint.scan_file(p3_bad, root=root) if f.rule == "sparse-scratch-probe-list"]
        assert len(r3) == 2, f"expected 2 sparse-scratch-probe-list findings, got {r3}"
        p3_ok = write_case(
            root,
            "src/models/qwen4/mtp/load.cpp",
            "void alloc() {\n"
            "    for (int m : spec::mtp_kv_scratch_probe_tokens(128)) { (void)m; }\n"
            "    for (int b : k_mtp_batch_slot_buckets) { (void)b; }\n"
            "}\n",
        )
        assert not any(f.rule == "sparse-scratch-probe-list" for f in perf_lint.scan_file(p3_ok, root=root))


def test_wave5f2_pillar5_ratchets() -> None:
    # 1. spec-upward-include (positive + negative)
    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_spec_") as td:
        root = Path(td)
        bad = write_case(root, "src/spec/verify.cpp", '#include "models/common/model.h"\n')
        good = write_case(root, "src/spec/plan.cpp", '#include "nn/tensor.h"\n')
        assert [f.rule for f in perf_lint.scan_file(bad, root=root) if f.rule == "spec-upward-include"] == [
            "spec-upward-include"
        ]
        assert not [f for f in perf_lint.scan_file(good, root=root) if f.rule == "spec-upward-include"]

    # 2. cuda-ml-leak (positive + negative)
    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_cuda_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/cuda/vmm.cpp",
            '#include "nn/tensor.h"\n'
            '#include "models/common/model.h"\n'
            "void f(StepKey k, weights::Dense d) { (void)k; (void)d; }\n",
        )
        good = write_case(
            root,
            "src/cuda/heap.cpp",
            '#include "core/check.h"\n'
            '#include "mem/admission.h"\n'
            "void ok(int dev) { (void)dev; }\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "cuda-ml-leak"]
        assert len(hits) == 3, f"expected 3 cuda-ml-leak findings, got {hits}"
        assert not [f for f in perf_lint.scan_file(good, root=root) if f.rule == "cuda-ml-leak"]

    # 3. std-function-budget (positive + negative: zero-dirs, include/, repo-wide src/ cap)
    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_stdfn_") as td:
        root = Path(td)
        bad_model = write_case(root, "src/models/common/step.cpp", "std::function<void()> cb;\n")
        bad_cuda = write_case(root, "src/cuda/dma.cpp", "std::function<void()> cb;\n")
        bad_inc = write_case(root, "include/seppia/engine.h", "std::function<void()> cb;\n")
        ok_model = write_case(root, "src/models/common/ok.cpp", "FunctionRef<void()> cb;\n")
        ok_inc = write_case(root, "include/seppia/ok.h", "FunctionRef<void()> cb;\n")
        assert any(f.rule == "std-function-budget" for f in perf_lint.scan_file(bad_model, root=root))
        assert any(f.rule == "std-function-budget" for f in perf_lint.scan_file(bad_cuda, root=root))
        assert any(f.rule == "std-function-budget" for f in perf_lint.scan_file(bad_inc, root=root))
        assert not any(f.rule == "std-function-budget" for f in perf_lint.scan_file(ok_model, root=root))
        assert not any(f.rule == "std-function-budget" for f in perf_lint.scan_file(ok_inc, root=root))

    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_stdfn_cap_") as td:
        root = Path(td)
        # 10 occurrences in src/core/ exceeds STD_FUNCTION_SRC_BUDGET (9)
        write_case(
            root,
            "src/core/many.h",
            "".join(f"using F{i} = std::function<void()>;\n" for i in range(perf_lint.STD_FUNCTION_SRC_BUDGET + 1)),
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        assert any(f.rule == "std-function-budget" for f in findings), findings

    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_stdfn_okcap_") as td:
        root = Path(td)
        write_case(
            root,
            "src/core/few.h",
            "".join(f"using F{i} = std::function<void()>;\n" for i in range(perf_lint.STD_FUNCTION_SRC_BUDGET)),
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        assert not any(f.rule == "std-function-budget" for f in findings), findings

    # 4. no-public-header-throw-validator (positive + negative)
    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_throw_") as td:
        root = Path(td)
        bad_hdr = write_case(
            root,
            "include/seppia/engine.h",
            "inline void validate(int x) { if (x < 0) throw std::invalid_argument(\"bad\"); }\n",
        )
        bad_kv = write_case(
            root,
            "include/seppia/kv.h",
            "inline void a() { throw 1; }\ninline void b() { throw 2; }\n",
        )
        assert len([f for f in perf_lint.scan_file(bad_hdr, root=root) if f.rule == "no-public-header-throw-validator"]) == 1
        assert len([f for f in perf_lint.scan_file(bad_kv, root=root) if f.rule == "no-public-header-throw-validator"]) == 1
        ok_hdr = write_case(root, "include/seppia/types.h", "inline int add(int a, int b) noexcept { return a + b; }\n")
        ok_kv = write_case(root, "include/seppia/kv.h", "inline void a() { throw std::invalid_argument(\"bad\"); }\n")
        assert not any(f.rule == "no-public-header-throw-validator" for f in perf_lint.scan_file(ok_hdr, root=root))
        assert not any(f.rule == "no-public-header-throw-validator" for f in perf_lint.scan_file(ok_kv, root=root))

    # 5. no-duplicate-capture-mode-guard (positive + negative)
    with tempfile.TemporaryDirectory(prefix="perf_lint_w5_capmode_") as td:
        root = Path(td)
        bad_pdl = write_case(
            root,
            "src/kernels/common/pdl.cuh",
            "void q() { cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed; cudaThreadExchangeStreamCaptureMode(&m); }\n",
        )
        ok_stream = write_case(
            root,
            "src/cuda/stream.h",
            "void q() { cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed; cudaThreadExchangeStreamCaptureMode(&m); }\n",
        )
        assert len([f for f in perf_lint.scan_file(bad_pdl, root=root) if f.rule == "no-duplicate-capture-mode-guard"]) == 1
        assert not any(f.rule == "no-duplicate-capture-mode-guard" for f in perf_lint.scan_file(ok_stream, root=root))
        ok_pdl = write_case(
            root,
            "src/kernels/common/pdl.cuh",
            "void q() { seppia::cuda::CaptureModeScope guard(cudaStreamCaptureModeRelaxed); }\n",
        )
        assert not any(f.rule == "no-duplicate-capture-mode-guard" for f in perf_lint.scan_file(ok_pdl, root=root))


def test_alloc_inside_not_measuring() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_measure_exec_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/inkling2/forward.cpp",
            "\n".join(
                [
                    "void f(nn::Ctx& c, bool paged) {",
                    "    if (!c.is_measuring()) {",
                    "        auto gk = c.alloc_ws(1024);",
                    "        if (paged) {",
                    "            auto gv = c.alloc<float>(8, 8);",
                    "        }",
                    "    }",
                    "    if (!c.is_measuring()) (void)c.alloc_bytes(64);",
                    "    if (!c.is_measuring()) do_launch();",
                    "    auto safe_after_single = c.alloc<int32_t>(4, 1);",
                    "    if (!c.is_measuring()) { do_launch(); } else { auto ok_else = c.alloc_ws(64); }",
                    "    if (c.is_measuring()) { auto ok_meas = c.alloc_ws(64); }",
                    "    if (!c.is_measuring()) {",
                    "        nn::Ctx sub = nn::Ctx::measure();",
                    "        auto ok_sub = sub.alloc_ws(64);",
                    "    }",
                    "}",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(bad, root=root) if f.rule == "alloc-inside-not-measuring"]
        assert [f.line for f in hits] == [3, 5, 8], f"expected lines [3, 5, 8], got {hits}"

        bad_nn = write_case(
            root,
            "src/nn/attn.cpp",
            "void g(nn::Ctx& ctx) { if (flag && !ctx.is_measuring()) { auto x = ctx.alloc_ws(32); } }\n",
        )
        nn_hits = [f for f in perf_lint.scan_file(bad_nn, root=root) if f.rule == "alloc-inside-not-measuring"]
        assert [f.line for f in nn_hits] == [1], f"expected [1], got {nn_hits}"


def test_live_repo_clean() -> None:
    findings, counts = perf_lint.scan_tree(perf_lint.ROOT)
    assert not findings, f"live repo has perf_lint findings: {findings}"
    assert all(v > 0 for v in counts.values()), f"expected non-zero category counts, got {counts}"


def main() -> int:
    test_note_shadowing_scans_unmasked_strings()
    test_raw_seppia_perf_log()
    test_comment_and_string_masking_bypasses_fixed()
    test_hot_sync_memcpy_and_memset()
    test_unchecked_cuda_and_null_host_func()
    test_sticky_pin_narrow_io_and_opt_data()
    test_family_kernel_dir()
    test_engine_loop_and_is_kernel_coverage()
    test_perf_lint_pdl_noncoherent_ldg()
    test_cuda_coherence_and_tok_gather_rules()
    test_model_fastpath_contract_rules()
    test_sys_mapped_host_coherence_rules()
    test_model_leak_muse_and_shared_layers()
    test_model_subdir_hot_paths()
    test_dispatch_monotonicity_rules()
    test_silent_skip_test_loop_rules()
    test_wave_u_contract_rules()
    test_wave_r3_graph_fallback_and_family_perf_gates()
    test_raw_mem_get_info_guardrail()
    test_static_gpu_buffer_rule()
    test_pp_branch_header_and_launch_dense_pdl()
    test_s1_raw_device_vram_info()
    test_s2_raw_ram_available_bytes()
    test_s3_arena_double_peak_assign()
    test_s4_discarded_raii_guard()
    test_s5_drafter_missing_clear_caches()
    test_s6_wddm_compile_time_windows()
    test_s7_graph_clear_missing_stream()
    test_s8_seppia_check_host_memory()
    test_s9_fatal_cuda_error_completeness()
    test_s10_verify_inside_exhausted_catch()
    test_s11_zero_shortfall_collapse()
    test_s12_zero_floor_vram_query_and_nn_static_gpu_buffer()
    test_raw_memcpy_batch()
    test_unchecked_json_parse()
    test_empty_tree_fails_closed()
    test_dynamic_runtime_families_model_leak()
    test_serve_env_leak()
    test_c2a_device_dma_doorbell_rules()
    test_c2b_capacity_os_mem_rules()
    test_c4a_sync_pdl_l2_rules()
    test_c4b_numerics_quant_switch_rules()
    test_c3_kv_tier_rules()
    test_c1a_family_collapse_rules()
    test_c1b_spec_drafter_rules()
    test_wave5f2_pillar5_ratchets()
    test_alloc_inside_not_measuring()
    test_live_repo_clean()
    print("PASS test_perf_lint (46/46)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
