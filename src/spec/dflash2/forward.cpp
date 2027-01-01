#include "spec/dflash2/dflash2.h"
#include "spec/plan.h"
#include "spec/suffix.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "mem/admission.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace seppia::spec::dflash2 {
namespace {

constexpr int k_suffix_t1_min_len = 8;

struct DraftStepSpec {
    int valid_vocab = 0;
    int global_valid_vocab = 0;
    const int32_t* row_map_dev = nullptr;
    const int32_t* strip_map_dev = nullptr;
    int map_strips = 0;
    const void* compact_q4_dev = nullptr;
    int compact_q4_prefix_vocab = 0;
    int max_tokens = 0;
    bool tree_mode = false;
    int tree_target_nodes = 0;
    int batch_num_slots = 0;
    int batch_block_size = 0;
    const __nv_bfloat16* embed_stage_dev = nullptr;
    int ring_slots = 0;
    std::span<const int> layer_ring_slots;
    float min_confidence = 0.0f;
    weights::Dense pred_codebook{};
    weights::Dense succ_codebook{};
    DeviceParams* params = nullptr;
    BatchDeviceParams* batch_params = nullptr;
};

constexpr int pick_commit_proj_bucket(int rows, int max_rows) noexcept {
    constexpr std::array<int, 11> k_buckets = {4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128};
    for (int b : k_buckets) {
        if (rows <= b && b <= max_rows) return b;
    }
    return max_rows;
}

template <class Fn>
void for_each_shortlist_tier(int tier_count, bool& warm_middle, Stream stream, Fn&& fn) {
    for (int t = 0; t < tier_count; ++t) {
        if (!is_boundary_shortlist_tier(t, tier_count)) continue;
        fn(t);
    }
    if (!warm_middle) return;
    for (int t = 0; t < tier_count; ++t) {
        if (is_boundary_shortlist_tier(t, tier_count)) continue;
        try {
            fn(t);
        } catch (const mem::Exhausted&) {
            cuda::trim_device_mem_pools(stream);
            perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
            warm_middle = false;
            break;
        }
    }
}

weights::Dense dispatch_weight(weights::Dense w) noexcept {
    alignas(256) static constexpr std::byte k_aligned[256]{};
    if (!w.data) {
        w.data = k_aligned;
        if (!w.scales && weights::format_spec(w.format).needs_scales) w.scales = k_aligned;
    }
    return w;
}

bool can_fp8_a16_forward(const nn::Linear& lin, int rows) noexcept {
    if (rows <= 0 || lin.has_bias() || lin.w.format != weights::QuantFormat::fp8) return false;
    const int slice = std::min(rows, seppia::kernels::dense::k_fp8_a16_max_m);
    return seppia::kernels::dense::supports_fp8_a16(dispatch_weight(lin.w), slice);
}

void fp8_a16_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                     nn::Tensor<__nv_bfloat16> y) {
    const gpu::Facts measure_facts{};
    const gpu::Facts& facts = lin.facts != nullptr ? *lin.facts : measure_facts;
    const int max_strip = seppia::kernels::dense::k_fp8_a16_max_m;
    const int strip_m = std::min(x.rows, max_strip);
    const std::size_t ws_bytes =
        seppia::kernels::dense::fp8_a16_scratch_bytes(lin.w.rows, lin.w.cols, strip_m, facts);
    auto ws_sc = c.scope();
    auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : nn::Workspace{};
    const seppia::kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
    if (!c.is_measuring()) {
        SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                     "dflash2::fp8_a16_forward: missing gpu facts/paths");
        for (int off = 0; off < x.rows; off += max_strip) {
            const int m = std::min(max_strip, x.rows - off);
            seppia::kernels::dense::fp8_a16_bf16(
                x.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(x.cols), m, lin.w,
                y.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(y.cols), y.cols,
                fws, *lin.facts, *lin.paths, c.stream);
        }
    }
}

int dequant_strip_rows(int rows, int cols) noexcept {
    constexpr std::size_t k_dequant_tile_budget_bytes = std::size_t{16} << 20;
    const std::size_t bf16_row_bytes =
        static_cast<std::size_t>(std::max(1, cols)) * sizeof(uint16_t);
    const int raw_dq_rows =
        static_cast<int>(std::max<std::size_t>(128, k_dequant_tile_budget_bytes / bf16_row_bytes));
    return std::min(rows, std::max(128, (raw_dq_rows / 128) * 128));
}

bool is_compact_quant_linear(const nn::Linear& lin) noexcept {
    return !lin.has_bias() &&
           (lin.w.format == weights::QuantFormat::nvfp4 ||
            (!seppia::kernels::dense::is_native_format(lin.w.format) &&
             lin.w.format != weights::QuantFormat::int4 &&
             lin.w.format != weights::QuantFormat::exl3));
}

void stripped_dequant_linear_forward(const nn::Linear& lin, nn::Ctx& c,
                                     nn::Tensor<const __nv_bfloat16> x,
                                     nn::Tensor<__nv_bfloat16> y) {
    const int rows = lin.out_features();
    const int cols = lin.in_features();
    const int strip_rows = dequant_strip_rows(rows, cols);
    auto scope = c.scope();
    auto w_dq = c.alloc<__nv_bfloat16>(strip_rows, cols);
    auto bws = c.alloc_ws(k_blas_ws_bytes);
    if (!c.is_measuring()) {
        const gpu::PrefillGemmPath gemm_path =
            lin.paths ? lin.paths->prefill_gemm : gpu::PrefillGemmPath::heuristic;
        const int sms = lin.facts ? lin.facts->sms : 0;
        for (int r_off = 0; r_off < rows; r_off += strip_rows) {
            const int r_chunk = std::min(strip_rows, rows - r_off);
            const auto sub = weights::slice_rows(lin.w, r_off, r_chunk);
            SEPPIA_CHECK(sub.has_value(),
                         "dflash2::stripped_dequant_linear_forward: failed to slice rows");
            seppia::kernels::dense::dequant_rows(*sub, w_dq.data, c.stream);
            seppia::kernels::blas::bf16_gemm(x.data, cols, w_dq.data, cols, y.data + r_off, y.cols,
                                             false, x.rows, r_chunk, cols, bws.data, bws.bytes,
                                             c.stream, gemm_path, sms);
        }
    }
}

bool can_linear_forward_bg(const nn::Linear& lin, int rows,
                           bool require_pointers = true) noexcept {
    return can_bg_ctx_proj_weight(lin.w, lin.has_bias(), rows, require_pointers);
}

void linear_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y) {
    if (!lin.has_bias() &&
        kernels::supports_int4_gemv(lin.w, std::min(x.rows, k_max_batch_draft_rows))) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_forward: missing gpu facts/paths");
            for (int off = 0; off < x.rows; off += k_max_batch_draft_rows) {
                const int m = std::min(k_max_batch_draft_rows, x.rows - off);
                kernels::int4_gemv_bf16(
                    x.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(x.cols), m,
                    lin.w,
                    y.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(y.cols),
                    false, *lin.facts, *lin.paths, c.stream);
            }
        }
        return;
    }
    if (can_fp8_a16_forward(lin, x.rows)) {
        fp8_a16_forward(lin, c, x, y);
        return;
    }
    const int nvfp4_native_max_m =
        (lin.w.act.prefill == weights::ActMode::a16) ? 128 : seppia::kernels::dense::k_mx_mma_max_m;
    if (!lin.has_bias() && lin.w.format == weights::QuantFormat::nvfp4 &&
        x.rows <= nvfp4_native_max_m) {
        const int strip_m = std::min(x.rows, seppia::kernels::dense::k_mx_mma_max_m);
        if (lin.facts != nullptr && lin.paths != nullptr &&
            seppia::kernels::dense::supports_block_gemm_120a(dispatch_weight(lin.w), x.rows,
                                                             *lin.facts, *lin.paths)) {
            auto scope = c.scope();
            const std::size_t bg_bytes =
                seppia::kernels::dense::block_gemm_120a_scratch_bytes(lin.w, x.rows);
            auto bg_ws = bg_bytes > 0 ? c.alloc_ws(bg_bytes) : nn::Workspace{};
            if (!c.is_measuring()) {
                seppia::kernels::dense::block_gemm_120a(x.data, x.rows, lin.w, y.data, bg_ws.data,
                                                        bg_ws.bytes, *lin.facts, *lin.paths,
                                                        c.stream);
            }
            return;
        }
        if (lin.facts != nullptr && lin.paths != nullptr &&
            seppia::kernels::dense::supports_mx_mma(dispatch_weight(lin.w), strip_m, *lin.facts,
                                                    *lin.paths)) {
            auto scope = c.scope();
            const std::size_t mx_bytes = seppia::kernels::dense::mx_mma_scratch_bytes(
                lin.out_features(), lin.in_features(), strip_m, *lin.facts);
            auto mx_ws = mx_bytes > 0 ? c.alloc_ws(mx_bytes) : nn::Workspace{};
            if (!c.is_measuring()) {
                const seppia::kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                for (int off = 0; off < x.rows; off += strip_m) {
                    const int m = std::min(strip_m, x.rows - off);
                    seppia::kernels::dense::mx_mma_bf16(
                        x.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(x.cols),
                        m, lin.w,
                        y.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(y.cols),
                        *lin.facts, *lin.paths, c.stream, mws);
                }
            }
            return;
        }
        if (c.is_measuring() && lin.facts == nullptr) {
            auto mx_m_sc = c.scope();
            gpu::Facts mf{};
            mf.sms = 188;
            const std::size_t mx_bytes = seppia::kernels::dense::mx_mma_scratch_bytes(
                lin.out_features(), lin.in_features(), strip_m, mf);
            if (mx_bytes > 0) (void)c.alloc_ws(mx_bytes);
        }
        stripped_dequant_linear_forward(lin, c, x, y);
        return;
    }
    if (!lin.has_bias() && !seppia::kernels::dense::is_native_format(lin.w.format) &&
        lin.w.format != weights::QuantFormat::int4 && lin.w.format != weights::QuantFormat::exl3) {
        const int strip_m = std::min(x.rows, seppia::kernels::dense::k_max_decode_m);
        if (x.rows <= k_max_batch_draft_rows &&
            seppia::kernels::dense::supports_gemv(lin.w, strip_m)) {
            if (!c.is_measuring()) {
                SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                             "dflash2::linear_forward: missing gpu facts/paths");
                for (int off = 0; off < x.rows; off += strip_m) {
                    const int m = std::min(strip_m, x.rows - off);
                    seppia::kernels::dense::gemv_bf16(
                        x.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(x.cols),
                        m, lin.in_features(), lin.w,
                        y.data + static_cast<std::size_t>(off) * static_cast<std::size_t>(y.cols),
                        *lin.facts, *lin.paths, c.stream, {}, c.q8_ws);
                }
            }
            return;
        }
        stripped_dequant_linear_forward(lin, c, x, y);
        return;
    }
    if (!lin.has_bias() && x.rows > seppia::kernels::dense::k_max_batch_decode_m &&
        (lin.w.format == weights::QuantFormat::int8 || lin.w.format == weights::QuantFormat::fp8)) {
        const std::size_t bf16_bytes = static_cast<std::size_t>(lin.out_features()) *
                                       static_cast<std::size_t>(lin.in_features()) *
                                       sizeof(uint16_t);
        if (bf16_bytes > (std::size_t{16} << 20)) {
            stripped_dequant_linear_forward(lin, c, x, y);
            return;
        }
    }
    lin.forward(c, x, y);
}

void linear_forward_bg(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> y) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_forward_bg: missing gpu facts/paths");
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, y.data, false, *lin.facts, *lin.paths,
                                    c.stream);
        }
        return;
    }
    if (can_fp8_a16_forward(lin, x.rows)) {
        fp8_a16_forward(lin, c, x, y);
        return;
    }
    linear_forward(lin, c, x, y);
}

void linear_add_to(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                   nn::Tensor<__nv_bfloat16> h) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_add_to: missing gpu facts/paths");
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, h.data, true, *lin.facts, *lin.paths,
                                    c.stream);
        }
        return;
    }
    if (is_compact_quant_linear(lin)) {
        auto scope = c.scope();
        auto tmp = c.alloc<__nv_bfloat16>(x.rows, lin.out_features());
        linear_forward(lin, c, x, tmp);
        if (!c.is_measuring()) {
            seppia::kernels::norm::add_inplace(h.data, tmp.data, h.numel(), c.stream);
        }
        return;
    }
    lin.add_to(c, x, h);
}

void project_qkv_packed(const LayerWeights& ly, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                        nn::Tensor<__nv_bfloat16> qkv, int q_dim, int kv_dim) {
    if (!ly.has_split_qkv()) {
        linear_forward(ly.qkv_proj, c, x, qkv);
        return;
    }
    auto scope = c.scope();
    auto q_tmp = c.alloc<__nv_bfloat16>(x.rows, q_dim);
    auto k_tmp = c.alloc<__nv_bfloat16>(x.rows, kv_dim);
    auto v_tmp = c.alloc<__nv_bfloat16>(x.rows, kv_dim);
    linear_forward(ly.q_proj, c, x, q_tmp);
    linear_forward(ly.k_proj, c, x, k_tmp);
    linear_forward(ly.v_proj, c, x, v_tmp);
    if (!c.is_measuring()) {
        const std::size_t dst_pitch =
            static_cast<std::size_t>(q_dim + 2 * kv_dim) * sizeof(__nv_bfloat16);
        const std::size_t q_bytes = static_cast<std::size_t>(q_dim) * sizeof(__nv_bfloat16);
        const std::size_t kv_bytes = static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpy2DAsync(qkv.data, dst_pitch, q_tmp.data, q_bytes, q_bytes,
                                     static_cast<std::size_t>(x.rows), cudaMemcpyDeviceToDevice,
                                     c.stream));
        CUDA_CHECK(cudaMemcpy2DAsync(qkv.data + q_dim, dst_pitch, k_tmp.data, kv_bytes, kv_bytes,
                                     static_cast<std::size_t>(x.rows), cudaMemcpyDeviceToDevice,
                                     c.stream));
        CUDA_CHECK(cudaMemcpy2DAsync(qkv.data + q_dim + kv_dim, dst_pitch, v_tmp.data, kv_bytes,
                                     kv_bytes, static_cast<std::size_t>(x.rows),
                                     cudaMemcpyDeviceToDevice, c.stream));
    }
}

void project_kv_packed(const LayerWeights& ly, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> kv, int kv_dim, bool bg = false) {
    if (!ly.has_split_qkv()) {
        if (bg) linear_forward_bg(ly.kv_proj, c, x, kv);
        else linear_forward(ly.kv_proj, c, x, kv);
        return;
    }
    auto scope = c.scope();
    auto k_tmp = c.alloc<__nv_bfloat16>(x.rows, kv_dim);
    auto v_tmp = c.alloc<__nv_bfloat16>(x.rows, kv_dim);
    if (bg) {
        linear_forward_bg(ly.k_proj, c, x, k_tmp);
        linear_forward_bg(ly.v_proj, c, x, v_tmp);
    } else {
        linear_forward(ly.k_proj, c, x, k_tmp);
        linear_forward(ly.v_proj, c, x, v_tmp);
    }
    if (!c.is_measuring()) {
        const std::size_t dst_pitch =
            static_cast<std::size_t>(2 * kv_dim) * sizeof(__nv_bfloat16);
        const std::size_t kv_bytes = static_cast<std::size_t>(kv_dim) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpy2DAsync(kv.data, dst_pitch, k_tmp.data, kv_bytes, kv_bytes,
                                     static_cast<std::size_t>(x.rows), cudaMemcpyDeviceToDevice,
                                     c.stream));
        CUDA_CHECK(cudaMemcpy2DAsync(kv.data + kv_dim, dst_pitch, v_tmp.data, kv_bytes, kv_bytes,
                                     static_cast<std::size_t>(x.rows), cudaMemcpyDeviceToDevice,
                                     c.stream));
    }
}

void mlp_run(const nn::Mlp& mlp, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
             nn::Tensor<__nv_bfloat16> out, bool add_to_out) {
    const int inter = mlp.hidden_features();
    if (mlp.is_split_gate() && mlp.act == Activation::swiglu &&
        (is_compact_quant_linear(mlp.fc1) || is_compact_quant_linear(mlp.up))) {
        auto scope = c.scope();
        auto gate_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
        {
            auto up_scope = c.scope();
            auto up_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
            linear_forward(mlp.fc1, c, x, gate_buf);
            linear_forward(mlp.up, c, x, up_buf);
            if (!c.is_measuring()) {
                seppia::kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                                    gate_buf.numel(), c.stream);
            }
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, gate_buf, out);
        else linear_forward(mlp.fc2, c, gate_buf, out);
        return;
    }
    if (!mlp.is_split_gate() && mlp.act == Activation::swiglu && !mlp.fc1.has_bias() &&
        kernels::supports_int4_gemv_swiglu(mlp.fc1.w, x.rows)) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
        if (!c.is_measuring()) {
            SEPPIA_CHECK(mlp.fc1.facts != nullptr && mlp.fc1.paths != nullptr,
                         "dflash2::mlp_run: missing gpu facts/paths");
            kernels::int4_gemv_swiglu_bf16(x.data, x.rows, mlp.fc1.w, act_buf.data, *mlp.fc1.facts,
                                           *mlp.fc1.paths, c.stream);
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    if (!mlp.is_split_gate() && mlp.act == Activation::swiglu && !mlp.fc1.has_bias() &&
        seppia::kernels::dense::is_native_format(mlp.fc1.w.format) &&
        mlp.fc1.w.rows == 2 * inter && x.rows >= 1 &&
        x.rows <= seppia::kernels::dense::k_max_batch_decode_m && (mlp.fc1.w.cols & 255) == 0) {
        const auto w_gate = weights::slice_rows(mlp.fc1.w, 0, inter, c.is_measuring());
        const auto w_up = weights::slice_rows(mlp.fc1.w, inter, inter, c.is_measuring());
        if (w_gate && w_up && seppia::kernels::dense::supports_gemv_swiglu(
                                  dispatch_weight(*w_gate), dispatch_weight(*w_up), x.rows)) {
            auto scope = c.scope();
            auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
            if (!c.is_measuring()) {
                SEPPIA_CHECK(mlp.fc1.facts != nullptr && mlp.fc1.paths != nullptr,
                             "dflash2::mlp_run: missing gpu facts/paths");
                seppia::kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, x.rows, mlp.fc1.in_features(), *w_gate, *w_up, act_buf.data,
                    *mlp.fc1.facts, *mlp.fc1.paths, c.stream, 0, -1, c.q8_ws);
            }
            if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
            else linear_forward(mlp.fc2, c, act_buf, out);
            return;
        }
    }
    const bool fast_fc1 = !mlp.is_split_gate() && mlp.act == Activation::swiglu &&
                          (kernels::supports_int4_gemv(mlp.fc1.w, x.rows) ||
                           seppia::kernels::dense::supports_gemv(mlp.fc1.w, x.rows) ||
                           is_compact_quant_linear(mlp.fc1));
    if (fast_fc1) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, inter);
        {
            auto fc1_scope = c.scope();
            auto fc1_out = c.alloc<__nv_bfloat16>(x.rows, mlp.fc1.out_features());
            linear_forward(mlp.fc1, c, x, fc1_out);
            if (!c.is_measuring()) {
                seppia::kernels::norm::swiglu(fc1_out.data, act_buf.data, x.rows, inter, c.stream);
            }
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    if (add_to_out) mlp.add_to(c, x, out);
    else mlp.forward(c, x, out);
}

void emit_dense_head_topk(nn::Ctx& c, const nn::LmHead& lm_head, const weights::Dense& hw,
                          nn::Tensor<const __nv_bfloat16> pred_hidden, int valid_vocab, int top_k,
                          float output_multiplier, float pre_cap, int32_t* cand_ids,
                          float* unary_logits) {
    const int num_pred = pred_hidden.rows;
    const int hidden = pred_hidden.cols;
    weights::Dense pruned_hw = hw;
    if (valid_vocab < pruned_hw.rows) pruned_hw.rows = valid_vocab;
    const int gemv_strip = std::min(num_pred, seppia::kernels::dense::k_max_decode_m);
    const int mx_strip = std::min({num_pred, 16, seppia::kernels::dense::k_mx_mma_max_m});
    const auto hidden_u = static_cast<std::size_t>(hidden);
    const auto top_k_u = static_cast<std::size_t>(top_k);
    const bool can_gemv = seppia::kernels::dense::supports_gemv(pruned_hw, gemv_strip);
    const bool can_mx_head =
        !can_gemv && lm_head.facts != nullptr && lm_head.paths != nullptr &&
        seppia::kernels::dense::supports_mx_mma(dispatch_weight(pruned_hw), mx_strip,
                                                *lm_head.facts, *lm_head.paths);
    if (can_gemv) {
        auto logits = c.alloc<float>(gemv_strip, pruned_hw.rows);
        auto stage_vals = c.alloc<float>(gemv_strip, k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(gemv_strip, k_topk_chunks * top_k);
        if (c.is_measuring()) return;
        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
            const int chunk = std::min(gemv_strip, num_pred - m_off);
            seppia::kernels::dense::gemv(
                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, chunk, hidden,
                pruned_hw, logits.data, *lm_head.facts, *lm_head.paths, c.stream, c.q8_ws);
            kernels::topk_candidates(
                logits.data, chunk, valid_vocab, logits.cols, top_k, output_multiplier, pre_cap,
                stage_vals.data, stage_ids.data,
                cand_ids + static_cast<std::size_t>(m_off) * top_k_u,
                unary_logits + static_cast<std::size_t>(m_off) * top_k_u, c.stream, hw.row_map);
        }
        return;
    }
    if (can_mx_head) {
        auto logits = c.alloc<float>(mx_strip, pruned_hw.rows);
        auto stage_vals = c.alloc<float>(mx_strip, k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(mx_strip, k_topk_chunks * top_k);
        auto y_bf16 = c.alloc<__nv_bfloat16>(mx_strip, pruned_hw.rows);
        const std::size_t mx_ws_bytes = seppia::kernels::dense::mx_mma_scratch_bytes(
            pruned_hw.rows, hidden, mx_strip, *lm_head.facts, false);
        auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : nn::Workspace{};
        if (c.is_measuring()) return;
        const seppia::kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
        for (int m_off = 0; m_off < num_pred; m_off += mx_strip) {
            const int chunk = std::min(mx_strip, num_pred - m_off);
            seppia::kernels::dense::mx_mma_bf16(
                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, chunk, pruned_hw,
                y_bf16.data, *lm_head.facts, *lm_head.paths, c.stream, mws);
            seppia::kernels::norm::bf16_to_f32(
                y_bf16.data, logits.data,
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(pruned_hw.rows),
                c.stream);
            kernels::topk_candidates(
                logits.data, chunk, valid_vocab, logits.cols, top_k, output_multiplier, pre_cap,
                stage_vals.data, stage_ids.data,
                cand_ids + static_cast<std::size_t>(m_off) * top_k_u,
                unary_logits + static_cast<std::size_t>(m_off) * top_k_u, c.stream, hw.row_map);
        }
        return;
    }

    if (c.is_measuring() && lm_head.facts == nullptr &&
        (pruned_hw.format == weights::QuantFormat::bf16 ||
         pruned_hw.format == weights::QuantFormat::nvfp4 ||
         pruned_hw.format == weights::QuantFormat::mxfp8 ||
         pruned_hw.format == weights::QuantFormat::mxfp8_block32 ||
         pruned_hw.format == weights::QuantFormat::fp8_block)) {
        auto mx_m_sc = c.scope();
        (void)c.alloc<float>(mx_strip, pruned_hw.rows);
        (void)c.alloc<float>(mx_strip, k_topk_chunks * top_k);
        (void)c.alloc<int32_t>(mx_strip, k_topk_chunks * top_k);
        (void)c.alloc<__nv_bfloat16>(mx_strip, pruned_hw.rows);
        gpu::Facts mf{};
        mf.sms = 188;
        const std::size_t mx_ws_bytes = seppia::kernels::dense::mx_mma_scratch_bytes(
            pruned_hw.rows, hidden, mx_strip, mf, false);
        if (mx_ws_bytes > 0) (void)c.alloc_ws(mx_ws_bytes);
    }

    auto logits = c.alloc<float>(gemv_strip, pruned_hw.rows);
    auto stage_vals = c.alloc<float>(gemv_strip, k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(gemv_strip, k_topk_chunks * top_k);
    const bool need_dequant =
        pruned_hw.format != weights::QuantFormat::bf16 || pruned_hw.row_map != nullptr;
    const int dq_strip_rows = dequant_strip_rows(pruned_hw.rows, pruned_hw.cols);
    weights::Dense slice_probe = pruned_hw;
    if (c.is_measuring()) slice_probe.data = nullptr;
    const bool can_strip_dequant =
        need_dequant && pruned_hw.rows > dq_strip_rows &&
        (pruned_hw.row_map != nullptr ||
         weights::slice_rows(slice_probe, 0, dq_strip_rows, true).has_value());
    const int alloc_dq_rows = can_strip_dequant ? dq_strip_rows : pruned_hw.rows;
    auto w_dq = need_dequant ? c.alloc<__nv_bfloat16>(alloc_dq_rows, pruned_hw.cols)
                             : nn::Tensor<__nv_bfloat16>{};
    auto bws = c.alloc_ws(k_blas_ws_bytes);
    if (c.is_measuring()) return;

    if (!need_dequant) {
        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
            const int chunk = std::min(gemv_strip, num_pred - m_off);
            seppia::kernels::blas::bf16_gemm(
                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, hidden,
                pruned_hw.data, hidden, logits.data, pruned_hw.rows, true, chunk, pruned_hw.rows,
                hidden, bws.data, bws.bytes, c.stream, lm_head.paths->prefill_gemm,
                lm_head.facts->sms);
            kernels::topk_candidates(
                logits.data, chunk, valid_vocab, logits.cols, top_k, output_multiplier, pre_cap,
                stage_vals.data, stage_ids.data,
                cand_ids + static_cast<std::size_t>(m_off) * top_k_u,
                unary_logits + static_cast<std::size_t>(m_off) * top_k_u, c.stream, hw.row_map);
        }
        return;
    }

    if (can_strip_dequant) {
        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
            const int chunk = std::min(gemv_strip, num_pred - m_off);
            const __nv_bfloat16* x_ptr =
                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u;
            for (int v_off = 0; v_off < pruned_hw.rows; v_off += dq_strip_rows) {
                const int v_chunk = std::min(dq_strip_rows, pruned_hw.rows - v_off);
                weights::Dense sub = pruned_hw;
                if (pruned_hw.row_map != nullptr) {
                    sub.rows = v_chunk;
                    sub.row_map = pruned_hw.row_map + v_off;
                } else {
                    const auto sliced = weights::slice_rows(pruned_hw, v_off, v_chunk);
                    SEPPIA_CHECK(sliced.has_value(),
                                 "dflash2: failed to slice lm_head rows for dequant");
                    sub = *sliced;
                }
                seppia::kernels::dense::dequant_rows(sub, w_dq.data, c.stream);
                seppia::kernels::blas::bf16_gemm(
                    x_ptr, hidden, w_dq.data, hidden, logits.data + v_off, pruned_hw.rows, true,
                    chunk, v_chunk, hidden, bws.data, bws.bytes, c.stream,
                    lm_head.paths->prefill_gemm, lm_head.facts->sms);
            }
            kernels::topk_candidates(
                logits.data, chunk, valid_vocab, logits.cols, top_k, output_multiplier, pre_cap,
                stage_vals.data, stage_ids.data,
                cand_ids + static_cast<std::size_t>(m_off) * top_k_u,
                unary_logits + static_cast<std::size_t>(m_off) * top_k_u, c.stream, hw.row_map);
        }
        return;
    }

    seppia::kernels::dense::dequant_rows(pruned_hw, w_dq.data, c.stream);
    for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
        const int chunk = std::min(gemv_strip, num_pred - m_off);
        seppia::kernels::blas::bf16_gemm(
            pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, hidden, w_dq.data,
            hidden, logits.data, pruned_hw.rows, true, chunk, pruned_hw.rows, hidden, bws.data,
            bws.bytes, c.stream, lm_head.paths->prefill_gemm, lm_head.facts->sms);
        kernels::topk_candidates(logits.data, chunk, valid_vocab, logits.cols, top_k,
                                 output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                 cand_ids + static_cast<std::size_t>(m_off) * top_k_u,
                                 unary_logits + static_cast<std::size_t>(m_off) * top_k_u, c.stream,
                                 hw.row_map);
    }
}

void run_draft_graph(const Config& cfg, const WeightSet& w, const nn::Embedding& embed,
                     const nn::LmHead& lm_head, const DraftStepSpec& v, nn::Ctx& c) {
    const bool batched = (v.batch_params != nullptr);
    const int num_slots = batched ? v.batch_num_slots : 1;
    const int blk = batched ? v.batch_block_size : cfg.block_size;
    const int total_rows = num_slots * blk;
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_group = cfg.conv_group_size;
    const int conv_proj_out = cfg.conv_proj_out();
    const int conv_side_off = conv_taps * cfg.conv_num_groups();
    const int base_pred_per_slot =
        batched ? (blk - 1) : ((v.max_tokens > 0) ? v.max_tokens : cfg.num_draft_tokens());
    const int pred_per_slot =
        (!batched && v.tree_mode)
            ? std::min(base_pred_per_slot, seppia::kernels::k_max_tree_nodes - 1)
            : base_pred_per_slot;
    const int num_pred = num_slots * pred_per_slot;
    const int top_k = cfg.selector_top_k;
    const int rank = cfg.selector_rank;

    auto residual = c.alloc<__nv_bfloat16>(total_rows, hidden);
    auto h = c.alloc<__nv_bfloat16>(total_rows, hidden);

    if (v.embed_stage_dev != nullptr) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(
                residual.data, v.embed_stage_dev,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
            if (embed.has_norm()) {
                seppia::kernels::norm::rms_norm(residual.data, embed.norm_w, total_rows, hidden,
                                                embed.norm_eps, residual.data, c.stream);
            }
        }
    } else {
        const int32_t* ids_dev =
            batched ? v.batch_params->in.block_ids : (v.params ? v.params->block_ids : nullptr);
        embed.forward(c, ids_dev, total_rows, residual);
    }
    w.layers[0].input_norm.forward(c, residual, h);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const LayerWeights& ly = w.layers[static_cast<std::size_t>(l)];

        {
            auto attn_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.attn_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.attn_conv_base, h_in.data,
                                          total_rows, hidden, blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }

            auto attn_out = c.alloc<__nv_bfloat16>(total_rows, q_dim);
            {
                auto qkv_scope = c.scope();
                auto q = c.alloc<__nv_bfloat16>(total_rows, q_dim);
                auto k = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
                auto v_blk = c.alloc<__nv_bfloat16>(total_rows, kv_dim);
                const std::size_t attn_ws_bytes = kernels::block_attention_scratch_bytes(
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim, num_slots);
                auto attn_ws = (attn_ws_bytes > 0) ? c.alloc_ws(attn_ws_bytes) : nn::Workspace{};
                {
                    auto proj_scope = c.scope();
                    auto qkv = c.alloc<__nv_bfloat16>(total_rows, q_dim + 2 * kv_dim);
                    project_qkv_packed(ly, c, h_in, qkv, q_dim, kv_dim);
                    if (!c.is_measuring()) {
                        const int64_t* prefix_ptr =
                            batched ? v.batch_params->in.prefix_lens : &v.params->prefix_len;
                        const int64_t* rope_off_ptr =
                            batched ? nullptr : &v.params->rope_pos_offset;
                        kernels::fused_qkv_norm_rope(
                            qkv.data, reinterpret_cast<const __nv_bfloat16*>(ly.q_norm.weight),
                            reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), q.data,
                            k.data, v_blk.data, blk, cfg.num_attention_heads, cfg.num_kv_heads,
                            cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, prefix_ptr, 0, c.stream,
                            num_slots, rope_off_ptr, cfg.uses_rope(l));
                    }
                }
                if (!c.is_measuring()) {
                    const int layer_ring =
                        (static_cast<std::size_t>(l) < v.layer_ring_slots.size())
                            ? v.layer_ring_slots[static_cast<std::size_t>(l)]
                            : v.ring_slots;
                    const int layer_sliding = cfg.sliding_window_for(l);
                    if (batched) {
                        kernels::block_attention(
                            q.data, k.data, v_blk.data, v.batch_params->in.k_rings[l],
                            v.batch_params->in.v_rings[l], attn_out.data, num_slots, blk,
                            cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                            v.batch_params->in.prefix_lens, layer_ring, layer_sliding,
                            cfg.is_causal, c.stream, static_cast<float*>(attn_ws.data),
                            attn_ws.bytes);
                    } else {
                        kernels::block_attention(
                            q.data, k.data, v_blk.data, ly.k_ring, ly.v_ring, attn_out.data, blk,
                            cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                            &v.params->prefix_len, 0, layer_ring, layer_sliding, cfg.is_causal,
                            c.stream, static_cast<float*>(attn_ws.data), attn_ws.bytes);
                    }
                }
            }

            if (conv_taps > 0) {
                auto o_out = c.alloc<__nv_bfloat16>(total_rows, hidden);
                linear_forward(ly.o_proj, c, attn_out, o_out);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        o_out.data, conv_coeffs.data,
                        ly.attn_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        reinterpret_cast<const __nv_bfloat16*>(ly.post_attn_norm.weight),
                        residual.data, h.data, total_rows, hidden, blk, conv_taps, conv_group,
                        conv_proj_out, conv_side_off, cfg.rms_norm_eps, c.stream);
                }
            } else {
                linear_add_to(ly.o_proj, c, attn_out, residual);
                ly.post_attn_norm.forward(c, residual, h);
            }
        }

        const __nv_bfloat16* next_norm_w = reinterpret_cast<const __nv_bfloat16*>(
            (l + 1 < cfg.num_layers) ? w.layers[static_cast<std::size_t>(l + 1)].input_norm.weight
                                     : w.final_norm.weight);

        {
            auto mlp_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_rows, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.mlp_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.mlp_conv_base, h_in.data,
                                          total_rows, hidden, blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }
            if (conv_taps > 0) {
                auto mlp_out = c.alloc<__nv_bfloat16>(total_rows, hidden);
                mlp_run(ly.mlp, c, h_in, mlp_out, false);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        mlp_out.data, conv_coeffs.data,
                        ly.mlp_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        next_norm_w, residual.data, h.data, total_rows, hidden, blk, conv_taps,
                        conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps, c.stream);
                }
            } else {
                mlp_run(ly.mlp, c, h_in, residual, true);
                if (l + 1 < cfg.num_layers) {
                    w.layers[static_cast<std::size_t>(l + 1)].input_norm.forward(c, residual, h);
                } else {
                    w.final_norm.forward(c, residual, h);
                }
            }
        }
    }

    nn::Tensor<__nv_bfloat16> pred_hidden{};
    if (batched && num_slots > 1) {
        pred_hidden = c.alloc<__nv_bfloat16>(num_pred, hidden);
        if (!c.is_measuring()) {
            kernels::gather_pred_rows_bf16(h.data, pred_hidden.data, num_slots, blk, hidden,
                                           cfg.shift_label, c.stream);
        }
    } else {
        pred_hidden = cfg.shift_label ? h.slice(0, num_pred) : h.slice(1, num_pred);
    }

    auto cand_ids = c.alloc<int32_t>(num_pred, top_k);
    auto unary_logits = c.alloc<float>(num_pred, top_k);
    {
        auto head_scope = c.scope();
        weights::Dense hw = lm_head.w;
        if (v.row_map_dev != nullptr) hw.row_map = v.row_map_dev;
        const float pre_cap = (cfg.softcap_mode == SoftcapMode::before_correction)
                                  ? cfg.final_logit_softcapping
                                  : 0.0f;
        const nn::LmHead head{
            .w = lm_head.w,
            .facts = lm_head.facts,
            .paths = lm_head.paths,
            .blas_workspace_bytes = k_blas_ws_bytes,
            .output_multiplier = cfg.output_multiplier,
            .softcap = pre_cap,
            .valid_vocab = v.valid_vocab,
        };
        const int strip_max = std::min(num_pred, 8);
        if (hw.format == weights::QuantFormat::exl3) {
            SEPPIA_CHECK(v.row_map_dev == nullptr && hw.row_map == nullptr,
                         "dflash2: EXL3 lm_head does not support token row_map");
            if (v.strip_map_dev != nullptr) {
                hw.strip_map = v.strip_map_dev;
                hw.map_strips = v.map_strips;
            }
            const int gvalid = (v.global_valid_vocab > 0) ? v.global_valid_vocab : v.valid_vocab;
            const int mask_limit = (hw.strip_map != nullptr) ? gvalid : v.valid_vocab;
            if (seppia::kernels::dense::exl3_supports_gemv_topk(hw, strip_max, top_k)) {
                head.topk(c, pred_hidden,
                          nn::HeadTopkArgs{
                              .mode = nn::FastHeadMode::exl3_gemv_topk,
                              .top_k = top_k,
                              .ids_out = cand_ids.data,
                              .vals_out = unary_logits.data,
                              .strip_map = v.strip_map_dev,
                              .map_strips = v.map_strips,
                              .mask_limit = mask_limit,
                          });
            } else {
                const int sms = lm_head.facts ? lm_head.facts->sms : 0;
                weights::Dense pruned_hw = hw;
                pruned_hw.strip_map = nullptr;
                pruned_hw.map_strips = 0;
                if ((pruned_hw.exl3_flags & weights::k_exl3_flag_strips) != 0u) {
                    const int aligned = ((v.valid_vocab + 127) / 128) * 128;
                    pruned_hw.rows = std::min(pruned_hw.rows, aligned);
                }
                const auto hidden_u = static_cast<std::size_t>(hidden);
                const auto top_k_u = static_cast<std::size_t>(top_k);
                auto logits = c.alloc<float>(strip_max, pruned_hw.rows);
                auto stage_vals = c.alloc<float>(strip_max, k_topk_chunks * top_k);
                auto stage_ids = c.alloc<int32_t>(strip_max, k_topk_chunks * top_k);
                if (seppia::kernels::dense::exl3_supports_gemv(pruned_hw, strip_max)) {
                    auto exl3_ws = c.alloc_ws(
                        seppia::kernels::dense::exl3_gemv_scratch_bytes(strip_max, pruned_hw, sms));
                    if (!c.is_measuring()) {
                        for (int m_off = 0; m_off < num_pred; m_off += strip_max) {
                            const int chunk = std::min(strip_max, num_pred - m_off);
                            seppia::kernels::dense::exl3_gemv(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                chunk, pruned_hw, logits.data, nullptr, exl3_ws.data, exl3_ws.bytes,
                                lm_head.facts->sms, c.stream);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, nullptr);
                        }
                    }
                } else {
                    SEPPIA_CHECK(
                        c.is_measuring(),
                        "dflash2: EXL3 lm_head unexpectedly entered BF16 dequant fallback branch");
                    (void)c.alloc<__nv_bfloat16>(
                        dequant_strip_rows(pruned_hw.rows, pruned_hw.cols), pruned_hw.cols);
                    (void)c.alloc_ws(k_blas_ws_bytes);
                }
            }
        } else if (v.compact_q4_dev != nullptr && v.compact_q4_prefix_vocab > 0 &&
                   kernels::supports_q4_lm_head_topk(hw, num_pred, top_k)) {
            const int n_q4_blocks = q4_topk_blocks(v.compact_q4_prefix_vocab);
            const int n_hot_blocks = q4_hot_tail_blocks(v.valid_vocab - v.compact_q4_prefix_vocab);
            const int n_blocks = n_q4_blocks + n_hot_blocks;
            const int n_q8_blocks = hidden >> 5;
            auto q8_qs = c.alloc<int32_t>(num_pred, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(num_pred, n_q8_blocks);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                SEPPIA_CHECK(lm_head.facts != nullptr && lm_head.paths != nullptr,
                             "dflash2::run_draft_graph: missing gpu facts/paths");
                kernels::q4_lm_head_topk(pred_hidden.data, num_pred, hidden, v.compact_q4_dev,
                                         v.compact_q4_prefix_vocab, hw, v.valid_vocab, top_k,
                                         q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                         *lm_head.facts, *lm_head.paths, c.stream);
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else if (seppia::kernels::dense::supports_gemv_topk(hw, std::min(num_pred, 32), top_k)) {
            head.topk(c, pred_hidden,
                      nn::HeadTopkArgs{
                          .mode = nn::FastHeadMode::gemv_topk,
                          .top_k = top_k,
                          .ids_out = cand_ids.data,
                          .vals_out = unary_logits.data,
                          .row_map = hw.row_map,
                          .mask_limit = v.valid_vocab,
                      });
        } else if (kernels::supports_q6k_lm_head_topk(hw, num_pred, top_k)) {
            head.topk(c, pred_hidden,
                      nn::HeadTopkArgs{
                          .mode = nn::FastHeadMode::q6k_topk,
                          .top_k = top_k,
                          .ids_out = cand_ids.data,
                          .vals_out = unary_logits.data,
                          .row_map = hw.row_map,
                          .mask_limit = v.valid_vocab,
                      });
        } else {
            emit_dense_head_topk(c, lm_head, hw, pred_hidden, v.valid_vocab, top_k,
                                 cfg.output_multiplier, pre_cap, cand_ids.data, unary_logits.data);
        }
    }

    auto h_sel = c.alloc<__nv_bfloat16>(num_pred, rank);
    linear_forward(w.selector_proj, c, pred_hidden, h_sel);
    if (!c.is_measuring()) {
        const float post_cap = (cfg.softcap_mode == SoftcapMode::after_correction)
                                   ? cfg.final_logit_softcapping
                                   : 0.0f;
        if (batched) {
            if (v.tree_mode) {
                const int max_nodes_tier = (v.tree_target_nodes > 16) ? 64 : 16;
                kernels::selector_tree_slots(cand_ids.data, unary_logits.data, h_sel.data,
                                             v.pred_codebook, v.succ_codebook, v.batch_params,
                                             num_slots, pred_per_slot, top_k, rank, post_cap,
                                             c.stream, max_nodes_tier);
            } else {
                kernels::selector_walk(cand_ids.data, unary_logits.data, h_sel.data,
                                       v.pred_codebook, v.succ_codebook, v.batch_params, num_slots,
                                       pred_per_slot, top_k, rank, post_cap, c.stream);
            }
        } else if (v.tree_mode) {
            const int max_nodes_tier = (v.tree_target_nodes > 16) ? 64 : 16;
            kernels::selector_tree(cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook,
                                   v.succ_codebook, v.params, num_pred, top_k, rank, post_cap,
                                   c.stream, max_nodes_tier);
        } else {
            kernels::selector_walk(cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook,
                                   v.succ_codebook, &v.params->block_ids[0], 0,
                                   &v.params->temperature, 0.0f, num_pred, top_k, rank, post_cap,
                                   v.params->draft_tokens, &v.params->draft_count,
                                   v.params->draft_confidences, v.min_confidence, c.stream,
                                   &v.params->top_k, &v.params->top_p, &v.params->seed,
                                   v.params->sparse_ids, v.params->sparse_probs, 0.0f, 0.0f,
                                   &v.params->tree_cut);
        }
    }
}

template <class UploadRingsFn>
void run_commit_graph(const Config& cfg, const WeightSet& w, int ring_slots,
                      std::span<const int> layer_ring_slots, BatchCommitRings* commit_rings_dev,
                      nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                      const int64_t* start_pos_dev, int64_t start_pos,
                      const BatchCommitSegment* segments, int segment_count,
                      UploadRingsFn&& upload_rings) {
    if (rows <= 0) return;
    auto commit_scope = c.scope();
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;

    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward(w.fc, c, taps_t, proj);
        w.hidden_norm.forward(c, proj, ctx_hidden);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = w.layers[static_cast<std::size_t>(l)];
        auto kv = c.alloc<__nv_bfloat16>(rows, 2 * kv_dim);
        project_kv_packed(ly, c, ctx_hidden, kv, kv_dim, false);
        if (!c.is_measuring()) {
            const int layer_ring = (static_cast<std::size_t>(l) < layer_ring_slots.size())
                                       ? layer_ring_slots[static_cast<std::size_t>(l)]
                                       : ring_slots;
            const bool layer_rope = cfg.uses_rope(l);
            if (segments != nullptr && segment_count > 0) {
                SEPPIA_CHECK(commit_rings_dev != nullptr,
                             "dflash2::run_commit_graph: missing commit_rings_dev");
                if ((l % k_max_batch_layers) == 0) {
                    upload_rings(l, std::min(k_max_batch_layers, cfg.num_layers - l));
                }
                BatchCommitRings* rings_dev = &commit_rings_dev[l % k_max_batch_layers];
                kernels::fused_kv_norm_rope_store_dev(
                    kv.data, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), rings_dev,
                    rows, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta,
                    layer_ring, c.stream, layer_rope);
            } else {
                kernels::fused_kv_norm_rope_store(
                    kv.data, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), ly.k_ring,
                    ly.v_ring, rows, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps,
                    cfg.rope_theta, start_pos_dev, start_pos, layer_ring, c.stream, layer_rope);
            }
        }
    }
}

}  // namespace

Scratch measure_scratch(const Config& cfg, const WeightSet& core, const PlacementInput& in,
                        const ShortlistTierPlan& plan, CompactQ4 compact) {
    Scratch out{};
    for (int rows = 1; rows <= k_ctx_chunk_rows; ++rows) {
        auto c = nn::Ctx::measure();
        run_commit_graph(cfg, core, 0, {}, nullptr, c, nullptr, rows, nullptr, 0, nullptr, 0,
                         [](int, int) {});
        out.commit = std::max(out.commit, c.total_bytes());
    }

    static constexpr int32_t k_map = 0;
    static BatchDeviceParams batch{};
    static const __nv_bfloat16 k_embed{};
    nn::Embedding embed{};
    embed.table = {nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, cfg.hidden_size, 0,
                   weights::QuantFormat::bf16};
    const nn::LmHead lm_head{in.unembed, core.fc.facts, core.fc.paths, k_blas_ws_bytes};
    DraftStepSpec ds{};
    ds.global_valid_vocab = plan.vocabs[static_cast<std::size_t>(plan.count - 1)];
    ds.embed_stage_dev = in.embed_on_host ? &k_embed : nullptr;
    const auto measure = [&]() {
        auto c = nn::Ctx::measure();
        run_draft_graph(cfg, core, embed, lm_head, ds, c);
        out.draft = std::max(out.draft, c.total_bytes());
    };
    for (int t = 0; t < plan.count; ++t) {
        const bool pruned = t < plan.count - 1;
        ds.valid_vocab = plan.vocabs[static_cast<std::size_t>(t)];
        ds.row_map_dev = pruned && !plan.total_strips ? &k_map : nullptr;
        ds.strip_map_dev = pruned && plan.total_strips ? &k_map : nullptr;
        ds.map_strips = ds.strip_map_dev ? ds.valid_vocab / 128 : 0;
        ds.compact_q4_dev = t <= compact.tier ? &k_map : nullptr;
        ds.compact_q4_prefix_vocab = ds.compact_q4_dev ? ds.valid_vocab - plan.hot_slots() : 0;
        ds.batch_params = nullptr;
        const int limit = in.effective_max_tokens(cfg);
        for (int pred = 1; pred <= limit; ++pred) {
            ds.max_tokens = pred;
            measure();
        }
        if (cfg.num_layers > k_max_batch_layers) continue;
        ds.batch_params = &batch;
        for (int slots = 1; slots <= k_max_batch_draft_slots; ++slots) {
            ds.batch_num_slots = slots;
            const int max_block = std::min(cfg.block_size, k_max_batch_draft_rows / slots);
            for (int block = 2; block <= max_block; ++block) {
                ds.batch_block_size = block;
                measure();
            }
        }
    }
    return out;
}

nn::Ctx DFlash2::scratch_ctx(Stream stream) const noexcept {
    return nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                         {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
}

void DFlash2::stage_host_anchor(int32_t anchor_token, Stream stream) {
    reset_staged_embed_anchors(stream);
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                             static_cast<std::size_t>(anchor_token) * row_bytes;
    CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                               stream));
}

int DFlash2::last_tap_layer() const noexcept {
    int max_layer = -1;
    for (int l : cfg_.target_layer_ids) {
        if (l > max_layer) max_layer = l;
    }
    return max_layer;
}

int compute_bg_ctx_proj_max_rows(const WeightSet& w, int max_rows,
                                 bool require_pointers) noexcept {
    if (w.layers.empty() || max_rows <= 0) return 0;
    int contiguous = 0;
    for (int r = 1; r <= max_rows; ++r) {
        if (!can_linear_forward_bg(w.fc, r, require_pointers)) break;
        bool all_ok = true;
        for (const LayerWeights& ly : w.layers) {
            const bool ok = ly.has_split_qkv()
                                ? (can_linear_forward_bg(ly.k_proj, r, require_pointers) &&
                                   can_linear_forward_bg(ly.v_proj, r, require_pointers))
                                : can_linear_forward_bg(ly.kv_proj, r, require_pointers);
            if (!ok) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) break;
        contiguous = r;
    }
    return contiguous;
}

bool DFlash2::supports_bg_context_proj(int rows) const noexcept {
    return ctx_kv_proj_dev_ != nullptr && rows > 0 && rows <= bg_ctx_proj_max_rows_;
}

int DFlash2::resolved_tree_target_nodes() const noexcept {
    if (tree_cut_.target_nodes >= 4) {
        return std::clamp(static_cast<int>(tree_cut_.target_nodes), 4,
                          seppia::kernels::k_max_tree_nodes);
    }
    const int fallback = (max_verify_nodes_ >= 4) ? max_verify_nodes_ : cfg_.block_size;
    return std::clamp(fallback, 4, seppia::kernels::k_max_tree_nodes);
}

int DFlash2::resolved_tree_evict_nodes(int target_nodes) const noexcept {
    if (tree_cut_.alt_nodes >= 4 && tree_cut_.alt_nodes < target_nodes) {
        return static_cast<int>(tree_cut_.alt_nodes);
    }
    return 0;
}

spec::Caps DFlash2::caps() const noexcept {
    return spec::Caps{
        .kind = spec::Kind::dflash2,
        .name = "DFlash2 drafter",
        .tap_layers = cfg_.target_layer_ids,
        .last_tap_layer = last_tap_layer(),
        .max_tokens = max_tokens_,
        .max_verify_nodes = max_verify_nodes_ > 0 ? max_verify_nodes_ : (max_tokens_ + 1),
        .bg_ctx_proj_max_rows = bg_ctx_proj_max_rows_,
        .placeholder_token_id = cfg_.mask_token_id,
        .vocab_size = cfg_.vocab_size,
        .fingerprint_hash = fingerprint_hash_,
        .workspace_bytes = arena_.bytes() + compact_q4_buf_.bytes(),
        .has_taps = true,
        .supports_tree = supports_tree_mode(),
        .supports_cascade = true,
        .supports_device_overlap = false,
        .supports_graft_suffix = false,
        .suffix_by_default = suffix_by_default_,
        .allow_stochastic_suffix = false,
        .supports_calibrated_chain = false,
        .min_stochastic_suffix_len = k_suffix_t1_min_len,
        .suffix_max_tokens = k_suffix_max_tokens,
        .max_suffix_hint_tokens = k_max_suffix_hint_tokens,
    };
}

void DFlash2::apply_draft_args(const spec::DraftArgs& args) noexcept {
    sampling_top_k_ = args.top_k;
    sampling_top_p_ = args.top_p;
    tree_mode_ = (args.tree_cut.target_nodes >= 4) && supports_tree_mode();
    tree_cut_ = args.tree_cut;
    if (!tree_mode_) {
        tree_cut_.target_nodes = 0;
        tree_cut_.alt_nodes = 0;
        tree_cut_.temperature = 0.0f;
    }
    suffix_hint_ = {};
    if (args.suffix_hint_len > 0 && !args.suffix_hint_tokens.empty()) {
        const int n =
            std::min<int>(static_cast<int>(args.suffix_hint_tokens.size()), k_max_suffix_hint_tokens);
        suffix_hint_.match_len = args.suffix_hint_len;
        suffix_hint_.count = n;
        for (int i = 0; i < n; ++i) {
            int32_t tok = spec::sanitize_token_id(
                args.suffix_hint_tokens[static_cast<std::size_t>(i)], cfg_.mask_token_id);
            if (tok >= cfg_.vocab_size) tok = cfg_.mask_token_id;
            suffix_hint_.tokens[i] = tok;
        }
    }
}

spec::Proposal DFlash2::make_proposal(bool stochastic, bool is_tree) const noexcept {
    spec::Proposal p{};
    p.mode = spec::Mode::greedy_only;
    p.tokens_dev = params_dev_->draft_tokens;
    p.confidences_dev = (min_confidence_ > 0.0f) ? params_dev_->draft_confidences : nullptr;
    p.count_dev = &params_dev_->draft_count;
    p.max_tokens = max_tokens_;
    p.host_count = -1;
    const bool is_tree64 = is_tree && supports_tree_mode() && resolved_tree_target_nodes() > 16;
    p.pass_stats.draft_ms = last_draft_ms_[is_tree64 ? 1u : 0u];
    if (is_tree && supports_tree_mode() && params_dev_ != nullptr) {
        const int target_nodes = resolved_tree_target_nodes();
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_evict_dev = (resolved_tree_evict_nodes(target_nodes) >= 4)
                                    ? &params_dev_->tree_spec_evict
                                    : nullptr;
        p.tree_stats_dev = &params_dev_->tree_stats;
        p.host_count = target_nodes - 1;
    } else if (stochastic && params_dev_ != nullptr) {
        p.sparse_ids_dev = params_dev_->sparse_ids;
        p.sparse_probs_dev = params_dev_->sparse_probs;
        p.sparse_stride_elems = k_max_top_k;
        p.sparse_k_elems = cfg_.selector_top_k;
    }
    return p;
}

spec::Proposal DFlash2::proposal_buffers() const noexcept {
    spec::Proposal p = make_proposal(false, false);
    if (supports_tree_mode() && params_dev_ != nullptr) {
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_evict_dev = &params_dev_->tree_spec_evict;
        p.tree_stats_dev = &params_dev_->tree_stats;
    }
    return p;
}

void DFlash2::observe_tokens(std::span<const int32_t> tokens) noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int key_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const int special_cut = exl3_strip_mode_
                                ? pinned_tail_begin_
                                : ((valid_vocab_ > 512) ? (valid_vocab_ - 512) : valid_vocab_);
    const int ring_mask =
        (exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots) - 1;
    for (int32_t raw_id : tokens) {
        const int32_t id = spec::sanitize_token_id(raw_id, cfg_.mask_token_id);
        if (id < 0 || id >= valid_vocab_) continue;
        const int32_t key = exl3_strip_mode_ ? (id >> 7) : id;
        if (key < 0 || key >= key_limit) continue;
        const bool is_special = (key >= special_cut);
        const int slot_bit_pos = win_pos_;
        if (!is_special) {
            win_pos_ = (win_pos_ + 1) & 31;
            if (obs_count_ < 32) ++obs_count_;
        }
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            bool covered = exl3_strip_mode_
                               ? ((key < st.prefix_strips) || (key >= pinned_tail_begin_))
                               : (key < st.hot_offset);
            if (!covered) {
                const uint8_t bit = static_cast<uint8_t>(1u << t);
                covered = (hot_mask_[static_cast<std::size_t>(key)] & bit) != 0u;
                if (!covered) {
                    const int cur = hot_cursor_[static_cast<std::size_t>(t)];
                    const int32_t evicted =
                        hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)];
                    if (evicted >= 0 && evicted < key_limit) {
                        hot_mask_[static_cast<std::size_t>(evicted)] &= static_cast<uint8_t>(~bit);
                    }
                    hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)] = key;
                    hot_mask_[static_cast<std::size_t>(key)] |= bit;
                    hot_cursor_[static_cast<std::size_t>(t)] = (cur + 1) & ring_mask;
                    ++hot_gen_[static_cast<std::size_t>(t)];
                }
            }
            if (!is_special) {
                const uint32_t slot_bit = uint32_t{1} << slot_bit_pos;
                if (covered) miss_mask_[static_cast<std::size_t>(t)] &= ~slot_bit;
                else miss_mask_[static_cast<std::size_t>(t)] |= slot_bit;
            }
        }
    }

    int chosen = 0;
    if (obs_count_ >= 16) {
        for (int t = 0; t < pruned_tiers; ++t) {
            const int misses = std::popcount(miss_mask_[static_cast<std::size_t>(t)]);
            if (misses * 16 > obs_count_) chosen = t + 1;
            else break;
        }
    }
    active_tier_ = chosen;
}

void DFlash2::sync_active_shortlist(Stream stream) {
    if (num_tiers_ <= 1) return;
    const int t = active_tier_;
    if (t >= num_tiers_ - 1) return;
    ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
    if (st.synced_gen == hot_gen_[static_cast<std::size_t>(t)]) return;
    auto wait_slot = [&](std::size_t slot_idx) {
        if (shortlist_h2d_inflight_[slot_idx] && shortlist_h2d_ev_[slot_idx]) {
            cuda::sync_stage(shortlist_h2d_ev_[slot_idx]);
            shortlist_h2d_inflight_[slot_idx] = false;
        }
    };
    auto record_slot = [&](std::size_t slot_idx) {
        if (!shortlist_h2d_ev_[slot_idx]) {
            shortlist_h2d_ev_[slot_idx] = cuda::Event::create(cudaEventDisableTiming);
        }
        try {
            shortlist_h2d_ev_[slot_idx].record(stream);
            shortlist_h2d_inflight_[slot_idx] = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            shortlist_h2d_inflight_[slot_idx] = false;
            throw;
        }
    };
    if (exl3_strip_mode_) {
        if (st.strip_map_dev == nullptr) return;
        const int pruned_tiers = num_tiers_ - 1;
        const std::size_t slot_idx =
            static_cast<std::size_t>(shortlist_pin_phase_ * pruned_tiers + t);
        shortlist_pin_phase_ ^= 1;
        wait_slot(slot_idx);
        auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                    slot_idx * k_exl3_shortlist_hot_strips;
        std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                    static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(
            st.strip_map_dev + st.hot_offset, pin,
            static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        record_slot(slot_idx);
        st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
        return;
    }
    if (st.row_map_dev == nullptr) return;
    const std::size_t slot_idx = static_cast<std::size_t>(t);
    wait_slot(slot_idx);
    auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                slot_idx * k_shortlist_hot_slots;
    std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.row_map_dev + st.hot_offset, pin,
                               static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    record_slot(slot_idx);
    st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
}

void DFlash2::reset_staged_embed_anchors(Stream stream) {
    if (!embed_on_host_ || staged_embed_slot_count_ <= 0 || staged_embed_block_tokens_ <= 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                           static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
    auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    for (int prev_index = 1; prev_index < staged_embed_slot_count_; ++prev_index) {
        const int old_row = prev_index * staged_embed_block_tokens_;
        if (old_row < stage_rows) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(old_row) * row_bytes,
                                       mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    staged_embed_slot_count_ = 0;
    staged_embed_block_tokens_ = 0;
}

void DFlash2::note_context_preprojected(const uint16_t* taps_dev, int rows,
                                        std::span<const int16_t> row_indices) noexcept {
    preprojected_taps_dev_ = taps_dev;
    preprojected_rows_ = (taps_dev != nullptr && rows > 0) ? rows : 0;
    preprojected_row_index_count_ = 0;
    if (preprojected_rows_ > 0 && !row_indices.empty() &&
        static_cast<int>(row_indices.size()) <= k_max_block_size) {
        const int n = static_cast<int>(row_indices.size());
        bool valid = true;
        for (int i = 0; i < n; ++i) {
            const int16_t r = row_indices[static_cast<std::size_t>(i)];
            if (r < 0 || r >= preprojected_rows_) {
                valid = false;
                break;
            }
            preprojected_row_indices_[static_cast<std::size_t>(i)] = r;
        }
        if (valid) preprojected_row_index_count_ = n;
    }
}

void DFlash2::run_commit_proj(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows) const {
    if (taps_bf16_dev == nullptr || rows <= 0 || ctx_kv_proj_dev_ == nullptr ||
        rows > ctx_kv_proj_max_rows_) {
        return;
    }
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr && c.q8_ws.data == nullptr) {
        c.q8_ws = {shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
    }
    const int hidden = cfg_.hidden_size;
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward_bg(w_.fc, c, taps_t, proj);
        w_.hidden_norm.forward(c, proj, ctx_hidden);
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
        __nv_bfloat16* dst =
            ctx_kv_proj_dev_ +
            static_cast<std::size_t>(l) * static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
        nn::Tensor<__nv_bfloat16> kv_t{dst, rows, 2 * kv_dim};
        project_kv_packed(ly, c, ctx_hidden, kv_t, kv_dim, true);
    }
}

void DFlash2::emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) {
    SEPPIA_CHECK(supports_bg_context_proj(rows) && taps_dev != nullptr,
                 "dflash2::emit_graph_context_proj: unsupported bg context projection");
    nn::Ctx c = scratch_ctx(bg_stream);
    run_commit_proj(c, reinterpret_cast<const __nv_bfloat16*>(taps_dev), rows);
}

bool DFlash2::emit_graph_draft_step(const spec::GraphStepIo& io, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (io.active_slots <= 1) {
        if (io.use_preprojected_ctx) {
            SEPPIA_CHECK(supports_bg_context_proj(io.max_rows),
                         "dflash2::emit_graph_draft_step: use_preprojected_ctx unsupported");
        }
        nn::Ctx c = scratch_ctx(stream);
        if (io.taps_bf16_dev != nullptr && io.max_rows > 0 &&
            io.max_rows <= k_max_batch_draft_rows) {
            if (io.use_preprojected_ctx && io.tree_commit_dev == nullptr) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
                    const __nv_bfloat16* kv =
                        ctx_kv_proj_dev_ +
                        static_cast<std::size_t>(l) *
                            static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                    kernels::fused_kv_norm_rope_store(
                        kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), ly.k_ring,
                        ly.v_ring, io.max_rows, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                        cfg_.rope_theta, io.commit_start_pos_dev, 0,
                        layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
                }
            } else {
                run_commit(c, reinterpret_cast<const __nv_bfloat16*>(io.taps_bf16_dev), io.max_rows,
                           io.commit_start_pos_dev, 0);
            }
        }
        if (io.skip_draft) return true;
        const bool use_tree = io.tree_mode && supports_tree_mode();
        const int target_nodes = use_tree ? resolved_tree_target_nodes() : 0;
        run_draft_pass(c, active_tier_, use_tree, 0, 0, target_nodes);
        return true;
    }
    if (io.skip_draft) return true;
    if (cfg_.num_layers > k_max_batch_layers) return false;
    const int exec_slots = bucket_batch_slots(io.active_slots, slot_count_);
    if (exec_slots <= 0) return false;
    const int slot_row_cap = effective_draft_row_cap(exec_slots, io.max_rows);
    const int block_tokens = batch_block_size(exec_slots, slot_row_cap, cfg_.block_size);
    nn::Ctx c = scratch_ctx(stream);
    run_draft_pass(c, active_tier_, false, exec_slots, block_tokens);
    return true;
}

void DFlash2::run_draft_pass(nn::Ctx& c, int tier_idx, bool tree_mode, int num_slots,
                             int block_size, int tree_target_nodes) const {
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr && c.q8_ws.data == nullptr) {
        c.q8_ws = {shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
    }
    const ShortlistTier& st = tiers_[static_cast<std::size_t>(tier_idx)];
    const bool batched = (num_slots > 0);
    const nn::Embedding embed{shared_.embed, shared_.embed_norm_dev, &paths_, cfg_.rms_norm_eps};
    const nn::LmHead lm_head{shared_.unembed, &facts_, &paths_, k_blas_ws_bytes};
    DraftStepSpec ds{};
    ds.ring_slots = ring_slots_;
    ds.layer_ring_slots = layer_ring_slots_;
    ds.valid_vocab = st.vocab;
    ds.global_valid_vocab = valid_vocab_;
    ds.row_map_dev = st.row_map_dev;
    ds.strip_map_dev = st.strip_map_dev;
    ds.map_strips = st.map_strips;
    ds.max_tokens = max_tokens_;
    ds.min_confidence = batched ? 0.0f : min_confidence_;
    ds.pred_codebook = pred_codebook_;
    ds.succ_codebook = succ_codebook_;
    ds.embed_stage_dev = embed_stage_dev_;
    ds.tree_mode = tree_mode;
    ds.tree_target_nodes = tree_target_nodes;
    if (batched) {
        ds.batch_params = batch_params_dev_;
        ds.batch_num_slots = num_slots;
        ds.batch_block_size = block_size;
    } else {
        ds.params = params_dev_;
    }
    if (compact_q4_buf_.data() != nullptr && st.hot_offset > 0 &&
        st.hot_offset <= compact_q4_vocab_ && st.row_map_dev != nullptr) {
        ds.compact_q4_dev = compact_q4_buf_.data();
        ds.compact_q4_prefix_vocab = st.hot_offset;
    }
    run_draft_graph(cfg_, w_, embed, lm_head, ds, c);
    if (!c.is_measuring()) {
        SEPPIA_CHECK(c.total_bytes() <= scratch_bytes_,
                     "dflash2: draft scratch peak exceeded measured scratch_bytes_");
    }
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                         const int64_t* start_pos_dev, int64_t start_pos) {
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr && c.q8_ws.data == nullptr) {
        c.q8_ws = {shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
    }
    run_commit_graph(cfg_, w_, ring_slots_, layer_ring_slots_, nullptr, c, taps_bf16_dev, rows,
                     start_pos_dev, start_pos, nullptr, 0, [](int, int) {});
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int total_rows,
                         const BatchCommitSegment* segments, int segment_count) {
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr && c.q8_ws.data == nullptr) {
        c.q8_ws = {shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
    }
    const std::span<const BatchCommitSegment> seg_span(
        segments, static_cast<std::size_t>(std::max(0, segment_count)));
    run_commit_graph(cfg_, w_, ring_slots_, layer_ring_slots_,
                     batch_params_dev_ ? batch_params_dev_->commit_rings : nullptr, c,
                     taps_bf16_dev, total_rows, nullptr, 0, segments, segment_count,
                     [this, seg_span, stream = c.stream](int layer_begin, int layer_count) {
                         upload_commit_rings(seg_span, layer_begin, layer_count, stream);
                     });
}

void DFlash2::commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos,
                               Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const bool use_preproj = (taps_bf16_dev != nullptr && preprojected_taps_dev_ == taps_bf16_dev &&
                              rows > 0 && rows <= preprojected_rows_ && rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    const int preproj_idx_count = preprojected_row_index_count_;
    const auto preproj_indices = preprojected_row_indices_;
    clear_preprojected();
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr, "dflash2::commit_taps: null taps");
    SEPPIA_CHECK(start_pos >= 0, "dflash2::commit_taps: negative start_pos");

    if (use_preproj) {
        if (preproj_idx_count == rows) {
            std::array<BatchCommitSegment, k_max_block_size> segs{};
            int seg_count = 0;
            int max_row_end = 0;
            for (int i = 0; i < rows;) {
                const int row_start = static_cast<int>(preproj_indices[static_cast<std::size_t>(i)]);
                int run_len = 1;
                while (i + run_len < rows &&
                       static_cast<int>(preproj_indices[static_cast<std::size_t>(i + run_len)]) ==
                           row_start + run_len) {
                    ++run_len;
                }
                segs[static_cast<std::size_t>(seg_count++)] =
                    BatchCommitSegment{0, row_start, run_len, static_cast<int64_t>(start_pos + i)};
                max_row_end = std::max(max_row_end, row_start + run_len);
                i += run_len;
            }
            store_preprojected_commit_rings(
                std::span<const BatchCommitSegment>(segs.data(),
                                                    static_cast<std::size_t>(seg_count)),
                max_row_end, stream);
        } else {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store(
                    kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), ly.k_ring,
                    ly.v_ring, rows, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                    cfg_.rope_theta, nullptr, static_cast<int64_t>(start_pos),
                    layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
            }
        }
        set_slot_length(0, start_pos + rows);
        return;
    }

    const std::size_t tap_stride =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    if (use_cuda_graphs_ && solo_graphs_armed_ && rows <= cfg_.block_size && rows <= ring_slots_) {
        if (reinterpret_cast<const void*>(taps_bf16_dev) !=
            static_cast<const void*>(commit_taps_stage_dev_)) {
            CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, taps_bf16_dev,
                                       static_cast<std::size_t>(rows) * tap_stride *
                                           sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos), stream);
        launch_commit_graph(rows, stream);
        set_slot_length(0, start_pos + rows);
        return;
    }

    int skip = 0;
    if (rows > ring_slots_) skip = rows - ring_slots_;
    const auto* base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);

    auto replay_small_graphed = [&](int off_start, int count) {
        for (int s = 0; s < count; s += cfg_.block_size) {
            const int n = std::min(cfg_.block_size, count - s);
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_,
                base + static_cast<std::size_t>(off_start + s) * tap_stride,
                static_cast<std::size_t>(n) * tap_stride * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
            kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos + off_start + s),
                                    stream);
            launch_commit_graph(n, stream);
        }
    };

    constexpr int k_small_graph_commit_max_rows = 64;
    for (int off = skip; off < rows; off += k_ctx_chunk_rows) {
        const int n = std::min(k_ctx_chunk_rows, rows - off);
        if (use_cuda_graphs_ && solo_graphs_armed_ && n <= k_small_graph_commit_max_rows) {
            replay_small_graphed(off, n);
            continue;
        }
        nn::Ctx c = scratch_ctx(stream);
        run_commit(c, base + static_cast<std::size_t>(off) * tap_stride, n, nullptr,
                   static_cast<int64_t>(start_pos + off));
    }
    set_slot_length(0, start_pos + rows);
}

void DFlash2::harvest_draft_timing() {
    if (!draft_timing_armed_ || !draft_start_ev_ || !draft_end_ev_) return;
    if (!draft_end_ev_.is_ready()) return;
    float elapsed_ms = 0.0f;
    const cudaError_t err =
        cudaEventElapsedTime(&elapsed_ms, draft_start_ev_.get(), draft_end_ev_.get());
    draft_timing_armed_ = false;
    if (err == cudaSuccess && std::isfinite(elapsed_ms) && elapsed_ms > 0.0f) {
        last_draft_ms_[draft_timing_tree64_ ? 1u : 0u] = elapsed_ms;
    } else if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

template <class Fn>
void DFlash2::run_timed_draft(bool is_tree64, Stream stream, Fn&& fn) {
    harvest_draft_timing();
    const bool can_time = !draft_timing_armed_ && draft_start_ev_ && draft_end_ev_;
    const std::size_t graphs_before = graphs_.entries.size();
    if (can_time) draft_start_ev_.record(stream);
    fn();
    if (can_time && graphs_.entries.size() == graphs_before) {
        draft_end_ev_.record(stream);
        draft_timing_tree64_ = is_tree64;
        draft_timing_armed_ = true;
    }
}

void DFlash2::launch_draft(int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                           const spec::DraftArgs& args, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const float raw_temp = (args.temperature > 0.0f) ? args.temperature : 0.0f;
    if (embed_on_host_) {
        SEPPIA_CHECK(anchor_dev == nullptr, "dflash2: host embedding requires host anchor token");
        stage_host_anchor(anchor_token, stream);
    }
    const bool use_tree = tree_mode_ && supports_tree_mode();
    const int target_nodes = use_tree ? resolved_tree_target_nodes() : 0;
    const int evict_nodes = use_tree ? resolved_tree_evict_nodes(target_nodes) : 0;
    spec::TreeCut cut = tree_cut_;
    cut.target_nodes = target_nodes;
    cut.alt_nodes = evict_nodes;
    if (!use_tree) cut.temperature = 0.0f;
    sync_active_shortlist(stream);
    const SuffixHint hint = suffix_hint_;
    suffix_hint_ = {};
    kernels::set_params(params_dev_, anchor_token, anchor_dev, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(token_pos), raw_temp, stream, args.top_k, args.top_p,
                        args.seed, cut, hint, 0, cfg_.vocab_size);
    run_timed_draft(use_tree && target_nodes > 16, stream, [&] {
        if (use_tree) {
            const int max_nodes_tier = (target_nodes <= 16) ? 0 : 1;
            if (use_cuda_graphs_ && solo_graphs_armed_) {
                launch_tree_graph(max_nodes_tier, target_nodes, stream);
            } else {
                nn::Ctx c = scratch_ctx(stream);
                run_draft_pass(c, active_tier_, true, 0, 0, target_nodes);
            }
        } else if (use_cuda_graphs_ && solo_graphs_armed_) {
            launch_draft_graph(stream);
        } else {
            nn::Ctx c = scratch_ctx(stream);
            run_draft_pass(c, active_tier_, false);
        }
    });
}

void DFlash2::clear_caches() {
    draft_timing_armed_ = false;
    last_draft_ms_.fill(0.0f);
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        cuda::sync_download(batch_draft_done_);
        batch_pending_slots_ = 0;
    }
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    if (activity_armed_ && activity_done_) {
        cuda::sync_setup(activity_done_);
        activity_armed_ = false;
    }
    graphs_.clear(trim_stream_.get());
    graph_ready_ = false;
    tree_graph_ready_.fill(false);
}

void DFlash2::launch_commit_graph(int rows, Stream stream) {
    auto emit_eager = [&]() {
        nn::Ctx c = scratch_ctx(stream);
        run_commit(c, commit_taps_stage_dev_, rows, &params_dev_->commit_start_pos, 0);
    };
    const DFlashGraphKey key{.kind = DFlashGraphKind::solo_commit, .rows = rows};
    const auto replay = cuda::capture_or_replay(graphs_, key, stream, emit_eager);
    if (replay.status == cuda::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "commit_fallback");
        emit_eager();
    }
}

void DFlash2::launch_draft_graph(Stream stream) {
    auto emit_eager = [&]() {
        nn::Ctx c = scratch_ctx(stream);
        run_draft_pass(c, active_tier_, false);
    };
    const DFlashGraphKey key{.kind = DFlashGraphKind::solo_draft, .tier_idx = active_tier_};
    const auto replay = cuda::capture_or_replay(graphs_, key, stream, emit_eager);
    if (replay.status == cuda::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "draft_fallback");
        emit_eager();
    }
}

void DFlash2::launch_tree_graph(int max_nodes_tier, int target_nodes, Stream stream) {
    const int tier_idx = (max_nodes_tier > 0) ? 1 : 0;
    const int tier_nodes = (tier_idx == 0) ? 16 : seppia::kernels::k_max_tree_nodes;
    const DFlashGraphKey key{
        .kind = DFlashGraphKind::solo_tree, .tier_idx = active_tier_, .target_nodes = tier_nodes};
    const auto replay = cuda::capture_or_replay(graphs_, key, stream, [this, stream, tier_nodes]() {
        nn::Ctx c = scratch_ctx(stream);
        run_draft_pass(c, active_tier_, true, 0, 0, tier_nodes);
    });
    if (replay.status == cuda::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "tree_fallback");
        nn::Ctx c = scratch_ctx(stream);
        run_draft_pass(c, active_tier_, true, 0, 0, target_nodes);
    }
}

void DFlash2::ensure_graph(Stream stream, std::size_t vram_floor_bytes) {
    if (graph_ready_) return;
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    const std::size_t stage_bytes = static_cast<std::size_t>(stage_rows) *
                                    static_cast<std::size_t>(cfg_.num_taps()) *
                                    static_cast<std::size_t>(cfg_.hidden_size) *
                                    sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemsetAsync(commit_taps_stage_dev_, 0, stage_bytes, stream));
    kernels::set_advance_params(params_dev_, cfg_.mask_token_id, nullptr, cfg_.mask_token_id,
                                cfg_.block_size, 0, 0, 0.0f, stream);
    for (int r = 1; r <= cfg_.block_size; ++r) {
        nn::Ctx warm = scratch_ctx(stream);
        run_commit(warm, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
    }

    const int tree_tiers =
        supports_tree_mode() ? (resolved_tree_target_nodes() > 16 ? 2 : 1) : 0;
    const int middle_tiers = num_tiers_ > 2 ? (num_tiers_ - 2) : 0;
    const int extra_middle_graphs = middle_tiers * (1 + tree_tiers);
    const std::size_t avail_above_floor_bytes =
        cuda::try_available_vram_above_floor(-1, vram_floor_bytes).value_or(0);
    const int remaining_graph_slots = std::max(
        0, static_cast<int>(k_max_dflash_graphs) - static_cast<int>(graphs_.entries.size()));
    bool warm_middle = should_warm_middle_shortlist_tiers(
        num_tiers_, avail_above_floor_bytes, extra_middle_graphs, remaining_graph_slots);
    if (extra_middle_graphs > 0 && !warm_middle) {
        perf::state().note("dflash2_middle_tier_warmup_skipped",
                           "tight VRAM headroom; warming boundary shortlist tiers only");
    }

    for (int t = 0; t < num_tiers_; ++t) {
        if (!is_boundary_shortlist_tier(t, num_tiers_) && !warm_middle) continue;
        nn::Ctx warm = scratch_ctx(stream);
        run_draft_pass(warm, t);
    }
    cuda::sync_setup(stream);

    for (int r = 1; r <= cfg_.block_size; ++r) {
        const DFlashGraphKey key{.kind = DFlashGraphKind::solo_commit, .rows = r};
        (void)cuda::prepare_graph(graphs_, key, stream, [this, stream, r]() {
            nn::Ctx c = scratch_ctx(stream);
            run_commit(c, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
        });
    }

    for_each_shortlist_tier(num_tiers_, warm_middle, stream, [&](int t) {
        const DFlashGraphKey key{.kind = DFlashGraphKind::solo_draft, .tier_idx = t};
        (void)cuda::prepare_graph(graphs_, key, stream, [this, stream, t]() {
            nn::Ctx c = scratch_ctx(stream);
            run_draft_pass(c, t, false);
        });
    });

    if (supports_tree_mode()) {
        const int max_nodes = resolved_tree_target_nodes();
        for (int tier = 0; tier < tree_tiers; ++tier) {
            const int nodes = tier ? max_nodes : std::min(max_nodes, 16);
            spec::TreeCut warm_cut = tree_cut_;
            warm_cut.target_nodes = nodes;
            warm_cut.alt_nodes = resolved_tree_evict_nodes(nodes);
            kernels::set_params(params_dev_, cfg_.mask_token_id, nullptr, cfg_.mask_token_id,
                                cfg_.block_size, 0, 0.0f, stream, sampling_top_k_, sampling_top_p_,
                                0, warm_cut, {}, 0, cfg_.vocab_size);
            ensure_tree_graph(stream, tier, warm_middle);
        }
    }
    graph_ready_ = true;
    solo_graphs_armed_ = true;
}

void DFlash2::ensure_tree_graph(Stream stream, int max_nodes_tier, bool& warm_middle_tiers) {
    const int tier_idx = (max_nodes_tier > 0) ? 1 : 0;
    if (tree_graph_ready_[static_cast<std::size_t>(tier_idx)] || !supports_tree_mode()) return;
    const int tier_nodes = (tier_idx == 0) ? 16 : seppia::kernels::k_max_tree_nodes;
    for_each_shortlist_tier(num_tiers_, warm_middle_tiers, stream, [&](int t) {
        const DFlashGraphKey key{
            .kind = DFlashGraphKind::solo_tree, .tier_idx = t, .target_nodes = tier_nodes};
        (void)cuda::prepare_graph(graphs_, key, stream, [this, stream, t, tier_nodes]() {
            nn::Ctx c = scratch_ctx(stream);
            run_draft_pass(c, t, true, 0, 0, tier_nodes);
        });
    });
    tree_graph_ready_[static_cast<std::size_t>(tier_idx)] = true;
}

void DFlash2::rebuild_hot_mask() noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    std::fill(hot_mask_.begin(), hot_mask_.end(), uint8_t{0});
    for (int t = 0; t < pruned_tiers; ++t) {
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        const auto& ring = hot_ring_[static_cast<std::size_t>(t)];
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ring[static_cast<std::size_t>(s)];
            if (id >= 0 && id < id_limit) {
                hot_mask_[static_cast<std::size_t>(id)] |= bit;
            }
        }
        ++hot_gen_[static_cast<std::size_t>(t)];
    }
}

void DFlash2::reset(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    harvest_draft_timing();
    draft_timing_armed_ = false;
    set_slot_length(0, 0);
    suffix_hint_ = {};
    clear_preprojected();
    has_checkpoint_ = false;
    obs_count_ = 0;
    win_pos_ = 0;
    miss_mask_.fill(0u);
    active_tier_ = 0;
    if (num_tiers_ > 1) {
        const int pruned_tiers = num_tiers_ - 1;
        const int hot_slots =
            exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            const int base = exl3_strip_mode_ ? st.prefix_strips : st.hot_offset;
            for (int s = 0; s < hot_slots; ++s) {
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = base + s;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
        }
        rebuild_hot_mask();
    }
    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
}

void DFlash2::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (tokens.empty()) return;
    observe_tokens(tokens);
    if (taps_bf16_dev == nullptr) return;
    commit_taps_only(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

spec::Proposal DFlash2::propose(int32_t anchor_token, int token_pos, const spec::DraftArgs& args,
                                Stream stream) {
    harvest_draft_timing();
    if (args.commit_only) {
        return spec::Proposal{.mode = spec::Mode::greedy_only, .max_tokens = 0, .host_count = 0};
    }
    apply_draft_args(args);
    const int32_t safe_anchor = spec::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                 "dflash2::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "dflash2::propose: negative token_pos");
    const std::array<int32_t, 1> anchor_arr{safe_anchor};
    observe_tokens(anchor_arr);
    launch_draft(safe_anchor, nullptr, token_pos, args, stream);
    return make_proposal(args.temperature > 0.0f, tree_mode_);
}

spec::Proposal DFlash2::advance(std::span<const int32_t> verified_tokens,
                                const int32_t* verified_tokens_dev,
                                const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                const spec::DraftArgs& args, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "dflash2::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "dflash2::advance: first_verified_pos must be >= 1");

    harvest_draft_timing();
    observe_tokens(verified_tokens);

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;

    if (args.commit_only) {
        if (verified_taps_bf16_dev != nullptr) {
            commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
        } else {
            set_slot_length(0, next_pos);
        }
        return spec::Proposal{.mode = spec::Mode::greedy_only, .max_tokens = 0, .host_count = 0};
    }

    apply_draft_args(args);
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);

    auto launch_after_commit = [&]() {
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, args, stream);
        } else {
            const int32_t safe_anchor =
                spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            launch_draft(safe_anchor, nullptr, next_pos, args, stream);
        }
        return make_proposal(args.temperature > 0.0f, tree_mode_);
    };

    if (verified_taps_bf16_dev == nullptr) {
        clear_preprojected();
        set_slot_length(0, next_pos);
        return launch_after_commit();
    }

    const bool use_preproj = (preprojected_taps_dev_ == verified_taps_bf16_dev &&
                              commit_rows <= preprojected_rows_ && commit_rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    if (use_preproj) {
        commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
        return launch_after_commit();
    }
    clear_preprojected();

    if (use_cuda_graphs_ && solo_graphs_armed_ && commit_rows <= cfg_.block_size &&
        commit_rows <= ring_slots_) {
        const bool use_tree = tree_mode_ && supports_tree_mode();
        const int target_nodes = use_tree ? resolved_tree_target_nodes() : 0;
        const int evict_nodes = use_tree ? resolved_tree_evict_nodes(target_nodes) : 0;
        spec::TreeCut cut = tree_cut_;
        cut.target_nodes = target_nodes;
        cut.alt_nodes = evict_nodes;
        if (!use_tree) cut.temperature = 0.0f;
        const float raw_temp = (args.temperature > 0.0f) ? args.temperature : 0.0f;
        const SuffixHint hint = suffix_hint_;
        suffix_hint_ = {};
        const std::size_t tap_stride =
            static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
        CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, verified_taps_bf16_dev,
                                   static_cast<std::size_t>(commit_rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            kernels::set_advance_params(params_dev_, 0, verified_tokens_dev + (commit_rows - 1),
                                        cfg_.mask_token_id, cfg_.block_size,
                                        static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), raw_temp, stream,
                                        args.top_k, args.top_p, args.seed, cut, hint, 0,
                                        cfg_.vocab_size);
        } else {
            const int32_t safe_anchor =
                spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            if (embed_on_host_) stage_host_anchor(safe_anchor, stream);
            kernels::set_advance_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id,
                                        cfg_.block_size, static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), raw_temp, stream,
                                        args.top_k, args.top_p, args.seed, cut, hint, 0,
                                        cfg_.vocab_size);
        }
        sync_active_shortlist(stream);
        launch_commit_graph(commit_rows, stream);
        run_timed_draft(use_tree && target_nodes > 16, stream, [&] {
            if (use_tree) {
                const int max_nodes_tier = (target_nodes <= 16) ? 0 : 1;
                launch_tree_graph(max_nodes_tier, target_nodes, stream);
            } else {
                launch_draft_graph(stream);
            }
        });
        set_slot_length(0, next_pos);
        return make_proposal(raw_temp > 0.0f, use_tree);
    }

    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
    return launch_after_commit();
}

void DFlash2::finish_round(std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) {
    (void)accepted_tokens_dev;
    SEPPIA_CHECK(first_accepted_pos >= 1, "dflash2::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "dflash2::finish_round: null verified taps");
    harvest_draft_timing();
    if (!accepted_tokens.empty()) observe_tokens(accepted_tokens);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

int DFlash2::cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset,
                                  const spec::DraftArgs& args, std::span<int32_t> out_tokens,
                                  std::span<float> out_confs, Stream stream) {
    if (params_dev_ == nullptr || cascade_io_pinned_.data() == nullptr || base_pos < 0 ||
        rope_offset <= 0 || out_tokens.empty() || out_confs.empty()) {
        return 0;
    }
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const int32_t safe_anchor = spec::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    if (safe_anchor < 0 || safe_anchor >= cfg_.vocab_size) return 0;
    const float raw_temp = (args.temperature > 0.0f) ? args.temperature : 0.0f;
    if (embed_on_host_) stage_host_anchor(safe_anchor, stream);
    sync_active_shortlist(stream);
    spec::TreeCut walk_cut = tree_cut_;
    walk_cut.target_nodes = 0;
    walk_cut.alt_nodes = 0;
    walk_cut.temperature = 0.0f;
    kernels::set_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(base_pos), raw_temp, stream, args.top_k, args.top_p,
                        args.seed, walk_cut, {}, static_cast<int64_t>(rope_offset));
    if (use_cuda_graphs_ && solo_graphs_armed_) {
        launch_draft_graph(stream);
    } else {
        nn::Ctx c = scratch_ctx(stream);
        run_draft_pass(c, active_tier_, false);
    }

    struct CascadeIoHost {
        int32_t count;
        int32_t tokens[k_max_block_size];
        float confs[k_max_block_size];
    };
    static_assert(sizeof(CascadeIoHost) <= 256);
    auto* host_io = reinterpret_cast<CascadeIoHost*>(cascade_io_pinned_.data());
    const int max_copy = std::min<int>({max_tokens_, k_max_block_size,
                                        static_cast<int>(out_tokens.size()),
                                        static_cast<int>(out_confs.size())});
    CUDA_CHECK(cudaMemcpyAsync(&host_io->count, &params_dev_->draft_count, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->tokens, params_dev_->draft_tokens,
                               static_cast<std::size_t>(max_copy) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->confs, params_dev_->draft_confidences,
                               static_cast<std::size_t>(max_copy) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    const int n = std::clamp(host_io->count, 0, max_copy);
    for (int i = 0; i < n; ++i) {
        out_tokens[static_cast<std::size_t>(i)] = host_io->tokens[i];
        out_confs[static_cast<std::size_t>(i)] = host_io->confs[i];
    }
    return n;
}

void DFlash2::save_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    CUDA_CHECK(cudaMemcpyAsync(checkpoint_buf_, kv_ring_base_, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    checkpoint_length_ = length_;
    ckpt_shortlist_ = {active_tier_, obs_count_, win_pos_, miss_mask_, hot_cursor_, hot_ring_};

    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int pruned_tiers = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    ckpt_ctx_meta_.clear();
    ckpt_ctx_meta_.reserve(static_cast<std::size_t>(7 + pruned_tiers * (2 + hot_slots)));
    ckpt_ctx_meta_.push_back(k_df2_meta_magic);
    ckpt_ctx_meta_.push_back(k_df2_meta_ver);
    ckpt_ctx_meta_.push_back(checkpoint_length_);
    ckpt_ctx_meta_.push_back(pruned_tiers);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.active_tier);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.obs_count);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.win_pos);
    for (int t = 0; t < pruned_tiers; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        ckpt_ctx_meta_.push_back(static_cast<int32_t>(ckpt_shortlist_.miss_mask[tu]));
        ckpt_ctx_meta_.push_back(ckpt_shortlist_.hot_cursor[tu]);
        const auto& ring = ckpt_shortlist_.hot_ring[tu];
        ckpt_ctx_meta_.insert(ckpt_ctx_meta_.end(), ring.begin(), ring.begin() + hot_slots);
    }
    has_checkpoint_ = true;
}

void DFlash2::restore_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    suffix_hint_ = {};
    clear_preprojected();
    SEPPIA_CHECK(has_checkpoint_, "dflash2::restore_checkpoint: no saved checkpoint");
    CUDA_CHECK(cudaMemcpyAsync(kv_ring_base_, checkpoint_buf_, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    set_slot_length(0, checkpoint_length_);
    active_tier_ = ckpt_shortlist_.active_tier;
    obs_count_ = ckpt_shortlist_.obs_count;
    win_pos_ = ckpt_shortlist_.win_pos;
    miss_mask_ = ckpt_shortlist_.miss_mask;
    hot_cursor_ = ckpt_shortlist_.hot_cursor;
    hot_ring_ = ckpt_shortlist_.hot_ring;
    rebuild_hot_mask();
}

spec::CheckpointSpans DFlash2::checkpoint_spans() {
    return spec::CheckpointSpans{
        .read = {ConstDeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}},
        .write = {DeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}},
        .context_tokens = ckpt_ctx_meta_,
    };
}

bool DFlash2::parse_checkpoint_meta(std::span<const int32_t> ctx_tokens, int& out_length,
                                    ShortlistState& out_state) const noexcept {
    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int expected_pruned = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const std::size_t expected_size =
        static_cast<std::size_t>(7 + expected_pruned * (2 + hot_slots));
    if (ctx_tokens.size() != expected_size) return false;
    if (ctx_tokens[0] != k_df2_meta_magic || ctx_tokens[1] != k_df2_meta_ver) return false;
    const int ckpt_len = ctx_tokens[2];
    const int pruned = ctx_tokens[3];
    const int tier = ctx_tokens[4];
    const int obs = ctx_tokens[5];
    const int win = ctx_tokens[6];
    if (ckpt_len < 0 || pruned != expected_pruned) return false;
    if (tier < 0 || tier >= std::max(1, num_tiers_)) return false;
    if (obs < 0 || obs > 32 || win < 0 || win >= 32) return false;

    ShortlistState parsed{};
    parsed.active_tier = tier;
    parsed.obs_count = obs;
    parsed.win_pos = win;
    std::size_t off = 7;
    for (int t = 0; t < pruned; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        parsed.miss_mask[tu] = static_cast<uint32_t>(ctx_tokens[off++]);
        const int cur = ctx_tokens[off++];
        if (cur < 0 || cur >= hot_slots) return false;
        parsed.hot_cursor[tu] = cur;
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ctx_tokens[off++];
            if (id < -1 || id >= id_limit) return false;
            parsed.hot_ring[tu][static_cast<std::size_t>(s)] = id;
        }
    }
    out_length = ckpt_len;
    out_state = parsed;
    return true;
}

bool DFlash2::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    int parsed_len = 0;
    ShortlistState parsed_state{};
    if (!parse_checkpoint_meta(ctx_tokens, parsed_len, parsed_state)) return false;
    checkpoint_length_ = parsed_len;
    ckpt_shortlist_ = parsed_state;
    ckpt_ctx_meta_.assign(ctx_tokens.begin(), ctx_tokens.end());
    has_checkpoint_ = true;
    return true;
}

std::byte* DFlash2::slot_ring_base(int32_t slot_id) const noexcept {
    if (slot_id == 0) return kv_ring_base_;
    return static_cast<std::byte*>(extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].data());
}

__nv_bfloat16* DFlash2::slot_layer_k_ring(int32_t slot_id, int layer) const noexcept {
    const auto lu = static_cast<std::size_t>(layer);
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + layer_ring_offsets_[lu].k);
}

__nv_bfloat16* DFlash2::slot_layer_v_ring(int32_t slot_id, int layer) const noexcept {
    const auto lu = static_cast<std::size_t>(layer);
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + layer_ring_offsets_[lu].v);
}

spec::SlotCaps DFlash2::slot_caps() const noexcept {
    spec::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_max_batch_draft_slots;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = kv_ring_bytes_;
    return caps;
}

void DFlash2::init_slots(int neural_slots, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    graphs_.trim_where(
        [](const auto& entry) {
            return entry.key.kind == DFlashGraphKind::batch_draft ||
                   entry.key.kind == DFlashGraphKind::batch_commit;
        },
        stream);
    extra_kv_rings_.clear();
    slot_count_ = std::clamp(neural_slots, 1, k_max_batch_draft_slots);
    slots_initialized_ = true;
    batch_pending_slots_ = 0;
    slot_lengths_.fill(0);
    slot_lengths_[0] = length_;
    reset_staged_embed_anchors(stream);

    if (slot_count_ > 1) {
        extra_kv_rings_.reserve(static_cast<std::size_t>(slot_count_ - 1));
        for (int slot_idx = 1; slot_idx < slot_count_; ++slot_idx) {
            cuda::DeviceBuffer ring_buf(kv_ring_bytes_);
            ring_buf.zero_async(stream);
            extra_kv_rings_.push_back(std::move(ring_buf));
        }
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const std::size_t stage_bytes = static_cast<std::size_t>(k_max_batch_draft_rows) * row_bytes;
        auto embed_pinned = cuda::try_pin(stage_bytes);
        if (!embed_pinned) {
            perf::state().note("unpinned_host",
                               "dflash2: batch embed stage fell back to pageable host RAM");
        }
        batch_embed_host_stage_ = embed_pinned ? std::move(*embed_pinned)
                                               : cuda::PinnedHost::unpinned(stage_bytes);
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        auto* host_stage = batch_embed_host_stage_.data();
        for (int row = 0; row < k_max_batch_draft_rows; ++row) {
            std::memcpy(host_stage + static_cast<std::size_t>(row) * row_bytes, mask_row,
                        row_bytes);
        }
    } else {
        batch_embed_host_stage_.reset();
    }
}

void DFlash2::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                         std::size_t vram_floor_bytes) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (!use_cuda_graphs_ || slot_counts.empty()) return;
    graphs_.prepare(vram_floor_bytes, [&] {
        if (!slots_initialized_) {
            init_slots(slot_count_, stream);
        }
        kernels::prewarm_topk_attributes();
        sync_active_shortlist(stream);

        auto clear = [&] {
            for (int i = 0; i < slot_count_; ++i) reset_slot(i, stream);
            CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
            CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
            cuda::sync_setup(stream);
        };
        try {
            ensure_graph(stream, vram_floor_bytes);
            if (cfg_.num_layers <= k_max_batch_layers) {
                prepare_draft_buckets(slot_counts, verify_row_cap, stream, vram_floor_bytes);
                if (ctx_kv_proj_dev_ && commit_taps_stage_dev_) {
                    prepare_commit_buckets(verify_row_cap, stream);
                }
            }
        } catch (...) {
            clear();
            throw;
        }
        clear();
    });
}

void DFlash2::prepare_draft_buckets(std::span<const int> slot_counts, int verify_row_cap,
                                    Stream stream, std::size_t vram_floor_bytes) {
    struct DraftWarmItem {
        int active_slot_count = 0;
        int target_nodes = 0;
        int block_tokens = 0;
        int tree_tier = 0;
        bool is_tree = false;
    };

    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    const int tier_count = std::max(1, num_tiers_);
    std::vector<DraftWarmItem> items;
    items.reserve(slot_counts.size() * 5u);
    int boundary_needed = 0;
    int middle_needed = 0;

    for (int count : slot_counts) {
        if (count < 1 || count > slot_count_) continue;
        const int active_slot_count = bucket_batch_slots(count, slot_count_);
        const int slot_row_cap = effective_draft_row_cap(active_slot_count, verify_row_cap);
        const int lin_block = batch_block_size(active_slot_count, slot_row_cap, cfg_.block_size);
        const int tree_block =
            supports_tree_mode()
                ? spec::batch_tree_nodes(active_slot_count, slot_row_cap, cfg_.block_size - 1)
                : 0;
        std::array<std::pair<int, bool>, 5> configs{};
        int config_count = 0;
        configs[static_cast<std::size_t>(config_count++)] = {lin_block, false};
        if (tree_block >= 4) {
            const spec::CanonicalBatchTreeWidths canon =
                spec::canonical_batch_tree_widths(active_slot_count, slot_row_cap, tree_block);
            for (int i = 0; i < canon.count; ++i) {
                configs[static_cast<std::size_t>(config_count++)] = {
                    canon.widths[static_cast<std::size_t>(i)], true};
            }
        }
        for (int ci = 0; ci < config_count; ++ci) {
            const auto [target_nodes, is_tree] = configs[static_cast<std::size_t>(ci)];
            const int block_tokens =
                is_tree ? std::min(cfg_.block_size, target_nodes) : target_nodes;
            const int tree_tier = is_tree ? (target_nodes <= 16 ? 16 : 64) : 0;
            if (block_tokens < 2 || active_slot_count * block_tokens > k_max_batch_draft_rows) {
                continue;
            }
            const bool duplicate = std::ranges::any_of(items, [&](const DraftWarmItem& prev) {
                return prev.active_slot_count == active_slot_count &&
                       prev.block_tokens == block_tokens && prev.is_tree == is_tree &&
                       prev.tree_tier == tree_tier;
            });
            if (duplicate) continue;
            items.push_back({active_slot_count, target_nodes, block_tokens, tree_tier, is_tree});
            for (int tier = 0; tier < tier_count; ++tier) {
                if (graphs_.prepared(DFlashGraphKey{.kind = DFlashGraphKind::batch_draft,
                                                    .num_slots = active_slot_count,
                                                    .block_size = block_tokens,
                                                    .tier_idx = tier,
                                                    .target_nodes = tree_tier,
                                                    .flag = is_tree})) {
                    continue;
                }
                if (is_boundary_shortlist_tier(tier, tier_count)) ++boundary_needed;
                else ++middle_needed;
            }
        }
    }

    const int remaining_slots = std::max(
        0, static_cast<int>(k_max_dflash_graphs) - static_cast<int>(graphs_.entries.size()));
    const int slots_for_middle = std::max(0, remaining_slots - boundary_needed);
    const std::size_t avail_above_floor_bytes =
        cuda::try_available_vram_above_floor(-1, vram_floor_bytes).value_or(0);
    bool warm_middle = should_warm_middle_shortlist_tiers(
        tier_count, avail_above_floor_bytes, middle_needed, slots_for_middle);
    if (middle_needed > 0 && !warm_middle) {
        perf::state().note("dflash2_middle_tier_warmup_skipped",
                           "tight VRAM headroom; warming boundary shortlist tiers only");
    }

    for (const DraftWarmItem& item : items) {
        bool need_any_tier = false;
        for (int tier = 0; tier < tier_count; ++tier) {
            if (!is_boundary_shortlist_tier(tier, tier_count) && !warm_middle) continue;
            if (!graphs_.prepared(DFlashGraphKey{.kind = DFlashGraphKind::batch_draft,
                                                 .num_slots = item.active_slot_count,
                                                 .block_size = item.block_tokens,
                                                 .tier_idx = tier,
                                                 .target_nodes = item.tree_tier,
                                                 .flag = item.is_tree})) {
                need_any_tier = true;
                break;
            }
        }
        if (!need_any_tier) continue;

        if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
            cuda::sync_stage(batch_draft_h2d_done_);
            batch_draft_h2d_inflight_ = false;
        }
        BatchDeviceInputs& host_in = host_params->in;
        host_in = {};
        host_in.num_slots = item.active_slot_count;
        host_in.block_size = item.block_tokens;
        host_in.tree_target_nodes = item.is_tree ? item.target_nodes : 0;
        for (int batch_idx = 0; batch_idx < item.active_slot_count; ++batch_idx) {
            host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
            host_in.prefix_lens[batch_idx] = 0;
            host_in.temperatures[batch_idx] = 0.0f;
            host_in.rng_seeds[batch_idx] = 0;
            host_in.rng_counters[batch_idx] = 0;
            host_in.has_gumbel[batch_idx] = 0;
            for (int pos = 0; pos < item.block_tokens; ++pos) {
                host_in.block_ids[batch_idx * item.block_tokens + pos] = cfg_.mask_token_id;
            }
            for (int layer = 0; layer < cfg_.num_layers; ++layer) {
                host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(batch_idx, layer);
                host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(batch_idx, layer);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                                   cudaMemcpyHostToDevice, stream));
        if (batch_draft_h2d_done_) {
            try {
                batch_draft_h2d_done_.record(stream);
                batch_draft_h2d_inflight_ = true;
            } catch (...) {
                cuda::drain_teardown(stream);
                batch_draft_h2d_inflight_ = false;
                throw;
            }
        }

        for_each_shortlist_tier(tier_count, warm_middle, stream, [&](int tier) {
            const DFlashGraphKey key{.kind = DFlashGraphKind::batch_draft,
                                     .num_slots = item.active_slot_count,
                                     .block_size = item.block_tokens,
                                     .tier_idx = tier,
                                     .target_nodes = item.tree_tier,
                                     .flag = item.is_tree};
            if (graphs_.prepared(key)) return;
            auto run_pass = [&]() {
                nn::Ctx ctx = scratch_ctx(stream);
                run_draft_pass(ctx, tier, item.is_tree, item.active_slot_count, item.block_tokens,
                               item.tree_tier);
            };
            run_pass();
            cuda::sync_setup(stream);
            batch_draft_h2d_inflight_ = false;
            (void)cuda::prepare_graph(graphs_, key, stream, run_pass);
        });
    }
}

void DFlash2::prepare_commit_buckets(int verify_row_cap, Stream stream) {
    const int stage_rows = std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows);
    const int rows = verify_row_cap > 0 ? std::min(stage_rows, verify_row_cap) : stage_rows;
    if (rows <= 0) return;
    const int stride = cfg_.num_taps() * cfg_.hidden_size;
    CUDA_CHECK(cudaMemsetAsync(commit_taps_stage_dev_, 0,
                               static_cast<std::size_t>(stage_rows) * stride * sizeof(uint16_t),
                               stream));
    const auto* taps = reinterpret_cast<const uint16_t*>(commit_taps_stage_dev_);
    const std::vector<int32_t> tokens(rows, cfg_.mask_token_id);
    std::array<spec::ObserveSlot, k_max_batch_draft_slots> slots{};
    for (int first = 1; first <= rows;) {
        const int bucket = pick_commit_proj_bucket(first, stage_rows);
        const int n = std::min(rows, bucket);
        first = bucket + 1;
        const int count = std::min(slot_count_, n);
        const bool direct = count == 1 && n <= cfg_.block_size && n <= ring_slots_;
        const DFlashGraphKey projected{
            .kind = DFlashGraphKind::batch_commit, .rows = bucket, .flag = false};
        const DFlashGraphKey fused{
            .kind = DFlashGraphKind::batch_commit, .rows = bucket, .flag = true};
        const bool project = supports_bg_context_proj(n) && !graphs_.prepared(projected);
        const bool fuse = !direct && !graphs_.prepared(fused);
        if (!project && !fuse) continue;

        int offset = 0;
        for (int i = 0; i < count; ++i) {
            const int accepted = n / count + (i < n % count);
            slots[i] = {i, 1, offset, accepted};
            offset += accepted;
        }
        nn::Ctx ctx = scratch_ctx(stream);
        run_commit_proj(ctx, commit_taps_stage_dev_, bucket);
        cuda::sync_setup(stream);
        const auto commit = [&] {
            observe_slots(std::span(slots).first(count), std::span(tokens).first(n), taps, stride,
                          stream);
        };
        if (project) {
            note_context_preprojected(taps, n);
            commit();
        }
        if (fuse) commit();
    }
}

void DFlash2::reset_slot(int32_t slot_id, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    clear_preprojected();
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        batch_draft_done_.wait(stream);
    }
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
    set_slot_length(slot_id, 0);
}

void DFlash2::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    clear_preprojected();
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        batch_draft_done_.wait(stream);
    }
    const int clamped_prefix = std::max(0, prefix_tokens);
    const int prev_length = slot_length(slot_id);
    if (ring_prefix_overwritten(prev_length, clamped_prefix, min_layer_ring_slots())) {
        if (slot_id == 0) {
            CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
        } else {
            extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
        }
        set_slot_length(slot_id, 0);
        return;
    }
    set_slot_length(slot_id, clamped_prefix);
}

void DFlash2::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                           const uint16_t* taps_bf16_dev, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) return;
    const int total_rows = static_cast<int>(tokens.size());
    if (preprojected_taps_dev_ == taps_bf16_dev && preprojected_rows_ >= total_rows &&
        ctx_kv_proj_dev_ != nullptr) {
        const std::array<spec::ObserveSlot, 1> obs{
            spec::ObserveSlot{slot_id, start_token_pos + 1, 0, total_rows}};
        observe_slots(obs, tokens, taps_bf16_dev, cfg_.num_taps() * cfg_.hidden_size, stream);
        return;
    }
    if (slot_id == 0) {
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
        return;
    }
    observe_tokens(tokens);
    const int skip_rows = total_rows > ring_slots_ ? (total_rows - ring_slots_) : 0;
    const std::size_t tap_stride_elems =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    const auto* taps_base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    for (int row_offset = skip_rows; row_offset < total_rows; row_offset += k_ctx_chunk_rows) {
        const int chunk_rows = std::min(k_ctx_chunk_rows, total_rows - row_offset);
        const BatchCommitSegment segment{
            slot_id, 0, chunk_rows, static_cast<int64_t>(start_token_pos + row_offset)};
        nn::Ctx ctx = scratch_ctx(stream);
        run_commit(ctx, taps_base + static_cast<std::size_t>(row_offset) * tap_stride_elems,
                   chunk_rows, &segment, 1);
    }
    set_slot_length(slot_id, start_token_pos + total_rows);
}

void DFlash2::upload_commit_rings(std::span<const BatchCommitSegment> segments, int layer_begin,
                                  int layer_count, Stream stream) {
    SEPPIA_CHECK(batch_params_dev_ != nullptr && batch_io_pinned_.data() != nullptr,
                 "dflash2::upload_commit_rings: missing batch ring staging");
    SEPPIA_CHECK(layer_begin >= 0 && layer_count > 0 && layer_count <= k_max_batch_layers &&
                     layer_begin + layer_count <= cfg_.num_layers,
                 "dflash2::upload_commit_rings: layer range out of bounds");
    SEPPIA_CHECK(!segments.empty() && static_cast<int>(segments.size()) <= k_max_batch_draft_slots,
                 "dflash2::upload_commit_rings: segment count out of bounds");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    SEPPIA_CHECK(cap_status == cudaStreamCaptureStatusNone,
                 "dflash2::upload_commit_rings: cannot upload BatchCommitRings during capture");
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    auto* const host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    const int seg_count = static_cast<int>(segments.size());
    for (int offset = 0; offset < layer_count; ++offset) {
        const int layer = layer_begin + offset;
        BatchCommitRings& rings = host_params->commit_rings[offset];
        rings.segment_count = seg_count;
        for (int i = 0; i < seg_count; ++i) {
            rings.segments[i] = segments[static_cast<std::size_t>(i)];
            rings.k_rings[i] = slot_layer_k_ring(rings.segments[i].slot_id, layer);
            rings.v_rings[i] = slot_layer_v_ring(rings.segments[i].slot_id, layer);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(batch_params_dev_->commit_rings, host_params->commit_rings,
                               static_cast<std::size_t>(layer_count) * sizeof(BatchCommitRings),
                               cudaMemcpyHostToDevice, stream));
    if (batch_commit_h2d_done_) {
        try {
            batch_commit_h2d_done_.record(stream);
            batch_commit_h2d_inflight_ = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            throw;
        }
    }
}

void DFlash2::store_preprojected_commit_rings(std::span<const BatchCommitSegment> segments,
                                              int max_row_end, Stream stream) {
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if ((l % k_max_batch_layers) == 0) {
            upload_commit_rings(segments, l, std::min(k_max_batch_layers, cfg_.num_layers - l),
                                stream);
        }
        const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
        const __nv_bfloat16* kv =
            ctx_kv_proj_dev_ +
            static_cast<std::size_t>(l) *
                static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
        BatchCommitRings* rings_dev = &batch_params_dev_->commit_rings[l % k_max_batch_layers];
        kernels::fused_kv_norm_rope_store_dev(
            kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), rings_dev, max_row_end,
            cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta,
            layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
    }
}

void DFlash2::observe_slots(std::span<const spec::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                            Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const uint16_t* const preproj_taps = preprojected_taps_dev_;
    const int preproj_rows = preprojected_rows_;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (slots.empty() || taps_bf16_dev == nullptr || tap_row_stride_elems <= 0) return;

    const int tap_cols = cfg_.num_taps() * cfg_.hidden_size;
    std::array<BatchCommitSegment, k_max_batch_draft_slots> segments{};
    std::array<BatchCommitSegment, k_max_batch_draft_slots> sparse_segments{};
    std::array<int, k_max_batch_draft_slots> source_row_offsets{};
    std::array<uint8_t, k_max_batch_draft_slots> seg_has_tree{};
    std::array<std::array<int8_t, seppia::kernels::k_max_tree_nodes>, k_max_batch_draft_slots>
        seg_tree_paths{};
    int segment_count = 0;
    int total_rows = 0;
    int max_row_end = 0;
    bool is_contiguous = (tap_row_stride_elems == tap_cols);
    bool overflow = false;

    for (const spec::ObserveSlot& slot : slots) {
        if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) continue;
        const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
        const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
        if (row_offset + token_count > accepted_token_ids.size()) continue;
        if (segment_count >= k_max_batch_draft_slots) {
            overflow = true;
            break;
        }
        if (slot.offset_rows != total_rows) is_contiguous = false;
        const int64_t commit_start = static_cast<int64_t>(std::max(0, slot.start_pos - 1));
        const auto seg_u = static_cast<std::size_t>(segment_count);
        segments[seg_u] =
            BatchCommitSegment{slot.slot_id, total_rows, slot.accepted_tokens, commit_start};
        sparse_segments[seg_u] =
            BatchCommitSegment{slot.slot_id, slot.offset_rows, slot.accepted_tokens, commit_start};
        source_row_offsets[seg_u] = slot.offset_rows;
        int slot_max_end = slot.offset_rows + slot.accepted_tokens;
        if (slot.has_tree_path && slot.accepted_tokens <= seppia::kernels::k_max_tree_nodes) {
            bool non_contig = false;
            for (int j = 0; j < slot.accepted_tokens; ++j) {
                const int8_t p = slot.tree_path[static_cast<std::size_t>(j)];
                sparse_segments[seg_u].tree_path[j] = p;
                seg_tree_paths[seg_u][static_cast<std::size_t>(j)] = p;
                if (static_cast<int>(p) != j) non_contig = true;
                slot_max_end = std::max(slot_max_end, slot.offset_rows + static_cast<int>(p) + 1);
            }
            if (non_contig) {
                sparse_segments[seg_u].has_tree_path = 1u;
                seg_has_tree[seg_u] = 1u;
                is_contiguous = false;
            }
        }
        total_rows += slot.accepted_tokens;
        max_row_end = std::max(max_row_end, slot_max_end);
        ++segment_count;
    }
    if (segment_count == 0 || total_rows == 0) return;

    auto run_graphed_commit_store =
        [&](const std::array<BatchCommitSegment, k_max_batch_draft_slots>& segs, int rows,
            bool include_proj) -> bool {
        if (!use_cuda_graphs_ || batch_params_dev_ == nullptr ||
            batch_io_pinned_.data() == nullptr || cfg_.num_layers > k_max_batch_layers ||
            ctx_kv_proj_dev_ == nullptr || rows > ctx_kv_proj_max_rows_ ||
            rows > k_max_batch_draft_rows) {
            return false;
        }
        upload_commit_rings(
            std::span<const BatchCommitSegment>(segs.data(),
                                                static_cast<std::size_t>(segment_count)),
            0, cfg_.num_layers, stream);
        const int row_bucket =
            pick_commit_proj_bucket(rows, std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows));
        auto emit_commit = [&]() {
            if (include_proj) {
                nn::Ctx ctx = scratch_ctx(stream);
                run_commit_proj(ctx, commit_taps_stage_dev_, row_bucket);
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store_dev(
                    kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight),
                    &batch_params_dev_->commit_rings[l], row_bucket, cfg_.num_kv_heads,
                    cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta,
                    layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
            }
        };
        const DFlashGraphKey key{
            .kind = DFlashGraphKind::batch_commit, .rows = row_bucket, .flag = include_proj};
        const auto replay = cuda::capture_or_replay(graphs_, key, stream, emit_commit);
        if (replay.status == cuda::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_commit_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            emit_commit();
        }
        return true;
    };

    if (!overflow && preproj_taps == taps_bf16_dev && preproj_rows >= max_row_end &&
        max_row_end > 0 && ctx_kv_proj_dev_ != nullptr) {
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = sparse_segments[static_cast<std::size_t>(seg_idx)];
            observe_tokens(accepted_token_ids.subspan(
                static_cast<std::size_t>(segment.row_offset),
                static_cast<std::size_t>(segment.row_count)));
            set_slot_length(segment.slot_id,
                            static_cast<int>(segment.start_pos) + segment.row_count);
        }
        if (run_graphed_commit_store(sparse_segments, max_row_end, false)) return;
        store_preprojected_commit_rings(
            std::span<const BatchCommitSegment>(sparse_segments.data(),
                                                static_cast<std::size_t>(segment_count)),
            max_row_end, stream);
        return;
    }

    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    const bool can_pack =
        !overflow && total_rows <= k_ctx_chunk_rows &&
        (is_contiguous || (total_rows <= stage_rows && commit_taps_stage_dev_ != nullptr));
    if (!can_pack) {
        perf::state().note("dflash2_observe_slots_slowpath",
                           overflow ? "segment count exceeded k_max_batch_draft_slots"
                                    : "total rows exceeded stage or chunk cap");
        const auto* src_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(tap_cols) * sizeof(__nv_bfloat16);
        for (const spec::ObserveSlot& slot : slots) {
            if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) {
                continue;
            }
            const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
            const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
            if (row_offset + token_count > accepted_token_ids.size()) continue;
            bool non_contig_tree = false;
            if (slot.has_tree_path && slot.accepted_tokens <= seppia::kernels::k_max_tree_nodes) {
                for (int j = 0; j < slot.accepted_tokens; ++j) {
                    if (static_cast<int>(slot.tree_path[static_cast<std::size_t>(j)]) != j) {
                        non_contig_tree = true;
                        break;
                    }
                }
            }
            if ((non_contig_tree || tap_row_stride_elems != tap_cols) &&
                commit_taps_stage_dev_ != nullptr && stage_rows > 0) {
                const int start_pos = std::max(0, slot.start_pos - 1);
                const int chunk_cap = std::min(stage_rows, k_ctx_chunk_rows);
                for (int off = 0; off < slot.accepted_tokens; off += chunk_cap) {
                    const int chunk = std::min(chunk_cap, slot.accepted_tokens - off);
                    for (int j = 0; j < chunk; ++j) {
                        const int src_rel =
                            non_contig_tree
                                ? static_cast<int>(
                                      slot.tree_path[static_cast<std::size_t>(off + j)])
                                : (off + j);
                        const int s_row = slot.offset_rows + src_rel;
                        CUDA_CHECK(cudaMemcpyAsync(
                            commit_taps_stage_dev_ +
                                static_cast<std::size_t>(j) * static_cast<std::size_t>(tap_cols),
                            src_taps + static_cast<std::size_t>(s_row) *
                                           static_cast<std::size_t>(tap_row_stride_elems),
                            row_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                    observe_tokens(accepted_token_ids.subspan(
                        row_offset + static_cast<std::size_t>(off),
                        static_cast<std::size_t>(chunk)));
                    const BatchCommitSegment seg{
                        slot.slot_id, 0, chunk, static_cast<int64_t>(start_pos + off)};
                    nn::Ctx ctx = scratch_ctx(stream);
                    run_commit(ctx, commit_taps_stage_dev_, chunk, &seg, 1);
                    set_slot_length(slot.slot_id, start_pos + off + chunk);
                }
            } else {
                const uint16_t* slot_taps =
                    taps_bf16_dev + static_cast<int64_t>(slot.offset_rows) * tap_row_stride_elems;
                observe_slot(slot.slot_id, std::max(0, slot.start_pos - 1),
                             accepted_token_ids.subspan(row_offset, token_count), slot_taps,
                             stream);
            }
        }
        return;
    }

    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        observe_tokens(accepted_token_ids.subspan(
            static_cast<std::size_t>(source_row_offsets[static_cast<std::size_t>(seg_idx)]),
            static_cast<std::size_t>(segment.row_count)));
    }

    const __nv_bfloat16* commit_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (!is_contiguous) {
        const auto* src_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(tap_cols) * sizeof(__nv_bfloat16);
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const auto seg_u = static_cast<std::size_t>(seg_idx);
            const BatchCommitSegment& segment = segments[seg_u];
            const int src_row = source_row_offsets[seg_u];
            __nv_bfloat16* dst_ptr = commit_taps_stage_dev_ +
                                     static_cast<std::size_t>(segment.row_offset) *
                                         static_cast<std::size_t>(tap_cols);
            if (seg_has_tree[seg_u] != 0u) {
                for (int j = 0; j < segment.row_count; ++j) {
                    const int s_row =
                        src_row +
                        static_cast<int>(seg_tree_paths[seg_u][static_cast<std::size_t>(j)]);
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst_ptr + static_cast<std::size_t>(j) * static_cast<std::size_t>(tap_cols),
                        src_taps + static_cast<std::size_t>(s_row) *
                                       static_cast<std::size_t>(tap_row_stride_elems),
                        row_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            } else if (tap_row_stride_elems == tap_cols) {
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_ptr,
                    src_taps +
                        static_cast<std::size_t>(src_row) * static_cast<std::size_t>(tap_cols),
                    static_cast<std::size_t>(segment.row_count) * row_bytes,
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    dst_ptr, row_bytes,
                    src_taps + static_cast<std::size_t>(src_row) *
                                   static_cast<std::size_t>(tap_row_stride_elems),
                    static_cast<std::size_t>(tap_row_stride_elems) * sizeof(__nv_bfloat16),
                    row_bytes, static_cast<std::size_t>(segment.row_count),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        commit_ptr = commit_taps_stage_dev_;
    }

    if (segment_count == 1 && segments[0].slot_id == 0 && total_rows <= cfg_.block_size &&
        total_rows <= ring_slots_ && use_cuda_graphs_ && solo_graphs_armed_) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        kernels::set_commit_pos(params_dev_, segments[0].start_pos, stream);
        launch_commit_graph(total_rows, stream);
        set_slot_length(0, static_cast<int>(segments[0].start_pos) + total_rows);
        return;
    }

    if (use_cuda_graphs_ && ctx_kv_proj_dev_ != nullptr && commit_taps_stage_dev_ != nullptr &&
        total_rows <= ctx_kv_proj_max_rows_ && total_rows <= k_max_batch_draft_rows) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (!run_graphed_commit_store(segments, total_rows, true)) {
            nn::Ctx ctx = scratch_ctx(stream);
            run_commit(ctx, commit_taps_stage_dev_, total_rows, segments.data(), segment_count);
        }
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
            set_slot_length(segment.slot_id,
                            static_cast<int>(segment.start_pos) + segment.row_count);
        }
        return;
    }

    nn::Ctx ctx = scratch_ctx(stream);
    run_commit(ctx, commit_ptr, total_rows, segments.data(), segment_count);
    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        set_slot_length(segment.slot_id, static_cast<int>(segment.start_pos) + segment.row_count);
    }
}

spec::BatchProposeHandle DFlash2::propose_slots_begin(std::span<const spec::ProposeSlot> slots,
                                                      int verify_row_cap, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        cuda::sync_download(batch_draft_done_);
    }
    batch_pending_slots_ = 0;
    if (slots.empty() || cfg_.num_layers > k_max_batch_layers) {
        return {};
    }
    if (!slots_initialized_) {
        init_slots(slot_count_, stream);
    }

    std::array<int, k_max_batch_draft_slots> valid_indices{};
    int active_slot_count = 0;
    for (std::size_t i = 0; i < slots.size() && active_slot_count < k_max_batch_draft_slots; ++i) {
        const spec::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        valid_indices[static_cast<std::size_t>(active_slot_count++)] = static_cast<int>(i);
    }
    if (active_slot_count == 0) return {};

    std::sort(valid_indices.begin(), valid_indices.begin() + active_slot_count,
              [&](int lhs, int rhs) {
                  return slots[static_cast<std::size_t>(lhs)].slot_id <
                         slots[static_cast<std::size_t>(rhs)].slot_id;
              });

    const int exec_slots = bucket_batch_slots(active_slot_count, slot_count_);
    const int slot_row_cap = effective_draft_row_cap(exec_slots, verify_row_cap);
    bool want_tree = supports_tree_mode() && exec_slots <= seppia::kernels::k_max_batch_tree_slots;
    int target_nodes = std::min(seppia::kernels::k_max_tree_nodes, slot_row_cap / exec_slots);
    for (int batch_idx = 0; want_tree && batch_idx < active_slot_count; ++batch_idx) {
        const spec::ProposeSlot& req =
            slots[static_cast<std::size_t>(valid_indices[static_cast<std::size_t>(batch_idx)])];
        if (!req.want_tree) {
            want_tree = false;
            break;
        }
        target_nodes = std::min(target_nodes, req.max_draft_tokens + 1);
    }
    if (want_tree) {
        const int tree_cap = spec::batch_tree_nodes(exec_slots, slot_row_cap, cfg_.block_size - 1);
        const int snapped =
            spec::canonical_batch_tree_widths(exec_slots, slot_row_cap, tree_cap)
                .floor_width(target_nodes);
        if (snapped < 4 || exec_slots * snapped > k_max_batch_draft_rows) {
            want_tree = false;
        } else {
            target_nodes = snapped;
        }
    }
    const int block_tokens = want_tree
                                 ? std::min(cfg_.block_size, target_nodes)
                                 : batch_block_size(exec_slots, slot_row_cap, cfg_.block_size);
    const int tree_nodes = want_tree ? target_nodes : 0;
    const int tree_tier = want_tree ? (tree_nodes <= 16 ? 16 : 64) : 0;
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    BatchDeviceInputs& host_in = host_params->in;
    host_in.num_slots = exec_slots;
    host_in.block_size = block_tokens;
    host_in.tree_target_nodes = tree_nodes;

    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int request_idx = valid_indices[static_cast<std::size_t>(batch_idx)];
        const spec::ProposeSlot& req = slots[static_cast<std::size_t>(request_idx)];
        const int32_t safe_anchor = spec::sanitize_token_id(req.anchor_token_id, cfg_.mask_token_id);
        const std::array<int32_t, 1> anchor_token_arr{safe_anchor};
        observe_tokens(anchor_token_arr);

        host_in.anchor_tokens[batch_idx] = safe_anchor;
        host_in.prefix_lens[batch_idx] = static_cast<int64_t>(req.token_pos);
        const bool use_gumbel = req.has_gumbel_coupling && (req.temperature > 0.0f);
        host_in.temperatures[batch_idx] = (req.temperature > 0.0f) ? req.temperature : 0.0f;
        host_in.rng_seeds[batch_idx] = req.rng_seed;
        host_in.rng_counters[batch_idx] = req.rng_counter;
        host_in.has_gumbel[batch_idx] = use_gumbel ? uint8_t{1} : uint8_t{0};
        host_in.block_ids[batch_idx * block_tokens] = safe_anchor;
        for (int pos = 1; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(req.slot_id, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(req.slot_id, layer);
        }
        batch_request_indices_[static_cast<std::size_t>(batch_idx)] = request_idx;
        batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)] =
            std::min({req.max_draft_tokens, max_tokens_, block_tokens - 1});
    }
    for (int batch_idx = active_slot_count; batch_idx < exec_slots; ++batch_idx) {
        host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
        host_in.prefix_lens[batch_idx] = 0;
        host_in.temperatures[batch_idx] = 0.0f;
        host_in.rng_seeds[batch_idx] = 0;
        host_in.rng_counters[batch_idx] = 0;
        host_in.has_gumbel[batch_idx] = 0;
        for (int pos = 0; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(0, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(0, layer);
        }
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* embed_base = static_cast<const std::byte*>(shared_.embed.data);
        const auto* mask_row = embed_base + static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        const int total_rows = exec_slots * block_tokens;
        auto* host_stage = batch_embed_host_stage_.data();
        if (host_stage != nullptr && total_rows <= k_max_batch_draft_rows) {
            const bool need_mask_fill = (staged_embed_block_tokens_ != block_tokens ||
                                         staged_embed_slot_count_ < exec_slots);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const int row_base = batch_idx * block_tokens;
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                std::memcpy(host_stage + static_cast<std::size_t>(row_base) * row_bytes, anchor_row,
                            row_bytes);
                if (need_mask_fill) {
                    for (int pos = 1; pos < block_tokens; ++pos) {
                        std::memcpy(
                            host_stage + static_cast<std::size_t>(row_base + pos) * row_bytes,
                            mask_row, row_bytes);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, host_stage,
                                       static_cast<std::size_t>(total_rows) * row_bytes,
                                       cudaMemcpyHostToDevice, stream));
        } else {
            if (staged_embed_block_tokens_ != block_tokens) reset_staged_embed_anchors(stream);
            auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_base + static_cast<std::size_t>(batch_idx * block_tokens) * row_bytes,
                    anchor_row, row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        staged_embed_block_tokens_ = block_tokens;
        staged_embed_slot_count_ = exec_slots;
    }

    sync_active_shortlist(stream);
    CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                               cudaMemcpyHostToDevice, stream));
    if (batch_draft_h2d_done_) {
        batch_draft_h2d_done_.record(stream);
        batch_draft_h2d_inflight_ = true;
    }

    auto run_pass = [&]() {
        nn::Ctx ctx = scratch_ctx(stream);
        run_draft_pass(ctx, active_tier_, want_tree, exec_slots, block_tokens, tree_tier);
    };
    if (use_cuda_graphs_) {
        kernels::prewarm_topk_attributes();
        const DFlashGraphKey key{.kind = DFlashGraphKind::batch_draft,
                                 .num_slots = exec_slots,
                                 .block_size = block_tokens,
                                 .tier_idx = active_tier_,
                                 .target_nodes = tree_tier,
                                 .flag = want_tree};
        const auto replay = cuda::capture_or_replay(graphs_, key, stream, run_pass);
        if (replay.status == cuda::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            run_pass();
        }
    } else {
        run_pass();
    }

    CUDA_CHECK(cudaMemcpyAsync(&host_params->out, &batch_params_dev_->out,
                               sizeof(BatchDeviceOutputs), cudaMemcpyDeviceToHost, stream));
    batch_draft_done_.record(stream);
    batch_pending_slots_ = active_slot_count;
    spec::BatchProposeHandle handle{};
    handle.slot_count = active_slot_count;
    handle.max_draft_tokens = want_tree ? (tree_nodes - 1) : (block_tokens - 1);
    handle.pending = true;
    handle.has_slot_trees = want_tree;
    handle.tree_nodes = tree_nodes;
    handle.draft_tokens_dev = batch_params_dev_->out.draft_tokens;
    handle.slot_trees_dev = want_tree ? batch_params_dev_->out.slot_trees : nullptr;
    handle.draft_stride_tokens = k_max_block_size;
    handle.request_to_batch_idx.fill(-1);
    handle.draft_counts.fill(0);
    handle.has_slot_draft_counts = true;
    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int req_idx = batch_request_indices_[static_cast<std::size_t>(batch_idx)];
        if (batch_idx < spec::k_max_handle_slots) {
            handle.draft_counts[static_cast<std::size_t>(batch_idx)] = static_cast<int8_t>(std::min(
                handle.max_draft_tokens, batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)]));
        }
        if (req_idx >= 0 && req_idx < spec::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(batch_idx);
        }
    }
    return handle;
}

void DFlash2::consume_pending_device_draft(const spec::BatchProposeHandle& handle, Stream stream) {
    (void)stream;
    if (!handle.pending) return;
    batch_pending_slots_ = 0;
}

void DFlash2::propose_slots_end(const spec::BatchProposeHandle& handle,
                                std::span<int32_t> out_tokens, std::span<float> out_confs,
                                std::span<int32_t> out_counts, int slot_stride_tokens,
                                Stream stream) {
    (void)stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || batch_pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    cuda::sync_download(batch_draft_done_);
    const BatchDeviceOutputs& host_out =
        reinterpret_cast<const BatchDeviceParams*>(batch_io_pinned_.data())->out;
    for (int batch_idx = 0; batch_idx < batch_pending_slots_; ++batch_idx) {
        const auto request_idx =
            static_cast<std::size_t>(batch_request_indices_[static_cast<std::size_t>(batch_idx)]);
        if (request_idx >= out_counts.size()) continue;
        const int copy_tokens = std::clamp(
            host_out.draft_counts[batch_idx], 0,
            std::min(batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)],
                     slot_stride_tokens));
        if (copy_tokens <= 0) continue;
        const std::size_t dst_offset = request_idx * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* draft_tokens = host_out.draft_tokens + batch_idx * k_max_block_size;
        const float* draft_confs = host_out.draft_confidences + batch_idx * k_max_block_size;
        for (int tok_idx = 0; tok_idx < copy_tokens; ++tok_idx) {
            const std::size_t dst_idx = dst_offset + static_cast<std::size_t>(tok_idx);
            if (dst_idx < out_tokens.size()) out_tokens[dst_idx] = draft_tokens[tok_idx];
            if (dst_idx < out_confs.size()) out_confs[dst_idx] = draft_confs[tok_idx];
        }
        out_counts[request_idx] = copy_tokens;
    }
    batch_pending_slots_ = 0;
}

std::unique_ptr<spec::Drafter> make_dflash2(const spec::Settings& settings,
                                            const gpu::Facts& facts, bool use_cuda_graphs,
                                            const std::filesystem::path& model_path,
                                            const spec::SharedWeights& shared_weights,
                                            int max_ctx_tokens, Stream stream) {
    return std::make_unique<DFlash2>(settings, facts, use_cuda_graphs, model_path, shared_weights,
                                     max_ctx_tokens, stream);
}

}  // namespace seppia::spec::dflash2
