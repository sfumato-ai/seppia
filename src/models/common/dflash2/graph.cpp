#include "models/common/dflash2/internal.h"

#include "core/admission.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/mul1.h"
#include "kernels/norm/norm.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::dflash2 {
namespace {

struct DraftView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    std::span<const int> layer_ring_slots;
    int valid_vocab = 0;
    int global_valid_vocab = 0;
    const int32_t* row_map_dev = nullptr;
    const int32_t* strip_map_dev = nullptr;
    int map_strips = 0;
    int max_tokens = 0;
    float min_confidence = 0.0f;
    float step_cost_ratio = 0.0f;
    float c0_ratio = 0.0f;
    nn::Embedding embed{};
    nn::LmHead lm_head{};
    nn::RmsNorm<__nv_bfloat16> final_norm{};
    nn::Linear selector_proj{};
    weights::Dense pred_codebook{};
    weights::Dense succ_codebook{};
    std::span<const LayerWeights> layers;
    DeviceParams* params = nullptr;
    BatchDeviceParams* batch_params = nullptr;
    int batch_num_slots = 0;
    int batch_block_size = 0;
    const __nv_bfloat16* embed_stage_dev = nullptr;
    const void* compact_q4_dev = nullptr;
    int compact_q4_prefix_vocab = 0;
    bool tree_mode = false;
    int tree_target_nodes = 0;
};

struct CommitView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    std::span<const int> layer_ring_slots;
    nn::Linear fc{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm{};
    std::span<const LayerWeights> layers;
    BatchCommitRings* commit_rings_dev = nullptr;
};

weights::Dense dispatch_weight(weights::Dense w) noexcept {
    alignas(256) static constexpr std::byte k_aligned[256]{};
    if (!w.data) {
        w.data = k_aligned;
        if (!w.scales && weights::dense_spec(w.format).needs_scales) w.scales = k_aligned;
    }
    return w;
}

bool can_fp8_a16_forward(const nn::Linear& lin, int rows) noexcept {
    if (rows <= 0 || lin.has_bias() || lin.w.format != weights::DenseFormat::fp8) return false;
    const int slice = std::min(rows, seppia::kernels::dense::k_fp8_a16_max_m);
    return seppia::kernels::dense::supports_fp8_a16(dispatch_weight(lin.w), slice);
}

void fp8_a16_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                     nn::Tensor<__nv_bfloat16> y) {
    const gpu::Facts measure_facts{};
    const gpu::Facts& facts = lin.facts != nullptr ? *lin.facts : measure_facts;
    const int max_strip = seppia::kernels::dense::k_fp8_a16_max_m;
    const int strip_m = std::min(x.rows, max_strip);
    const std::size_t ws_bytes = seppia::kernels::dense::fp8_a16_scratch_bytes(
        lin.w.rows, lin.w.cols, strip_m, facts);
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
           (lin.w.format == weights::DenseFormat::nvfp4 ||
            (!seppia::kernels::dense::is_native_format(lin.w.format) &&
             lin.w.format != weights::DenseFormat::int4 &&
             lin.w.format != weights::DenseFormat::exl3));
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

bool can_linear_forward_bg(const nn::Linear& lin, int rows) noexcept {
    if (rows <= 0 || lin.has_bias() || lin.w.data == nullptr) return false;
    return kernels::supports_int4_gemv(lin.w, rows) || can_fp8_a16_forward(lin, rows);
}

bool large_bf16_projection(const nn::Linear& lin) noexcept {
    const std::size_t bf16_bytes = static_cast<std::size_t>(lin.out_features()) *
                                   static_cast<std::size_t>(lin.in_features()) *
                                   sizeof(uint16_t);
    return bf16_bytes > (std::size_t{16} << 20);
}

bool needs_stripped_int8_linear(const nn::Linear& lin) noexcept {
    return !lin.has_bias() && lin.w.format == weights::DenseFormat::int8 &&
           large_bf16_projection(lin);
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
    if (seppia::kernels::dense::supports_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_forward: missing gpu facts/paths");
            seppia::kernels::dense::gemv_bf16(x.data, x.rows, lin.in_features(), lin.w, y.data,
                                              *lin.facts, *lin.paths, c.stream);
        }
        return;
    }
    if (seppia::kernels::dense::supports_native_wide_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            SEPPIA_CHECK(lin.facts != nullptr && lin.paths != nullptr,
                         "dflash2::linear_forward: missing gpu facts/paths");
            seppia::kernels::dense::gemv_bf16_wide(x.data, x.rows, lin.in_features(), lin.w, y.data,
                                                   *lin.facts, *lin.paths, c.stream);
        }
        return;
    }
    const int nvfp4_native_max_m =
        (lin.w.nvfp4_act_mode == weights::Nvfp4ActMode::a16_only)
            ? 128
            : seppia::kernels::dense::k_mx_mma_max_m;
    if (!lin.has_bias() && lin.w.format == weights::DenseFormat::nvfp4 &&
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
        lin.w.format != weights::DenseFormat::int4 && lin.w.format != weights::DenseFormat::exl3) {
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
                        *lin.facts, *lin.paths, c.stream);
                }
            }
            return;
        }
        stripped_dequant_linear_forward(lin, c, x, y);
        return;
    }
    if (needs_stripped_int8_linear(lin) ||
        (!lin.has_bias() && lin.w.format == weights::DenseFormat::fp8 &&
         large_bf16_projection(lin))) {
        stripped_dequant_linear_forward(lin, c, x, y);
        return;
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
    linear_forward(ly.k_proj, c, x, k_tmp);
    linear_forward(ly.v_proj, c, x, v_tmp);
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
    if (mlp.is_split_gate() && mlp.act == nn::Activation::swiglu &&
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
    if (!mlp.is_split_gate() && mlp.act == nn::Activation::swiglu && !mlp.fc1.has_bias() &&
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
    if (!mlp.is_split_gate() && mlp.act == nn::Activation::swiglu && !mlp.fc1.has_bias() &&
        seppia::kernels::dense::is_native_format(mlp.fc1.w.format) &&
        mlp.fc1.w.rows == 2 * inter && x.rows >= 1 &&
        x.rows <= seppia::kernels::dense::k_max_batch_decode_m &&
        (mlp.fc1.w.cols & 255) == 0) {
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
                    *mlp.fc1.facts, *mlp.fc1.paths, c.stream);
            }
            if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
            else linear_forward(mlp.fc2, c, act_buf, out);
            return;
        }
    }
    const bool fast_fc1 = !mlp.is_split_gate() && mlp.act == nn::Activation::swiglu &&
                          (needs_stripped_int8_linear(mlp.fc1) ||
                           kernels::supports_int4_gemv(mlp.fc1.w, x.rows) ||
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

void run_draft_graph(const DraftView& v, nn::Ctx& c) {
    const Config& cfg = *v.cfg;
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
            if (v.embed.has_norm()) {
                seppia::kernels::norm::rms_norm(residual.data, v.embed.norm_w, total_rows, hidden,
                                                v.embed.norm_eps, residual.data, c.stream);
            }
        }
    } else {
        const int32_t* ids_dev =
            batched ? v.batch_params->in.block_ids : (v.params ? v.params->block_ids : nullptr);
        v.embed.forward(c, ids_dev, total_rows, residual);
    }
    v.layers[0].input_norm.forward(c, residual, h);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];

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
                            qkv.data, ly.q_norm.weight, ly.k_norm.weight, q.data, k.data,
                            v_blk.data, blk, cfg.num_attention_heads, cfg.num_kv_heads,
                            cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, prefix_ptr, 0,
                            c.stream, num_slots, rope_off_ptr, cfg.uses_rope(l));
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
                        ly.post_attn_norm.weight, residual.data, h.data, total_rows, hidden, blk,
                        conv_taps, conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps,
                        c.stream);
                }
            } else {
                linear_add_to(ly.o_proj, c, attn_out, residual);
                ly.post_attn_norm.forward(c, residual, h);
            }
        }

        const __nv_bfloat16* next_norm_w =
            (l + 1 < cfg.num_layers) ? v.layers[static_cast<std::size_t>(l + 1)].input_norm.weight
                                     : v.final_norm.weight;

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
                    v.layers[static_cast<std::size_t>(l + 1)].input_norm.forward(c, residual, h);
                } else {
                    v.final_norm.forward(c, residual, h);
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
        weights::Dense hw = v.lm_head.w;
        if (v.row_map_dev != nullptr) hw.row_map = v.row_map_dev;
        const float pre_cap = (cfg.softcap_mode == SoftcapMode::before_correction)
                                  ? cfg.final_logit_softcapping
                                  : 0.0f;
        const int strip_max = std::min(num_pred, 8);
        if (hw.format == weights::DenseFormat::exl3) {
            SEPPIA_CHECK(v.row_map_dev == nullptr && hw.row_map == nullptr,
                         "dflash2: EXL3 lm_head does not support token row_map");
            if (v.strip_map_dev != nullptr) {
                hw.strip_map = v.strip_map_dev;
                hw.map_strips = v.map_strips;
            }
            const int gvalid = (v.global_valid_vocab > 0) ? v.global_valid_vocab : v.valid_vocab;
            const int mask_limit = (hw.strip_map != nullptr) ? gvalid : v.valid_vocab;
            const int sms = v.lm_head.facts ? v.lm_head.facts->sms : 0;
            if (seppia::kernels::dense::exl3_supports_gemv_topk(hw, strip_max, top_k)) {
                const int n_blocks = seppia::kernels::dense::exl3_gemv_topk_blocks(hw, mask_limit);
                auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
                auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
                auto exl3_ws = c.alloc_ws(seppia::kernels::dense::exl3_gemv_scratch_bytes(
                    strip_max, hw, sms, mask_limit));
                if (!c.is_measuring()) {
                    for (int m_off = 0; m_off < num_pred; m_off += 8) {
                        const int chunk = std::min(8, num_pred - m_off);
                        seppia::kernels::dense::exl3_gemv_topk(
                            pred_hidden.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(hidden),
                            chunk, hw, mask_limit, top_k,
                            stage_vals.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                    static_cast<std::size_t>(top_k),
                            stage_ids.data +
                                static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                    static_cast<std::size_t>(top_k),
                            exl3_ws.data, exl3_ws.bytes, v.lm_head.facts->sms, c.stream);
                    }
                    kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                        cfg.output_multiplier, pre_cap, cand_ids.data,
                                        unary_logits.data, c.stream, nullptr);
                }
            } else {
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
                const bool is_mul1 =
                    hw.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mul1);
                if (is_mul1 || seppia::kernels::dense::exl3_supports_gemv(pruned_hw, strip_max)) {
                    const auto ws_bytes = is_mul1
                        ? strip_max * hidden_u * sizeof(uint16_t)
                        : seppia::kernels::dense::exl3_gemv_scratch_bytes(strip_max, pruned_hw, sms);
                    const auto ws = c.alloc_ws(ws_bytes);
                    if (!c.is_measuring()) {
                        for (int m_off = 0; m_off < num_pred; m_off += strip_max) {
                            const int chunk = std::min(strip_max, num_pred - m_off);
                            const auto* x = pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u;
                            if (is_mul1) {
                                SEPPIA_CHECK(hw.exl3_bits == 8 && hw.exl3_flags == 0 && !hw.strip_map,
                                             "dflash2: expected an unstripped 8-bit mul1 head");
                                const seppia::kernels::mul1::Matrix head{
                                    static_cast<const uint32_t*>(hw.data),
                                    static_cast<const uint16_t*>(hw.scales),
                                    static_cast<const uint16_t*>(hw.zeros), hw.cols, hw.rows, 64};
                                seppia::kernels::mul1::project(
                                    head, x, chunk, {}, static_cast<uint16_t*>(ws.data),
                                    logits.data, nullptr, 0, c.stream);
                            } else {
                                seppia::kernels::dense::exl3_gemv(
                                    x, chunk, pruned_hw, logits.data, nullptr, ws.data,
                                    ws.bytes, sms, c.stream);
                            }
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
                SEPPIA_CHECK(v.lm_head.facts != nullptr && v.lm_head.paths != nullptr,
                             "dflash2::run_draft_graph: missing gpu facts/paths");
                kernels::q4_lm_head_topk(pred_hidden.data, num_pred, hidden, v.compact_q4_dev,
                                         v.compact_q4_prefix_vocab, hw, v.valid_vocab, top_k,
                                         q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                         *v.lm_head.facts, *v.lm_head.paths, c.stream);
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else if (seppia::kernels::dense::supports_gemv_topk(hw, std::min(num_pred, 32), top_k)) {
            constexpr int k_gemv_topk_chunk_rows = 32;
            const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(v.valid_vocab);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                for (int m_off = 0; m_off < num_pred; m_off += k_gemv_topk_chunk_rows) {
                    const int chunk = std::min(k_gemv_topk_chunk_rows, num_pred - m_off);
                    seppia::kernels::dense::gemv_topk(
                        pred_hidden.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(hidden),
                        chunk, hidden, hw, v.valid_vocab, top_k,
                        stage_vals.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                static_cast<std::size_t>(top_k),
                        stage_ids.data +
                            static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blocks) *
                                static_cast<std::size_t>(top_k),
                        *v.lm_head.facts, *v.lm_head.paths, c.stream);
                }
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else if (kernels::supports_q6k_lm_head_topk(hw, num_pred, top_k)) {
            const int n_blocks = q6k_topk_blocks(v.valid_vocab);
            const int n_q8_blocks = hidden >> 5;
            auto q8_qs = c.alloc<int32_t>(num_pred, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(num_pred, n_q8_blocks);
            auto stage_vals = c.alloc<float>(num_pred, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(num_pred, n_blocks * top_k);
            if (!c.is_measuring()) {
                kernels::q6k_lm_head_topk(pred_hidden.data, num_pred, hidden, hw, v.valid_vocab,
                                          top_k, q8_qs.data, q8_d.data, stage_vals.data,
                                          stage_ids.data, c.stream);
                kernels::topk_merge(stage_vals.data, stage_ids.data, num_pred, n_blocks, top_k,
                                    cfg.output_multiplier, pre_cap, cand_ids.data,
                                    unary_logits.data, c.stream, hw.row_map);
            }
        } else {
            weights::Dense pruned_hw = hw;
            if (v.valid_vocab < pruned_hw.rows) {
                pruned_hw.rows = v.valid_vocab;
            }
            const int gemv_strip = std::min(num_pred, seppia::kernels::dense::k_max_decode_m);
            const int mx_strip = std::min({num_pred, 16, seppia::kernels::dense::k_mx_mma_max_m});
            const auto hidden_u = static_cast<std::size_t>(hidden);
            const auto top_k_u = static_cast<std::size_t>(top_k);
            const bool can_gemv = seppia::kernels::dense::supports_gemv(pruned_hw, gemv_strip);
            const bool can_mx_head =
                !can_gemv && v.lm_head.facts != nullptr && v.lm_head.paths != nullptr &&
                seppia::kernels::dense::supports_mx_mma(dispatch_weight(pruned_hw), mx_strip,
                                                        *v.lm_head.facts, *v.lm_head.paths);
            if (can_gemv) {
                auto logits = c.alloc<float>(gemv_strip, pruned_hw.rows);
                auto stage_vals = c.alloc<float>(gemv_strip, k_topk_chunks * top_k);
                auto stage_ids = c.alloc<int32_t>(gemv_strip, k_topk_chunks * top_k);
                if (!c.is_measuring()) {
                    for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                        const int chunk = std::min(gemv_strip, num_pred - m_off);
                        seppia::kernels::dense::gemv(
                            pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, chunk,
                            hidden, pruned_hw, logits.data, *v.lm_head.facts, *v.lm_head.paths,
                            c.stream);
                        kernels::topk_candidates(
                            logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                            cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                            cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                            unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u, c.stream,
                            hw.row_map);
                    }
                }
            } else if (can_mx_head) {
                auto logits = c.alloc<float>(mx_strip, pruned_hw.rows);
                auto stage_vals = c.alloc<float>(mx_strip, k_topk_chunks * top_k);
                auto stage_ids = c.alloc<int32_t>(mx_strip, k_topk_chunks * top_k);
                auto y_bf16 = c.alloc<__nv_bfloat16>(mx_strip, pruned_hw.rows);
                const std::size_t mx_ws_bytes = seppia::kernels::dense::mx_mma_scratch_bytes(
                    pruned_hw.rows, hidden, mx_strip, *v.lm_head.facts, false);
                auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : nn::Workspace{};
                if (!c.is_measuring()) {
                    const seppia::kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                    for (int m_off = 0; m_off < num_pred; m_off += mx_strip) {
                        const int chunk = std::min(mx_strip, num_pred - m_off);
                        seppia::kernels::dense::mx_mma_bf16(
                            pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u, chunk,
                            pruned_hw, y_bf16.data, *v.lm_head.facts, *v.lm_head.paths, c.stream,
                            mws);
                        seppia::kernels::norm::bf16_to_f32(
                            y_bf16.data, logits.data,
                            static_cast<std::size_t>(chunk) *
                                static_cast<std::size_t>(pruned_hw.rows),
                            c.stream);
                        kernels::topk_candidates(
                            logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                            cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                            cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                            unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u, c.stream,
                            hw.row_map);
                    }
                }
            } else {
                if (c.is_measuring() && v.lm_head.facts == nullptr &&
                    (pruned_hw.format == weights::DenseFormat::bf16 ||
                     pruned_hw.format == weights::DenseFormat::nvfp4 ||
                     pruned_hw.format == weights::DenseFormat::mxfp8 ||
                     pruned_hw.format == weights::DenseFormat::mxfp8_block32 ||
                     pruned_hw.format == weights::DenseFormat::fp8_block)) {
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
                    pruned_hw.format != weights::DenseFormat::bf16 || pruned_hw.row_map != nullptr;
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
                if (!c.is_measuring()) {
                    if (!need_dequant) {
                        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                            const int chunk = std::min(gemv_strip, num_pred - m_off);
                            seppia::kernels::blas::bf16_gemm(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                hidden, pruned_hw.data, hidden, logits.data, pruned_hw.rows, true,
                                chunk, pruned_hw.rows, hidden, bws.data, bws.bytes, c.stream,
                                v.lm_head.paths->prefill_gemm, v.lm_head.facts->sms);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    } else if (can_strip_dequant) {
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
                                    const auto sliced =
                                        weights::slice_rows(pruned_hw, v_off, v_chunk);
                                    SEPPIA_CHECK(
                                        sliced.has_value(),
                                        "dflash2: failed to slice lm_head rows for dequant");
                                    sub = *sliced;
                                }
                                seppia::kernels::dense::dequant_rows(sub, w_dq.data, c.stream);
                                seppia::kernels::blas::bf16_gemm(
                                    x_ptr, hidden, w_dq.data, hidden, logits.data + v_off,
                                    pruned_hw.rows, true, chunk, v_chunk, hidden, bws.data,
                                    bws.bytes, c.stream, v.lm_head.paths->prefill_gemm,
                                    v.lm_head.facts->sms);
                            }
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    } else {
                        seppia::kernels::dense::dequant_rows(pruned_hw, w_dq.data, c.stream);
                        for (int m_off = 0; m_off < num_pred; m_off += gemv_strip) {
                            const int chunk = std::min(gemv_strip, num_pred - m_off);
                            seppia::kernels::blas::bf16_gemm(
                                pred_hidden.data + static_cast<std::size_t>(m_off) * hidden_u,
                                hidden, w_dq.data, hidden, logits.data, pruned_hw.rows, true,
                                chunk, pruned_hw.rows, hidden, bws.data, bws.bytes, c.stream,
                                v.lm_head.paths->prefill_gemm, v.lm_head.facts->sms);
                            kernels::topk_candidates(
                                logits.data, chunk, v.valid_vocab, logits.cols, top_k,
                                cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                cand_ids.data + static_cast<std::size_t>(m_off) * top_k_u,
                                unary_logits.data + static_cast<std::size_t>(m_off) * top_k_u,
                                c.stream, hw.row_map);
                        }
                    }
                }
            }
        }
    }

    auto h_sel = c.alloc<__nv_bfloat16>(num_pred, rank);
    linear_forward(v.selector_proj, c, pred_hidden, h_sel);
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
                                   v.params->sparse_ids, v.params->sparse_probs, v.step_cost_ratio,
                                   v.c0_ratio);
        }
    }
}

template <class UploadRingsFn>
void run_commit_graph(const CommitView& v, nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                      const int64_t* start_pos_dev, int64_t start_pos,
                      const BatchCommitSegment* segments, int segment_count,
                      UploadRingsFn&& upload_rings) {
    if (rows <= 0) return;
    auto commit_scope = c.scope();
    const Config& cfg = *v.cfg;
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;

    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward(v.fc, c, taps_t, proj);
        v.hidden_norm.forward(c, proj, ctx_hidden);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];
        auto kv = c.alloc<__nv_bfloat16>(rows, 2 * kv_dim);
        project_kv_packed(ly, c, ctx_hidden, kv, kv_dim, false);
        if (!c.is_measuring()) {
            const int layer_ring = (static_cast<std::size_t>(l) < v.layer_ring_slots.size())
                                       ? v.layer_ring_slots[static_cast<std::size_t>(l)]
                                       : v.ring_slots;
            const bool layer_rope = cfg.uses_rope(l);
            if (segments != nullptr && segment_count > 0) {
                SEPPIA_CHECK(v.commit_rings_dev != nullptr,
                             "dflash2::run_commit_graph: missing commit_rings_dev");
                if ((l % k_max_batch_layers) == 0) {
                    upload_rings(l, std::min(k_max_batch_layers, cfg.num_layers - l));
                }
                BatchCommitRings* rings_dev = &v.commit_rings_dev[l % k_max_batch_layers];
                kernels::fused_kv_norm_rope_store_dev(
                    kv.data, ly.k_norm.weight, rings_dev, rows, cfg.num_kv_heads, cfg.head_dim,
                    cfg.rms_norm_eps, cfg.rope_theta, layer_ring, c.stream, layer_rope);
            } else {
                kernels::fused_kv_norm_rope_store(kv.data, ly.k_norm.weight, ly.k_ring, ly.v_ring,
                                                  rows, cfg.num_kv_heads, cfg.head_dim,
                                                  cfg.rms_norm_eps, cfg.rope_theta, start_pos_dev,
                                                  start_pos, layer_ring, c.stream, layer_rope);
            }
        }
    }
}

}  // namespace

Scratch measure_scratch(const Config& cfg, const WeightSet& core, const PlacementInput& in,
                        const ShortlistTierPlan& plan, CompactQ4 compact) {
    Scratch out{};
    const CommitView cv{&cfg, 0, {}, core.fc, core.hidden_norm, core.layers, nullptr};
    for (int rows = 1; rows <= k_ctx_chunk_rows; ++rows) {
        auto c = nn::Ctx::measure();
        run_commit_graph(cv, c, nullptr, rows, nullptr, 0, nullptr, 0, [](int, int) {});
        out.commit = std::max(out.commit, c.total_bytes());
    }

    static constexpr int32_t k_map = 0;
    static BatchDeviceParams batch{};
    static const __nv_bfloat16 k_embed{};
    DraftView dv{};
    dv.cfg = &cfg;
    dv.global_valid_vocab = plan.vocabs[static_cast<std::size_t>(plan.count - 1)];
    dv.embed.table = {nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, cfg.hidden_size, 0,
                      weights::DenseFormat::bf16};
    dv.embed_stage_dev = in.embed_on_host ? &k_embed : nullptr;
    dv.lm_head = {in.unembed, core.fc.facts, core.fc.paths, k_blas_ws_bytes};
    dv.final_norm = core.final_norm;
    dv.selector_proj = core.selector_proj;
    dv.layers = core.layers;
    const auto measure = [&]() {
        auto c = nn::Ctx::measure();
        run_draft_graph(dv, c);
        out.draft = std::max(out.draft, c.total_bytes());
    };
    for (int t = 0; t < plan.count; ++t) {
        const bool pruned = t < plan.count - 1;
        dv.valid_vocab = plan.vocabs[static_cast<std::size_t>(t)];
        dv.row_map_dev = pruned && !plan.total_strips ? &k_map : nullptr;
        dv.strip_map_dev = pruned && plan.total_strips ? &k_map : nullptr;
        dv.map_strips = dv.strip_map_dev ? dv.valid_vocab / 128 : 0;
        dv.compact_q4_dev = t <= compact.tier ? &k_map : nullptr;
        dv.compact_q4_prefix_vocab = dv.compact_q4_dev ? dv.valid_vocab - plan.hot_slots() : 0;
        dv.batch_params = nullptr;
        const int limit = in.effective_max_tokens(cfg);
        for (int pred = 1; pred <= limit; ++pred) {
            dv.max_tokens = pred;
            measure();
        }
        if (cfg.num_layers > k_max_batch_layers) continue;
        dv.batch_params = &batch;
        for (int slots = 1; slots <= k_max_batch_draft_slots; ++slots) {
            dv.batch_num_slots = slots;
            const int max_block = std::min(cfg.block_size, k_max_batch_draft_rows / slots);
            for (int block = 2; block <= max_block; ++block) {
                dv.batch_block_size = block;
                measure();
            }
        }
    }
    return out;
}

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        const weights::Dense& unembed, int valid_vocab,
                                        bool with_strip_map, int map_strips, int batch_num_slots,
                                        int batch_block_size, bool with_compact_q4,
                                        const WeightFormatSpec* format_spec) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    SEPPIA_CHECK(unembed.rows > 0 && unembed.cols == hidden, "dflash2: unembed shape mismatch");
    SEPPIA_CHECK(valid_vocab >= 0, "dflash2: negative valid_vocab");
    const int clamped_vocab =
        (valid_vocab > 0 && valid_vocab < unembed.rows) ? valid_vocab : unembed.rows;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_proj = cfg.conv_proj_out();

    const bool use_int4_g32_heavy =
        weight_format != weights::DenseFormat::bf16 &&
        seppia::kernels::dense::is_native_format(weight_format) && (hidden % 128) == 0 &&
        (q_dim % 128) == 0 && (cfg.intermediate_size % 128) == 0;
    const weights::DenseFormat qkv_fmt = format_spec ? format_spec->qkv : weight_format;
    const weights::DenseFormat heavy_fmt =
        format_spec ? format_spec->heavy
                    : (use_int4_g32_heavy ? weights::DenseFormat::int4 : weight_format);
    const int heavy_grp = format_spec ? format_spec->heavy_group_elems
                                      : (use_int4_g32_heavy ? 32 : 128);
    const weights::DenseFormat conv_fmt = format_spec ? format_spec->conv_proj : weight_format;
    const weights::DenseFormat sel_fmt = format_spec ? format_spec->selector_proj : weight_format;

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.input_norm = {nullptr, cfg.rms_norm_eps};
        ly.post_attn_norm = {nullptr, cfg.rms_norm_eps};
        ly.q_norm = {nullptr, cfg.rms_norm_eps};
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.qkv_proj = make_linear_desc(q_dim + 2 * kv_dim, hidden, qkv_fmt, nullptr, nullptr);
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, qkv_fmt, nullptr, nullptr);
        ly.o_proj = make_linear_desc(hidden, q_dim, heavy_fmt, nullptr, nullptr, heavy_grp);
        ly.mlp.fc1 = make_linear_desc(2 * cfg.intermediate_size, hidden, heavy_fmt, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, cfg.intermediate_size, heavy_fmt, nullptr, nullptr,
                                      heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;
        if (cfg.conv_kernel_size > 0) {
            ly.attn_conv_proj = make_linear_desc(conv_proj, hidden, conv_fmt, nullptr, nullptr);
            ly.mlp_conv_proj = make_linear_desc(conv_proj, hidden, conv_fmt, nullptr, nullptr);
        }
    }

    static constexpr int32_t k_sentinel_strip = 0;
    static constexpr uint8_t k_sentinel_q4 = 0;
    static BatchDeviceParams k_sentinel_batch{};
    DraftView dv{};
    dv.cfg = &cfg;
    dv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    dv.global_valid_vocab = clamped_vocab;
    dv.valid_vocab = clamped_vocab;
    if (with_strip_map && map_strips > 0) {
        dv.strip_map_dev = &k_sentinel_strip;
        dv.map_strips = map_strips;
    }
    if (with_compact_q4 && kernels::supports_compact_q4_head(unembed)) {
        dv.compact_q4_dev = &k_sentinel_q4;
        dv.compact_q4_prefix_vocab =
            (clamped_vocab > k_shortlist_hot_slots) ? (clamped_vocab - k_shortlist_hot_slots)
                                                    : clamped_vocab;
    }
    if (batch_num_slots > 0 && batch_block_size >= 2) {
        dv.batch_params = &k_sentinel_batch;
        dv.batch_num_slots = batch_num_slots;
        dv.batch_block_size = batch_block_size;
    }
    dv.embed.table = weights::Dense{nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, hidden, 0,
                                    weights::DenseFormat::bf16};
    dv.lm_head.w = unembed;
    dv.lm_head.blas_workspace_bytes = k_blas_ws_bytes;
    dv.final_norm = {nullptr, cfg.rms_norm_eps};
    dv.selector_proj = make_linear_desc(cfg.selector_rank, hidden, sel_fmt, nullptr, nullptr);
    dv.layers = layers;

    nn::Ctx c = nn::Ctx::measure();
    run_draft_graph(dv, c);
    return c.total_bytes();
}

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                         int max_chunk_rows,
                                         const WeightFormatSpec* format_spec) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const weights::DenseFormat fc_fmt = format_spec ? format_spec->fc : weight_format;
    const weights::DenseFormat kv_fmt = format_spec ? format_spec->qkv : weight_format;

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, kv_fmt, nullptr, nullptr);
    }

    CommitView cv{};
    cv.cfg = &cfg;
    cv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    cv.fc = make_linear_desc(hidden, cfg.num_taps() * hidden, fc_fmt, nullptr, nullptr);
    cv.hidden_norm = {nullptr, cfg.rms_norm_eps};
    cv.layers = layers;

    nn::Ctx c = nn::Ctx::measure();
    run_commit_graph(cv, c, nullptr, max_chunk_rows, nullptr, 0, nullptr, 0, [](int, int) {});
    return c.total_bytes();
}

int DFlash2::last_tap_layer() const noexcept {
    int max_layer = -1;
    for (int l : cfg_.target_layer_ids) {
        if (l > max_layer) max_layer = l;
    }
    return max_layer;
}

bool DFlash2::supports_bg_context_proj(int rows) const noexcept {
    if (ctx_kv_proj_dev_ == nullptr || rows <= 0 || rows > ctx_kv_proj_max_rows_ || layers_.empty()) {
        return false;
    }
    return can_linear_forward_bg(fc_, rows) && can_linear_forward_bg(layers_[0].kv_proj, rows);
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
    std::optional<seppia::kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr) {
        q8_scope.emplace(shared_.q8_workspace_dev, shared_.q8_workspace_bytes);
    }
    const int hidden = cfg_.hidden_size;
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward_bg(fc_, c, taps_t, proj);
        hidden_norm_.forward(c, proj, ctx_hidden);
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
        __nv_bfloat16* dst =
            ctx_kv_proj_dev_ +
            static_cast<std::size_t>(l) * static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
        nn::Tensor<__nv_bfloat16> kv_t{dst, rows, 2 * kv_dim};
        project_kv_packed(ly, c, ctx_hidden, kv_t, kv_dim, true);
    }
}

void DFlash2::emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) {
    if (!supports_bg_context_proj(rows) || taps_dev == nullptr) return;
    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, bg_stream);
    run_commit_proj(c, reinterpret_cast<const __nv_bfloat16*>(taps_dev), rows);
}

bool DFlash2::emit_graph_draft_step(const draft::GraphStepIo& io, Stream stream) {
    last_stream_ = stream;
    if (io.active_slots <= 1) {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        if (io.taps_bf16_dev != nullptr && io.max_rows > 0 && io.max_rows <= ctx_kv_proj_max_rows_) {
            if (io.use_preprojected_ctx && ctx_kv_proj_dev_ != nullptr &&
                io.tree_commit_dev == nullptr) {
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                    const __nv_bfloat16* kv =
                        ctx_kv_proj_dev_ + static_cast<std::size_t>(l) *
                                               static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                    kernels::fused_kv_norm_rope_store(
                        kv, ly.k_norm.weight, ly.k_ring, ly.v_ring, io.max_rows, cfg_.num_kv_heads,
                        cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta, io.commit_start_pos_dev,
                        0, layer_ring_slots_[static_cast<std::size_t>(l)], stream,
                        cfg_.uses_rope(l));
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
    const int block_tokens = batch_block_size(exec_slots, io.max_rows, cfg_.block_size);
    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
    run_draft_pass(c, active_tier_, false, exec_slots, block_tokens);
    return true;
}

void DFlash2::run_draft_pass(nn::Ctx& c, int tier_idx, bool tree_mode, int num_slots,
                             int block_size, int tree_target_nodes) const {
    std::optional<seppia::kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr) {
        q8_scope.emplace(shared_.q8_workspace_dev, shared_.q8_workspace_bytes);
    }
    const ShortlistTier& st = tiers_[static_cast<std::size_t>(tier_idx)];
    const bool batched = (num_slots > 0);
    DraftView dv{};
    dv.cfg = &cfg_;
    dv.ring_slots = ring_slots_;
    dv.layer_ring_slots = layer_ring_slots_;
    dv.valid_vocab = st.vocab;
    dv.global_valid_vocab = valid_vocab_;
    dv.row_map_dev = st.row_map_dev;
    dv.strip_map_dev = st.strip_map_dev;
    dv.map_strips = st.map_strips;
    dv.max_tokens = max_tokens_;
    dv.min_confidence = batched ? 0.0f : min_confidence_;
    dv.step_cost_ratio = batched ? 0.0f : step_cost_ratio_;
    dv.c0_ratio = batched ? 0.0f : c0_ratio_;
    dv.embed = {shared_.embed, shared_.embed_norm_dev, &paths_, cfg_.rms_norm_eps};
    dv.lm_head = {shared_.unembed, &facts_, &paths_, k_blas_ws_bytes};
    dv.final_norm = final_norm_;
    dv.selector_proj = selector_proj_;
    dv.pred_codebook = pred_codebook_;
    dv.succ_codebook = succ_codebook_;
    dv.layers = layers_;
    dv.embed_stage_dev = embed_stage_dev_;
    dv.tree_mode = tree_mode;
    dv.tree_target_nodes = tree_target_nodes;
    if (batched) {
        dv.batch_params = batch_params_dev_;
        dv.batch_num_slots = num_slots;
        dv.batch_block_size = block_size;
    } else {
        dv.params = params_dev_;
    }
    if (compact_q4_buf_.data() != nullptr && st.hot_offset > 0 &&
        st.hot_offset <= compact_q4_vocab_ && st.row_map_dev != nullptr) {
        dv.compact_q4_dev = compact_q4_buf_.data();
        dv.compact_q4_prefix_vocab = st.hot_offset;
    }
    run_draft_graph(dv, c);
    if (!c.is_measuring()) {
        SEPPIA_CHECK(c.total_bytes() <= scratch_bytes_,
                     "dflash2: draft scratch peak exceeded measured scratch_bytes_");
    }
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                         const int64_t* start_pos_dev, int64_t start_pos) {
    std::optional<seppia::kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr) {
        q8_scope.emplace(shared_.q8_workspace_dev, shared_.q8_workspace_bytes);
    }
    const CommitView cv{&cfg_,   ring_slots_, layer_ring_slots_, fc_, hidden_norm_,
                        layers_, nullptr};
    run_commit_graph(cv, c, taps_bf16_dev, rows, start_pos_dev, start_pos, nullptr, 0,
                     [](int, int) {});
}

void DFlash2::run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int total_rows,
                         const BatchCommitSegment* segments, int segment_count) {
    std::optional<seppia::kernels::dense::Q8WorkspaceScope> q8_scope;
    if (!c.is_measuring() && shared_.q8_workspace_dev != nullptr) {
        q8_scope.emplace(shared_.q8_workspace_dev, shared_.q8_workspace_bytes);
    }
    const CommitView cv{&cfg_,
                        ring_slots_,
                        layer_ring_slots_,
                        fc_,
                        hidden_norm_,
                        layers_,
                        batch_params_dev_ ? batch_params_dev_->commit_rings : nullptr};
    const std::span<const BatchCommitSegment> seg_span(
        segments, static_cast<std::size_t>(std::max(0, segment_count)));
    run_commit_graph(cv, c, taps_bf16_dev, total_rows, nullptr, 0, segments, segment_count,
                     [this, seg_span, stream = c.stream](int layer_begin, int layer_count) {
                         upload_commit_rings(seg_span, layer_begin, layer_count, stream);
                     });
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
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit(warm, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
    }

    const int tree_tiers =
        supports_tree_mode() ? (resolved_tree_target_nodes() > 16 ? 2 : 1) : 0;
    const int middle_tiers = num_tiers_ > 2 ? (num_tiers_ - 2) : 0;
    const int extra_middle_graphs = middle_tiers * (1 + tree_tiers);
    const std::size_t avail_above_floor_bytes =
        cuda::try_available_vram_above_floor(-1, vram_floor_bytes).value_or(0);
    bool warm_middle = should_warm_middle_shortlist_tiers(
        num_tiers_, avail_above_floor_bytes, extra_middle_graphs, extra_middle_graphs);
    if (extra_middle_graphs > 0 && !warm_middle) {
        perf::state().note("dflash2_middle_tier_warmup_skipped",
                           "tight VRAM headroom; warming boundary shortlist tiers only");
    }

    for (int t = 0; t < num_tiers_; ++t) {
        if (!is_boundary_shortlist_tier(t, num_tiers_) && !warm_middle) continue;
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(warm, t);
    }
    cuda::sync_setup(stream);

    for (int r = 1; r <= cfg_.block_size; ++r) {
        auto& graph = commit_graphs_[static_cast<std::size_t>(r - 1)];
        graph.capture(stream, [this, stream, r]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_commit(c, commit_taps_stage_dev_, r, &params_dev_->commit_start_pos, 0);
        });
        graph.instantiate(stream);
        graph.launch(stream);
    }

    auto capture_draft_tier = [&](int t) {
        auto& graph = draft_graphs_[static_cast<std::size_t>(t)];
        graph.capture(stream, [this, stream, t]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(c, t, false);
        });
        graph.instantiate(stream);
        graph.launch(stream);
    };
    for (int t = 0; t < num_tiers_; ++t) {
        if (!is_boundary_shortlist_tier(t, num_tiers_)) continue;
        capture_draft_tier(t);
    }
    if (warm_middle) {
        for (int t = 0; t < num_tiers_; ++t) {
            if (is_boundary_shortlist_tier(t, num_tiers_)) continue;
            try {
                capture_draft_tier(t);
            } catch (const admission::Exhausted&) {
                draft_graphs_[static_cast<std::size_t>(t)].reset();
                cuda::trim_device_mem_pools(stream);
                perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
                warm_middle = false;
                break;
            }
        }
    }

    if (supports_tree_mode()) {
        const int max_nodes = resolved_tree_target_nodes();
        for (int tier = 0; tier < tree_tiers; ++tier) {
            const int nodes = tier ? max_nodes : std::min(max_nodes, 16);
            kernels::set_params(params_dev_, cfg_.mask_token_id, nullptr, cfg_.mask_token_id,
                                cfg_.block_size, 0, 0.0f, stream, sampling_top_k_, sampling_top_p_,
                                0, tree_temp_, tree_depth_decay_, tree_max_width_, {}, 0,
                                cfg_.vocab_size, nodes, resolved_tree_evict_nodes(nodes));
            ensure_tree_graph(stream, tier, warm_middle);
            for (int t = 0; t < num_tiers_; ++t) {
                auto& graph =
                    draft_tree_graphs_[static_cast<std::size_t>(t)][static_cast<std::size_t>(tier)];
                if (!graph.is_ready()) continue;
                if (is_boundary_shortlist_tier(t, num_tiers_)) {
                    graph.launch(stream);
                } else if (warm_middle) {
                    try {
                        graph.launch(stream);
                    } catch (const admission::Exhausted&) {
                        graph.reset();
                        cuda::trim_device_mem_pools(stream);
                        perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
                        warm_middle = false;
                    }
                } else {
                    graph.reset();
                }
            }
        }
    }
    graph_ready_ = true;
}

void DFlash2::ensure_tree_graph(Stream stream, int max_nodes_tier, bool& warm_middle_tiers) {
    const int tier_idx = (max_nodes_tier > 0) ? 1 : 0;
    if (tree_graph_ready_[static_cast<std::size_t>(tier_idx)] || !supports_tree_mode()) return;
    const int tier_nodes = (tier_idx == 0) ? 16 : seppia::kernels::k_max_tree_nodes;
    auto capture_tree_tier = [&](int t) {
        auto& graph =
            draft_tree_graphs_[static_cast<std::size_t>(t)][static_cast<std::size_t>(tier_idx)];
        graph.capture(stream, [this, stream, t, tier_nodes]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(c, t, true, 0, 0, tier_nodes);
        });
        graph.instantiate(stream);
    };
    for (int t = 0; t < num_tiers_; ++t) {
        if (!is_boundary_shortlist_tier(t, num_tiers_)) continue;
        capture_tree_tier(t);
    }
    if (warm_middle_tiers) {
        for (int t = 0; t < num_tiers_; ++t) {
            if (is_boundary_shortlist_tier(t, num_tiers_)) continue;
            try {
                capture_tree_tier(t);
            } catch (const admission::Exhausted&) {
                draft_tree_graphs_[static_cast<std::size_t>(t)][static_cast<std::size_t>(tier_idx)]
                    .reset();
                cuda::trim_device_mem_pools(stream);
                perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
                warm_middle_tiers = false;
                break;
            }
        }
    }
    tree_graph_ready_[static_cast<std::size_t>(tier_idx)] = true;
}


}  // namespace seppia::dflash2
