#include "nn/dispatch.h"

#include "kernels/dense/dense.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::nn {
namespace {

constexpr int k_head_strip_max_rows = 128;
constexpr int k_w4a4_min_tokens = 16;
constexpr int k_exl3_dense_max_m_pass = 16;
constexpr int k_wgemm_tn = 128;

constexpr int k_fmt_nvfp4 = 0;
constexpr int k_fmt_mxfp8 = 1;
constexpr int k_fmt_fp8_block = 3;

constexpr bool is_exl3_dense_bits(uint8_t bits) noexcept {
    return bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

constexpr bool is_mx_decode_format(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::mxfp8_block32 ||
           fmt == weights::QuantFormat::fp8_block || fmt == weights::QuantFormat::nvfp4 ||
           fmt == weights::QuantFormat::bf16;
}

constexpr bool is_block_gemm_120a_format(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::mxfp8_block32 ||
           fmt == weights::QuantFormat::fp8_block || fmt == weights::QuantFormat::nvfp4;
}

constexpr bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

constexpr bool is_native_format(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::bf16 || fmt == weights::QuantFormat::fp8 ||
           fmt == weights::QuantFormat::int8;
}

bool exl3_supports_gemv_cpu(const weights::Dense& w, int rows) noexcept {
    if (w.format != weights::QuantFormat::exl3) return false;
    if (rows <= 0 || rows > k_exl3_dense_max_m_pass) return false;
    if (w.row_map != nullptr) return false;
    if (w.rows <= 0 || w.cols <= 0 || (w.rows % 128) != 0 || (w.cols % 128) != 0) return false;
    if (!is_exl3_dense_bits(w.exl3_bits)) return false;
    if (w.strip_map != nullptr && (w.map_strips <= 0 || w.map_strips > (w.rows >> 7))) return false;
    return w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
}

bool supports_bf16_row1_dot_cpu(const weights::Dense& w) noexcept {
    return w.format == weights::QuantFormat::bf16 && w.rows == 1 && w.cols > 0 &&
           (w.cols & 7) == 0 && w.row_map == nullptr &&
           (w.data == nullptr || is_aligned_16(w.data));
}

bool supports_fp8_a16_cpu(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= kernels::dense::k_fp8_a16_max_m &&
           w.format == weights::QuantFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.data != nullptr &&
           w.scales != nullptr && w.rows > 0 && w.cols > 0 && (w.cols % 16) == 0;
}

bool supports_gemv_cpu(const weights::Dense& w, int rows) noexcept {
    if (w.format == weights::QuantFormat::exl3) return exl3_supports_gemv_cpu(w, rows);
    if (w.format == weights::QuantFormat::mxfp8 ||
        w.format == weights::QuantFormat::mxfp8_block32 ||
        w.format == weights::QuantFormat::nvfp4 ||
        w.format == weights::QuantFormat::fp8_block) {
        return false;
    }
    if (rows <= 0 || rows > kernels::dense::k_max_decode_m) return false;
    if (!is_native_format(w.format)) {
        return w.layout != weights::DenseLayout::s8tc_16x32 || w.row_map == nullptr;
    }
    return w.layout == weights::DenseLayout::row_major && w.zeros == nullptr &&
           w.group_elems == 0 && w.rows > 0 && w.cols >= 256 && (w.cols & 255) == 0 &&
           (w.format == weights::QuantFormat::bf16 || w.data == nullptr || w.scales != nullptr) &&
           (w.data == nullptr || is_aligned_16(w.data));
}

bool supports_native_wide_gemv_cpu(const weights::Dense& w, int rows) noexcept {
    const int max_m = (w.format == weights::QuantFormat::bf16)
                          ? kernels::dense::k_native_wide_bf16_max_m
                          : kernels::dense::k_max_batch_decode_m;
    return rows > kernels::dense::k_max_decode_m && rows <= max_m &&
           (w.format == weights::QuantFormat::bf16 || w.format == weights::QuantFormat::int8) &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.zeros == nullptr && w.group_elems == 0 && w.rows > 0 && w.cols > 0 &&
           (w.cols & 255) == 0 &&
           (w.format == weights::QuantFormat::bf16 || w.data == nullptr || w.scales != nullptr) &&
           (w.data == nullptr || is_aligned_16(w.data));
}

bool supports_small_gemm_q8_cpu(const weights::Dense& w, int m) noexcept {
    return m > kernels::dense::k_max_decode_m && m <= kernels::dense::k_small_gemm_max_m &&
           w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr && w.rows > 0 &&
           w.cols >= 256 && (w.cols & 255) == 0 &&
           (w.data == nullptr || is_aligned_16(w.data)) &&
           weights::s8tc_supports_format(w.format);
}

bool can_fast_mx_weight(const weights::Dense& w) noexcept {
    if (w.format == weights::QuantFormat::bf16 || (w.cols % 256) != 0) return false;
    const std::uintptr_t scale_mask =
        (w.format == weights::QuantFormat::fp8_block || w.format == weights::QuantFormat::nvfp4)
            ? 3u
            : 1u;
    return is_aligned_16(w.data) &&
           (reinterpret_cast<std::uintptr_t>(w.scales) & scale_mask) == 0u;
}

bool can_native_fp8(const weights::Dense& w, int step, const gpu::Facts& facts) noexcept {
    return facts.has_fp8 && w.format == weights::QuantFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
           step > kernels::dense::k_fp8_a16_max_m && w.rows >= 64 && w.cols >= 256 &&
           (w.cols % 16) == 0;
}

bool can_nvfp4_lt(const weights::Dense& w, int step, const gpu::Facts& facts,
                  bool allow_block_scaled_lt, bool prefer_a16_decode) noexcept {
    if (prefer_a16_decode && w.act.decode == weights::ActMode::a16 &&
        step <= kernels::dense::k_mx_mma_max_m) {
        return false;
    }
    return allow_block_scaled_lt && facts.has_block_scaled_mma &&
           w.format == weights::QuantFormat::nvfp4 &&
           w.layout == weights::DenseLayout::row_major &&
           w.act.prefill != weights::ActMode::a16 && w.act.scale > 0.0f &&
           (!prefer_a16_decode || step_phase(step) == StepPhase::prefill) &&
           w.row_map == nullptr && w.rows > 0 && (w.rows % 16) == 0 && w.cols > 0 &&
           (w.cols % 32) == 0 && (w.data == nullptr || w.scales != nullptr) &&
           (w.data == nullptr || is_aligned_16(w.data)) &&
           (w.swizzled_scales == nullptr || is_aligned_16(w.swizzled_scales));
}

constexpr bool fast_smem_fits(const kernels::moe::LaunchConfig& policy, int smem_bytes) noexcept {
    const int limit_bytes =
        policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 101376;
    return smem_bytes <= limit_bytes;
}

constexpr int wgemm_fp8_smem_bytes(int fmt, int k, int tm, bool is_up) noexcept {
    if (fmt == k_fmt_fp8_block) {
        const int bk = (is_up && tm == 128) ? 128 : 64;
        return 3 * (tm * bk + k_wgemm_tn * bk);
    }
    const int w_stages = fmt == k_fmt_mxfp8 ? 4 : 3;
    const int sc_bytes = fmt == k_fmt_mxfp8 ? k_wgemm_tn * (k / 32) : 0;
    return 3 * tm * 128 + w_stages * k_wgemm_tn * 80 + sc_bytes;
}

constexpr int wgemm_int8_smem_bytes(int fmt, int k, int tm) noexcept {
    if (tm <= 32) {
        const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
        const int sc_bytes = fmt == k_fmt_nvfp4 ? 0 : k_wgemm_tn * (k / 32);
        return a_stages * tm * 128 + 3 * k_wgemm_tn * 80 + sc_bytes;
    }
    const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stride = fmt == k_fmt_nvfp4 ? 48 : 80;
    return a_stages * tm * 64 + w_stages * k_wgemm_tn * w_stride;
}

constexpr int wgemm_q8_smem_bytes(int tile_m, weights::QuantFormat fmt) noexcept {
    const int eff_m = (fmt == weights::QuantFormat::q8_0) ? 32 : tile_m;
    const int wstride = (fmt == weights::QuantFormat::q8_0)
                            ? 144
                            : ((fmt == weights::QuantFormat::q5_k ||
                                fmt == weights::QuantFormat::q6_k)
                                   ? 112
                                   : ((fmt == weights::QuantFormat::q2_k) ? 48 : 80));
    const int a_bytes = eff_m * 128;
    const int ads_bytes = eff_m * 4 * 8;
    const int w_bytes = k_wgemm_tn * wstride;
    return 2 * a_bytes + 2 * ads_bytes + 2 * w_bytes;
}

constexpr int w13_rows_for(weights::GateUpLayout layout, int inter) noexcept {
    return layout == weights::GateUpLayout::nongated ? inter : 2 * inter;
}

constexpr int k_block_nvfp4_128_smem = 4 * (128 * 64 + 128 * 64 + 128 * 8 + 128 * 8);
constexpr int k_block_mxfp8_128_smem =
    2 * (((128 * 128 + 128 * 128 + 128 * 4 + 128 * 4 + 255) / 256) * 256);
constexpr int k_wgemm_mxfp4_128_smem = 128 * 136 * 2;
constexpr int k_wgemm_mxfp8_128_smem =
    2 * ((128 * 128 + 128 * 128 + 128 * 4 + ((128 * 4 + 255) & ~255) + 255) & ~255);

weights::Dense probe_dense_for_measure(const weights::Dense& w) noexcept {
    alignas(16) static constexpr std::byte k_measure_ptr[16]{};
    weights::Dense out = w;
    if (out.data == nullptr) {
        out.data = k_measure_ptr;
        if (out.scales == nullptr && weights::format_spec(w.format).needs_scales) {
            out.scales = k_measure_ptr;
        }
    }
    return out;
}

}  // namespace

bool can_w8a8_linear(const weights::Dense& w) noexcept {
    if (w.row_map != nullptr || w.rows < 512 || (w.cols % 32) != 0) return false;
    if (w.format == weights::QuantFormat::int8) {
        return w.cols >= 512 && w.layout == weights::DenseLayout::row_major &&
               w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
               (w.data == nullptr || is_aligned_16(w.data));
    }
    return w.cols >= 1024 && supports_row_dequant_8bit_format(w);
}

bool can_prefill_fp8_dequant(const weights::Dense& w, int step, const gpu::Facts& facts,
                             bool prefer_a16_decode) noexcept {
    const int min_step = (!prefer_a16_decode && w.format == weights::QuantFormat::nvfp4) ? 16 : 64;
    if (!facts.has_fp8 || step < min_step || w.row_map != nullptr || w.rows < 64 || w.cols < 256 ||
        (w.cols % 16) != 0) {
        return false;
    }
    return supports_row_dequant_8bit_format(w);
}

bool supports_block_gemm_120a_dispatch(const weights::Dense& w, int m, const gpu::Facts& facts,
                                       const gpu::Paths& paths, bool allow_small_nvfp4) noexcept {
    if constexpr (!k_dispatch_has_sm120a) {
        return false;
    }
    if (!facts.has_block_scaled_mma || paths.dense_mma != gpu::DenseMmaPath::block_scaled_120a) {
        return false;
    }
    if (m <= 0 || !is_block_gemm_120a_format(w.format)) return false;
    if (w.layout != weights::DenseLayout::row_major || w.row_map != nullptr ||
        (w.data != nullptr && w.scales == nullptr)) {
        return false;
    }
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 128) != 0) return false;
    if (w.data != nullptr && !is_aligned_16(w.data)) return false;
    const int limit_bytes =
        facts.smem_block_optin_bytes > 0 ? facts.smem_block_optin_bytes : 101376;
    const int need_smem = (w.format == weights::QuantFormat::nvfp4) ? k_block_nvfp4_128_smem
                                                                    : k_block_mxfp8_128_smem;
    if (need_smem > limit_bytes) return false;
    if (w.format == weights::QuantFormat::nvfp4) {
        if (w.act.prefill == weights::ActMode::a16) return false;
        if (!allow_small_nvfp4 && w.act.decode == weights::ActMode::a16 &&
            m <= kernels::dense::k_mx_mma_max_m) {
            return false;
        }
        if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 7u) != 0u) {
            return false;
        }
        return allow_small_nvfp4 || m > kernels::dense::k_max_batch_decode_m;
    }
    if (w.format == weights::QuantFormat::mxfp8 ||
        w.format == weights::QuantFormat::mxfp8_block32) {
        if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
        if (m <= kernels::dense::k_max_batch_decode_m) return false;
        if (kernels::dense::supports_mxfp8_cublaslt_shape(w, m, facts)) return false;
    } else if (w.format == weights::QuantFormat::fp8_block) {
        if (m <= kernels::dense::k_max_batch_decode_m) return false;
    }
    return true;
}

bool supports_mx_mma_dispatch(const weights::Dense& w, int m, const gpu::Facts& facts,
                              const gpu::Paths& paths, bool pair_rows) noexcept {
    if (facts.cc() < 80 || m <= 0 || m > kernels::dense::k_mx_mma_max_m) return false;
    if (!is_mx_decode_format(w.format)) return false;
    if (w.layout != weights::DenseLayout::row_major || w.data == nullptr) return false;
    if (w.row_map != nullptr && (pair_rows || w.format == weights::QuantFormat::bf16)) return false;
    if (w.rows <= 0 || w.cols <= 0 || (w.cols & 15) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
    if (w.format == weights::QuantFormat::bf16) {
        return paths.dense_m1 == gpu::DenseM1Path::tensor_core &&
               m <= kernels::dense::k_max_decode_m;
    }
    if (paths.dense_m1 == gpu::DenseM1Path::cuda_core) return false;
    if (w.scales == nullptr) return false;
    if (w.format == weights::QuantFormat::mxfp8 && (w.cols & 31) != 0) return false;
    if (!can_fast_mx_weight(w)) {
        return w.row_map == nullptr && m <= kernels::dense::k_max_decode_m;
    }
    return true;
}

bool supports_mx_mma_pair_dispatch(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                                   const gpu::Facts& facts, const gpu::Paths& paths) noexcept {
    return w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           supports_mx_mma_dispatch(w_gate, m, facts, paths, true) &&
           supports_mx_mma_dispatch(w_up, m, facts, paths, true);
}

LinearPath pick_linear_path(const weights::Dense& w, int step, const gpu::Facts& facts,
                            const gpu::Paths& paths, bool x_aligned16, const QuantAct* prefill_act,
                            bool allow_block_scaled_lt, bool allow_native_wide,
                            bool prefer_a16_decode) noexcept {
    const weights::Dense probed = probe_dense_for_measure(w);
    const weights::Dense& mw = (w.data == nullptr) ? probed : w;
    if (prefill_act != nullptr && prefill_act->kind == weights::ActMode::int8 &&
        facts.cc_major >= 8 && mw.format == weights::QuantFormat::int8 &&
        mw.layout == weights::DenseLayout::row_major && mw.row_map == nullptr &&
        mw.scales != nullptr && mw.zeros == nullptr && mw.group_elems == 0 &&
        (mw.cols % 32) == 0 && (w.data == nullptr || is_aligned_16(w.data))) {
        return LinearPath::w8a8;
    }
    if (x_aligned16 && supports_bf16_row1_dot_cpu(mw)) return LinearPath::bf16_row1;
    if (allow_block_scaled_lt && kernels::dense::supports_mxfp8_cublaslt_shape(mw, step, facts)) {
        return LinearPath::mxfp8_lt;
    }
    if (can_nvfp4_lt(mw, step, facts, allow_block_scaled_lt, prefer_a16_decode)) {
        return LinearPath::nvfp4_lt;
    }
    if (supports_block_gemm_120a_dispatch(mw, step, facts, paths, !prefer_a16_decode)) {
        return LinearPath::block_gemm_120a;
    }
    if (!prefer_a16_decode && mw.format == weights::QuantFormat::nvfp4 &&
        can_prefill_fp8_dequant(mw, step, facts, prefer_a16_decode)) {
        return LinearPath::fp8_dequant;
    }
    if ((step <= kernels::dense::k_max_decode_m || x_aligned16) &&
        supports_mx_mma_dispatch(mw, step, facts, paths)) {
        return LinearPath::mx_mma;
    }
    if (supports_fp8_a16_cpu(mw, step)) return LinearPath::fp8_a16;
    if (supports_gemv_cpu(mw, step)) return LinearPath::gemv;
    if (can_native_fp8(mw, step, facts)) return LinearPath::native_fp8;
    if (allow_native_wide && facts.cc_major >= 8 && supports_native_wide_gemv_cpu(mw, step)) {
        return LinearPath::native_wide;
    }
    if (facts.cc_major >= 8 && supports_small_gemm_q8_cpu(mw, step)) {
        return LinearPath::small_gemm_q8;
    }
    if (can_prefill_fp8_dequant(mw, step, facts, prefer_a16_decode)) return LinearPath::fp8_dequant;
    if (step >= kernels::dense::k_q8_tc_min_m && weights::supports_q8_tc_gemm_shape(mw, facts)) {
        return LinearPath::q8_tc;
    }
    if (mw.format == weights::QuantFormat::exl3 && step < 64 && supports_gemv_cpu(mw, 1)) {
        return LinearPath::gemv;
    }
    const int w8a8_min_m = (mw.format == weights::QuantFormat::int8) ? 33 : 64;
    if (facts.cc_major >= 8 && step >= w8a8_min_m && can_w8a8_linear(mw)) return LinearPath::w8a8;
    return LinearPath::bf16_dequant;
}

HeadPath pick_head_path(const weights::Dense& w, int rows, const gpu::Facts& facts,
                        const gpu::Paths& paths, bool allow_mxfp8_lt) noexcept {
    if (w.format == weights::QuantFormat::exl3 && exl3_supports_gemv_cpu(w, 1)) {
        return HeadPath::exl3_gemv;
    }
    if (allow_mxfp8_lt && kernels::dense::supports_mxfp8_cublaslt_shape(w, rows, facts)) {
        return HeadPath::mxfp8_lt;
    }
    if (supports_block_gemm_120a_dispatch(w, rows, facts, paths)) {
        return HeadPath::block_gemm_120a;
    }
    if (rows <= kernels::dense::k_mx_mma_max_m && supports_mx_mma_dispatch(w, rows, facts, paths)) {
        return HeadPath::mx_mma;
    }
    if (supports_fp8_a16_cpu(w, rows)) return HeadPath::fp8_a16;
    if (supports_gemv_cpu(w, rows)) return HeadPath::gemv;
    if (facts.cc_major >= 8 && rows <= k_head_strip_max_rows &&
        supports_small_gemm_q8_cpu(w, (std::min)(rows, kernels::dense::k_small_gemm_max_m))) {
        return HeadPath::small_gemm_q8_strip;
    }
    if (rows <= k_head_strip_max_rows &&
        supports_mx_mma_dispatch(w, (std::min)(rows, kernels::dense::k_mx_mma_max_m), facts,
                                 paths)) {
        return HeadPath::mx_mma_strip;
    }
    if (w.format != weights::QuantFormat::bf16 && rows <= k_head_strip_max_rows &&
        supports_gemv_cpu(w, (std::min)(rows, kernels::dense::k_max_decode_m))) {
        return HeadPath::gemv_strip;
    }
    return HeadPath::bf16_dequant;
}

PrefillGemmKind pick_moe_path(weights::QuantFormat fmt, weights::GateUpLayout layout,
                              bool is_gate_up, int tokens, const kernels::moe::LaunchConfig& policy,
                              const weights::MoeShape& shape, bool force_bf16) noexcept {
    if (force_bf16) return PrefillGemmKind::bf16;
    const int k = is_gate_up ? shape.hidden : shape.inter;
    const int n = is_gate_up ? w13_rows_for(layout, shape.inter) : shape.hidden;

    if constexpr (k_dispatch_has_sm120a) {
        if (tokens >= k_w4a4_min_tokens && policy.block_scaled_mma &&
            fmt == weights::QuantFormat::nvfp4 &&
            (!is_gate_up ||
             (layout == weights::GateUpLayout::interleaved && shape.act == Activation::swiglu)) &&
            k > 0 && n > 0 && (k % 128) == 0 && (n % k_wgemm_tn) == 0 &&
            fast_smem_fits(policy, k_block_nvfp4_128_smem)) {
            return PrefillGemmKind::nvfp4;
        }
        if (tokens >= k_w4a4_min_tokens && policy.block_scaled_mma &&
            fmt == weights::QuantFormat::mxfp4 &&
            (!is_gate_up || weights::is_supported_moe_act_layout(layout, shape.act)) && k > 0 &&
            n > 0 && (k % 128) == 0 && (n % k_wgemm_tn) == 0 &&
            fast_smem_fits(policy, k_wgemm_mxfp4_128_smem)) {
            return PrefillGemmKind::mxfp4_120a;
        }
        if (tokens > kernels::moe::k_max_decode_m && policy.block_scaled_mma &&
            (!is_gate_up ||
             (layout != weights::GateUpLayout::nongated && shape.act == Activation::swiglu)) &&
            (fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::mxfp8_block32 ||
             fmt == weights::QuantFormat::fp8_block) &&
            (!is_gate_up ||
             (fmt != weights::QuantFormat::mxfp8_block32 &&
              fmt != weights::QuantFormat::fp8_block) ||
             layout == weights::GateUpLayout::split) &&
            k > 0 && n > 0 && (k % 128) == 0 && (n % k_wgemm_tn) == 0 &&
            (fmt != weights::QuantFormat::fp8_block ||
             ((shape.hidden % 128) == 0 && (shape.inter % 128) == 0)) &&
            fast_smem_fits(policy, k_wgemm_mxfp8_128_smem)) {
            return PrefillGemmKind::mxfp8_120a;
        }
    }

    if (policy.has_fp8 &&
        (!is_gate_up || weights::is_supported_moe_act_layout(layout, shape.act))) {
        if (fmt == weights::QuantFormat::fp8_block) {
            if ((!is_gate_up || layout != weights::GateUpLayout::interleaved) && shape.hidden > 0 &&
                shape.inter > 0 && (shape.hidden % 128) == 0 && (shape.inter % 128) == 0 &&
                fast_smem_fits(policy, wgemm_fp8_smem_bytes(k_fmt_fp8_block, k, 128, is_gate_up))) {
                return PrefillGemmKind::fp8;
            }
        } else if ((fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::mxfp8 ||
                    fmt == weights::QuantFormat::mxfp8_block32) &&
                   k > 0 && n > 0 && (k % 128) == 0 && (n % k_wgemm_tn) == 0 &&
                   !(fmt == weights::QuantFormat::mxfp8_block32 && is_gate_up &&
                     layout == weights::GateUpLayout::interleaved)) {
            const int fp8_f = (fmt == weights::QuantFormat::nvfp4) ? k_fmt_nvfp4 : k_fmt_mxfp8;
            if (fast_smem_fits(policy, wgemm_fp8_smem_bytes(fp8_f, k, 128, is_gate_up))) {
                return PrefillGemmKind::fp8;
            }
        }
    }

    if (policy.cc >= 80 &&
        (!is_gate_up || weights::is_supported_moe_act_layout(layout, shape.act)) &&
        weights::wgemm_q8_supported_shape(fmt, layout, is_gate_up, 1, n, k,
                                          shape.act == Activation::swiglu)) {
        const int max_tile_m = (fmt == weights::QuantFormat::q8_0) ? 32 : 64;
        if (fast_smem_fits(policy, wgemm_q8_smem_bytes(max_tile_m, fmt))) {
            return PrefillGemmKind::q8;
        }
    }

    if (policy.cc >= 80 &&
        (!is_gate_up || weights::is_supported_moe_act_layout(layout, shape.act)) &&
        (fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::mxfp8 ||
         fmt == weights::QuantFormat::mxfp8_block32) &&
        !(fmt == weights::QuantFormat::mxfp8_block32 && is_gate_up &&
          layout == weights::GateUpLayout::interleaved) &&
        k > 0 && n > 0 && (k % 128) == 0 && (n % k_wgemm_tn) == 0) {
        const int i8_f = (fmt == weights::QuantFormat::nvfp4) ? k_fmt_nvfp4 : k_fmt_mxfp8;
        const int need = (std::max)(wgemm_int8_smem_bytes(i8_f, k, 32),
                                    wgemm_int8_smem_bytes(i8_f, k, 128));
        if (need <= 49152 && fast_smem_fits(policy, need)) {
            return PrefillGemmKind::int8;
        }
    }

    return PrefillGemmKind::bf16;
}

SplitMlpPath pick_mlp_path(const weights::Dense& fc1_w, const weights::Dense& up_w, Activation act,
                           bool has_bias, float act_clamp, int hidden, int rows,
                           const gpu::Facts& facts, const gpu::Paths& paths, bool allow_native_wide,
                           bool prefer_a16_decode) noexcept {
    if (act != Activation::swiglu || has_bias) return SplitMlpPath::separate_linear_swiglu;
    const bool is_split = (up_w.rows > 0);
    weights::Dense gate{};
    weights::Dense up{};
    if (is_split) {
        gate = probe_dense_for_measure(fc1_w);
        up = probe_dense_for_measure(up_w);
    } else {
        if (act_clamp != 0.0f || hidden <= 0 || fc1_w.rows != 2 * hidden) {
            return SplitMlpPath::separate_linear_swiglu;
        }
        const auto g = weights::slice_rows(fc1_w, 0, hidden, true);
        const auto u = weights::slice_rows(fc1_w, hidden, hidden, true);
        if (!g.has_value() || !u.has_value()) return SplitMlpPath::separate_linear_swiglu;
        gate = probe_dense_for_measure(*g);
        up = probe_dense_for_measure(*u);
    }
    if (!supports_mx_mma_pair_dispatch(gate, up, rows, facts, paths)) {
        return SplitMlpPath::separate_linear_swiglu;
    }
    if (is_split) {
        if (pick_linear_path(gate, rows, facts, paths, true, nullptr, true, allow_native_wide,
                             prefer_a16_decode) != LinearPath::mx_mma ||
            pick_linear_path(up, rows, facts, paths, true, nullptr, true, allow_native_wide,
                             prefer_a16_decode) != LinearPath::mx_mma) {
            return SplitMlpPath::separate_linear_swiglu;
        }
        return SplitMlpPath::fused_mx_mma_pair;
    }
    if (rows >= 2 && rows <= 16) return SplitMlpPath::separate_linear_swiglu;
    const weights::Dense fc1 = probe_dense_for_measure(fc1_w);
    if (pick_linear_path(fc1, rows, facts, paths, true, nullptr, true, allow_native_wide,
                         prefer_a16_decode) != LinearPath::mx_mma) {
        return SplitMlpPath::separate_linear_swiglu;
    }
    return SplitMlpPath::fused_mx_mma_pair;
}

weights::ActMode preferred_quant_act_kind(const weights::Dense& w, int rows,
                                          const gpu::Facts& facts, const gpu::Paths& paths,
                                          bool allow_block_scaled_lt) noexcept {
    if (rows <= kernels::dense::k_max_decode_m || w.data == nullptr) return weights::ActMode::none;
    switch (pick_linear_path(w, rows, facts, paths, true, nullptr, allow_block_scaled_lt)) {
        case LinearPath::mxfp8_lt:
            return weights::ActMode::mxfp8;
        case LinearPath::native_fp8:
        case LinearPath::fp8_dequant:
            return weights::ActMode::fp8;
        case LinearPath::q8_tc:
            return weights::ActMode::q8_tc;
        case LinearPath::w8a8:
            return weights::ActMode::int8;
        case LinearPath::small_gemm_q8:
            return weights::ActMode::q8_small;
        case LinearPath::bf16_row1:
        case LinearPath::nvfp4_lt:
        case LinearPath::block_gemm_120a:
        case LinearPath::mx_mma:
        case LinearPath::fp8_a16:
        case LinearPath::gemv:
        case LinearPath::native_wide:
        case LinearPath::bf16_dequant:
            return weights::ActMode::none;
    }
    return weights::ActMode::none;
}

bool supports_fused_quant_act(const weights::Dense& w, int rows, weights::ActMode kind,
                              const gpu::Facts& facts, const gpu::Paths& paths,
                              bool allow_block_scaled_lt) noexcept {
    if (rows <= 0 || w.rows <= 0 || w.cols <= 0 || w.data == nullptr ||
        kind == weights::ActMode::none) {
        return false;
    }
    const QuantAct probe = QuantAct::fused(kind, nullptr, nullptr, rows, w.cols);
    const LinearPath path =
        pick_linear_path(w, rows, facts, paths, true, &probe, allow_block_scaled_lt);
    switch (kind) {
        case weights::ActMode::mxfp8:
            return path == LinearPath::mxfp8_lt && rows >= kernels::dense::k_mxfp8_lt_min_m;
        case weights::ActMode::nvfp4:
            return path == LinearPath::nvfp4_lt;
        case weights::ActMode::fp8:
            return (path == LinearPath::native_fp8 || path == LinearPath::fp8_dequant) &&
                   rows >= 16;
        case weights::ActMode::int8:
            return path == LinearPath::w8a8;
        case weights::ActMode::q8_tc:
            return path == LinearPath::q8_tc;
        case weights::ActMode::q8_small:
            return path == LinearPath::small_gemm_q8;
        case weights::ActMode::auto_pick:
        case weights::ActMode::a16:
        case weights::ActMode::f32:
        case weights::ActMode::q8_0:
        case weights::ActMode::q8_k:
        case weights::ActMode::exl3_had128:
        case weights::ActMode::none:
            return false;
    }
    return false;
}

}  // namespace seppia::nn
