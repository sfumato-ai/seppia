#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "draft/host/shared.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/vision/vision.h"
#include "model/cuda/data.h"
#include "model/cuda/runtime.h"
#include "model/cuda/vision.h"
#include "model/cuda/workspace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::model {
namespace {

namespace attn = kernels::attn;
namespace blas = kernels::blas;
namespace dense = kernels::dense;
namespace moe = kernels::moe;

constexpr int k_slide_split_rows = 1024;
static_assert((k_q_heads / k_kv_heads) * k_slide_split_rows % attn::k_prefill_block_rows == 0);

int image_token_count(const PromptImage& img) {
    SEPPIA_CHECK(img.height_px > 0 && img.width_px > 0 && img.rgb != nullptr,
                 "prefill: invalid PromptImage");
    const int rows = math::ceil_div(img.height_px, kernels::vision::k_tile);
    const int cols = math::ceil_div(img.width_px, kernels::vision::k_tile);
    return rows * cols;
}

struct ChunkImageSpan {
    const PromptImage* img = nullptr;
    int local_row = 0;
    int token_count = 0;
};

int choose_chunk_len(int chunk_pos0, int max_end, std::span<const PromptImage> images,
                     std::vector<ChunkImageSpan>& out_imgs) {
    out_imgs.clear();
    int end = max_end;
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (e <= chunk_pos0) continue;
        if (b < chunk_pos0 && e > chunk_pos0) {
            throw std::invalid_argument("prefill: chunk starts inside a PromptImage");
        }
        if (b >= end) continue;
        if (e > end) {
            if (b == chunk_pos0) {
                throw std::runtime_error("prefill: single PromptImage (" + std::to_string(n) +
                                         " tokens) exceeds prefill_chunk_tokens");
            }
            end = b;
            break;
        }
    }
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (b >= chunk_pos0 && e <= end) {
            out_imgs.push_back(ChunkImageSpan{&img, b - chunk_pos0, n});
        }
    }
    return end - chunk_pos0;
}

}  // namespace

PrefillResult run_prefill(const Weights& weights, const edit::Plan& edit_plan, State& state,
                          Workspace& ws, const gpu::Facts& facts, const gpu::Profile& profile,
                          VisionEncoder* vision, const PrefillRequest& req,
                          draft::Drafter* drafter, Stream stream) {
    const int total = static_cast<int>(req.tokens.size());
    if (total == 0) return PrefillResult{ws.checkpoint_logits_dev, 0, false};
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state.max_ctx_tokens,
                 "prefill: token range exceeds state.max_ctx_tokens");

    const PrefillSlice& pf = ws.borrow_prefill();
    const bool record_taps = req.record_taps && drafter != nullptr && drafter->has_taps() &&
                             pf.taps != nullptr;
    const gpu::Paths& paths = profile.precision.paths;
    gpu::Paths no_pdl_paths = paths;
    no_pdl_paths.pdl = gpu::PdlMode::off;

    auto gemm_bf16 = [&](const void* x, int ldx, const void* w, int ldw, void* y, int ldy,
                         bool y_f32, int m, int n, int k) {
        blas::bf16_gemm(x, ldx, w, ldw, y, ldy, y_f32, m, n, k, pf.blas_ws, pf.blas_ws_bytes,
                        stream, paths.prefill_gemm, facts.sms);
    };

    auto bf16_rows = [&](const weights::Dense& d) -> const void* {
        if (d.format == weights::DenseFormat::bf16) return d.data;
        SEPPIA_CHECK(pf.wscratch != nullptr, "prefill: missing dequant weight scratch");
        dense::dequant_rows(d, pf.wscratch, stream);
        return pf.wscratch;
    };

    const std::size_t wscratch_bytes =
        std::max(std::max(static_cast<std::size_t>(k_proj_rows_full) * k_hidden,
                          static_cast<std::size_t>(k_hidden) * k_q_heads * k_head_dim),
                 pf.wscratch == pf.rel
                     ? static_cast<std::size_t>(pf.max_chunk) * k_q_heads * k_rel_extent
                     : std::size_t{0}) *
        sizeof(uint16_t);

    struct DensePart {
        int begin;
        int end;
        int input;
    };

    auto try_fp8_dense = [&](const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                             uint16_t* y_bf16, int ldy, int m, const DensePart* parts, int nparts,
                             bool multi_wproj_scale) -> bool {
        constexpr std::size_t k_align_bytes = 256;
        const bool unpack_w = (w.format == weights::DenseFormat::int8);
        const std::size_t w_bytes =
            unpack_w ? math::align_up(static_cast<std::size_t>(w.rows) * w.cols, k_align_bytes)
                     : std::size_t{0};
        const std::size_t x_bytes =
            math::align_up(static_cast<std::size_t>(x_slots) * m * w.cols, k_align_bytes);
        const std::size_t s_bytes =
            math::align_up(static_cast<std::size_t>(x_slots) * m * sizeof(float), k_align_bytes);
        if (w_bytes + x_bytes + s_bytes > wscratch_bytes) return false;

        auto* scratch = reinterpret_cast<std::byte*>(pf.wscratch);
        auto* x_fp8 = scratch + w_bytes;
        auto* x_scales = reinterpret_cast<float*>(scratch + w_bytes + x_bytes);
        dense::quantize_act_fp8(x_bf16, x_slots * m, w.cols, x_fp8, x_scales, stream);
        const std::byte* w_fp8 = static_cast<const std::byte*>(w.data);
        if (unpack_w) {
            dense::unpack_int8_to_fp8(w, scratch, stream);
            w_fp8 = scratch;
        }
        for (int i = 0; i < nparts; ++i) {
            const DensePart& pt = parts[i];
            if (!blas::fp8_gemm(
                    x_fp8 + static_cast<std::size_t>(pt.input) * m * w.cols, w.cols,
                    w_fp8 + static_cast<std::size_t>(pt.begin) * w.cols, w.cols, y_bf16 + pt.begin,
                    ldy, false, m, pt.end - pt.begin, w.cols, false, pf.blas_ws, pf.blas_ws_bytes,
                    stream, paths.prefill_gemm, facts.sms)) {
                return false;
            }
        }
        const auto* w_scales = static_cast<const float*>(w.scales);
        if (multi_wproj_scale) {
            dense::scale_wproj_bf16(y_bf16, ldy, x_scales, m, w_scales, m, w.rows, stream);
        } else {
            for (int i = 0; i < nparts; ++i) {
                const DensePart& pt = parts[i];
                dense::scale_bf16_rows_cols(
                    y_bf16 + pt.begin, ldy, x_scales + static_cast<std::size_t>(pt.input) * m,
                    w_scales + pt.begin, m, pt.end - pt.begin, stream);
            }
        }
        return true;
    };

    auto try_int8_dense = [&](const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                              uint16_t* y_bf16, int ldy, int m, const DensePart* parts,
                              int nparts) -> bool {
        constexpr std::size_t k_align_bytes = 256;
        if (pf.blas_ws == nullptr || pf.blas_ws_bytes < (std::size_t{1} << 20)) return false;
        const int w_pad_rows = math::align_up(w.rows, 16);
        const int m_pad = math::align_up(m, 16);
        const std::size_t w_bytes =
            math::align_up(static_cast<std::size_t>(w_pad_rows) * w.cols, k_align_bytes);
        const std::size_t x_bytes =
            math::align_up(static_cast<std::size_t>(x_slots) * m_pad * w.cols, k_align_bytes);
        const std::size_t s_bytes =
            math::align_up(static_cast<std::size_t>(x_slots) * m_pad * sizeof(float), k_align_bytes);
        if (w_bytes + x_bytes + s_bytes > wscratch_bytes) return false;

        auto* scratch = reinterpret_cast<std::byte*>(pf.wscratch);
        auto* w_i8 = reinterpret_cast<int8_t*>(scratch);
        auto* x_i8 = reinterpret_cast<int8_t*>(scratch + w_bytes);
        auto* x_scales = reinterpret_cast<float*>(scratch + w_bytes + x_bytes);
        dense::quantize_act_int8(x_bf16, x_slots, m, m_pad, w.cols, x_i8, x_scales, stream);
        dense::unpack_int8_rows(w, w_i8, w_pad_rows, stream);

        auto* y_i32 = static_cast<int32_t*>(pf.blas_ws);
        const std::size_t max_i32 = pf.blas_ws_bytes / sizeof(int32_t);
        const auto* w_scales = static_cast<const float*>(w.scales);
        for (int i = 0; i < nparts; ++i) {
            const DensePart& pt = parts[i];
            const int n = pt.end - pt.begin;
            const int n_pad = math::align_up(n, 16);
            if (pt.begin + n_pad > w_pad_rows) return false;
            const int cap_m = static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(m_pad), max_i32 / static_cast<std::size_t>(n_pad)));
            const int cap_m16 = (cap_m / 16) * 16;
            if (cap_m16 <= 0) return false;
            int m_tile = cap_m16;
            if (m_tile < m_pad) {
                const int tiles = math::ceil_div(m_pad, cap_m16);
                m_tile = std::min(cap_m16, math::align_up(math::ceil_div(m_pad, tiles), 128));
            }
            const int8_t* x_slot = x_i8 + static_cast<std::size_t>(pt.input) * m_pad * w.cols;
            const float* xs_slot = x_scales + static_cast<std::size_t>(pt.input) * m_pad;
            const int8_t* w_part = w_i8 + static_cast<std::size_t>(pt.begin) * w.cols;
            for (int t0 = 0; t0 < m; t0 += m_tile) {
                const int sub_m = std::min(m_tile, m - t0);
                const int sub_m_pad = math::align_up(sub_m, 16);
                if (!blas::int8_gemm(x_slot + static_cast<std::size_t>(t0) * w.cols, w.cols,
                                     w_part, w.cols, y_i32, n_pad, sub_m_pad, n_pad, w.cols,
                                     nullptr, 0, stream, paths.prefill_gemm, facts.sms)) {
                    return false;
                }
                dense::scale_i32_to_bf16(
                    y_i32, n_pad, y_bf16 + static_cast<std::size_t>(t0) * ldy + pt.begin, ldy,
                    xs_slot + t0, w_scales + pt.begin, sub_m, n, stream);
            }
        }
        return true;
    };

    auto try_quant_dense = [&](const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                               uint16_t* y_bf16, int ldy, int m, const DensePart* parts,
                               int nparts, bool multi_wproj_scale) -> bool {
        if (w.row_map != nullptr || w.scales == nullptr || pf.wscratch == nullptr) return false;
        if ((w.cols % 16) != 0 || (ldy % 8) != 0) return false;
        if (facts.has_fp8 &&
            (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8)) {
            return try_fp8_dense(w, x_bf16, x_slots, y_bf16, ldy, m, parts, nparts,
                                 multi_wproj_scale);
        }
        if (w.format == weights::DenseFormat::int8) {
            return try_int8_dense(w, x_bf16, x_slots, y_bf16, ldy, m, parts, nparts);
        }
        return false;
    };

    std::vector<ChunkImageSpan> chunk_imgs;
    std::vector<int32_t> sanitized_tokens;
    int processed = 0;

    while (processed < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, processed, true};
        }

        const int pos0 = req.start_pos + processed;
        const int max_end = pos0 + std::min(pf.max_chunk, total - processed);
        const int t_len = choose_chunk_len(pos0, max_end, req.images, chunk_imgs);
        SEPPIA_CHECK(t_len >= 1 && t_len <= pf.max_chunk, "prefill: invalid chunk length");

        const std::span<const int32_t> chunk_tokens =
            req.tokens.subspan(static_cast<std::size_t>(processed), static_cast<std::size_t>(t_len));
        const std::size_t tok_bytes = static_cast<std::size_t>(t_len) * sizeof(int32_t);
        if (ws.token_stage_host) {
            if (ws.token_stage_busy) ws.token_stage_done.sync();
            std::memcpy(ws.token_stage_host.data(), chunk_tokens.data(), tok_bytes);
            CUDA_CHECK(cudaMemcpyAsync(pf.tokens_i32, ws.token_stage_host.data(), tok_bytes,
                                       cudaMemcpyHostToDevice, stream));
            ws.token_stage_done.record(stream);
            ws.token_stage_busy = true;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(pf.tokens_i32, chunk_tokens.data(), tok_bytes,
                                       cudaMemcpyHostToDevice, stream));
            cuda::sync_setup(stream);
        }

        std::vector<cuda::DeviceBuffer> encoded_imgs;
        if (!chunk_imgs.empty()) {
            if (vision == nullptr) {
                throw std::runtime_error("prefill: prompt contains images but vision is disabled");
            }
            encoded_imgs.reserve(chunk_imgs.size());
            for (const ChunkImageSpan& ci : chunk_imgs) {
                encoded_imgs.push_back(
                    vision->encode(ci.img->rgb->data(), ci.img->height_px, ci.img->width_px));
            }
        }

        dense::widen_ids(pf.tokens_i32, t_len, pf.ids, draft::k_image_placeholder_token_id, stream);
        dense::embed(pf.ids, t_len, weights.embed, weights.embed_norm, pf.b0, no_pdl_paths, stream);

        for (std::size_t i = 0; i < chunk_imgs.size(); ++i) {
            dense::put_rows(encoded_imgs[i].data(), chunk_imgs[i].token_count,
                            pf.b0 + static_cast<std::size_t>(chunk_imgs[i].local_row) * k_hidden,
                            stream);
        }
        if (!encoded_imgs.empty()) {
            cuda::sync_setup(stream);
            encoded_imgs.clear();
        }

        const int tail_rows = pf.kpos_rows - (k_window + t_len);
        if (tail_rows > 0) {
            const std::size_t tail_off = static_cast<std::size_t>(k_window + t_len) * k_kv_dim;
            const std::size_t tail_bytes =
                static_cast<std::size_t>(tail_rows) * k_kv_dim * sizeof(uint16_t);
            CUDA_CHECK(cudaMemsetAsync(pf.krows + tail_off, 0, tail_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(pf.vrows + tail_off, 0, tail_bytes, stream));
        }

        const std::size_t slab = static_cast<std::size_t>(t_len) * k_hidden;
        auto mix = [&](const float* const* blocks, int nblocks, const float* base,
                       const float* write, const edit::Visit& visit, float* partial_out,
                       const float* queries, int q_count, const float* norm_w, uint16_t* out_bf16,
                       float* out_f32) {
            dense::Mix p{};
            p.blocks = nblocks > 0 ? blocks : nullptr;
            p.nblocks = nblocks;
            p.base = base;
            p.write = write;
            p.visit = write != nullptr ? visit : edit::Visit{};
            p.partial_out = partial_out;
            p.queries = queries;
            p.queries_count = q_count;
            p.norm_w = norm_w;
            p.out_bf16 = out_bf16;
            p.out_f32 = out_f32;
            p.m = t_len;
            dense::block_residual_prefill(p, stream);
        };

        auto run_gates = [&](const dense::GateRows& rows, int num_gates, const uint16_t* down,
                             const uint16_t* forget, const uint16_t* gain, const float* norm_w,
                             uint16_t* out) {
            dense::gate_inputs(rows, num_gates, t_len, pf.gin, stream);
            for (int g = 0; g < num_gates; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                gemm_bf16(pf.gin + gu * t_len * 2 * k_hidden, 2 * k_hidden,
                          down + gu * k_gate_rank * 2 * k_hidden, 2 * k_hidden, pf.g16,
                          k_gate_rank, false, t_len, k_gate_rank, 2 * k_hidden);
                gemm_bf16(pf.g16, k_gate_rank, forget + gu * k_hidden * k_gate_rank, k_gate_rank,
                          pf.fpre, k_hidden, true, t_len, k_hidden, k_gate_rank);
                gemm_bf16(pf.g16, k_gate_rank, gain + gu * k_hidden * k_gate_rank, k_gate_rank,
                          pf.gpre, k_hidden, true, t_len, k_hidden, k_gate_rank);
                dense::gate_apply(rows.h[g], rows.msg[g], pf.fpre, pf.gpre,
                                  norm_w + gu * k_hidden, t_len, out + gu * slab, stream);
            }
        };

        moe::Workspace moe_ws{};
        moe_ws.scratch = pf.moe_route_scratch;
        moe_ws.scratch_bytes = pf.moe_route_bytes;
        moe::RouteWork route_work = moe::bind_route_work(moe_ws, pf.max_chunk);
        route_work.tile_rows = moe::tile_rows(t_len);

        int prev_v = -1;
        int tap = 0;

        for (int v = 0; v < arch::k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            const int l = k_visits[vu].layer;
            const int p = k_visits[vu].pass;
            const Layer& layer = weights.layers[static_cast<std::size_t>(l)];
            const bool msgs = layer.loop && p > 0;
            const bool boundary = (l % k_block_layers == 0);

            auto [hid, base, write] = visit_inputs(pf, v, l, p);

            const edit::Visit prev_mlp_edit =
                prev_v >= 0 ? edit_plan.mlp[static_cast<std::size_t>(prev_v)] : edit::Visit{};

            const float* attn_q = l > 0 ? layer.attn_query : nullptr;
            const int attn_nq = l > 0 ? layer.attn_query_count : 1;
            float* partial_out = hid != base ? hid : nullptr;

            if (msgs) {
                const int i = l - arch::k_loop_start;
                const auto pm1 = static_cast<std::size_t>(p - 1);
                const float* src_base = i == 0 ? pf.part : pf.e[pm1];
                const float* src_write = i == 0 ? pf.y2 : nullptr;
                dense::Mix msg_mix{};
                msg_mix.blocks = pf.block_tables.msg_blocks_dev[pm1];
                msg_mix.nblocks = 1;
                msg_mix.base = src_base;
                msg_mix.write = src_write;
                msg_mix.visit = src_write != nullptr ? prev_mlp_edit : edit::Visit{};
                msg_mix.partial_out = i == 0 ? pf.e[pm1] : nullptr;
                msg_mix.queries =
                    weights.message_queries + static_cast<std::size_t>(i) * 4 * k_hidden;
                msg_mix.queries_count = 4;
                msg_mix.out_f32 = pf.msgs;
                msg_mix.m = t_len;
                if (i == 0) write = nullptr;

                dense::Mix attn_mix{};
                attn_mix.blocks = pf.block_tables.attn_blocks_dev[vu];
                attn_mix.nblocks = pf.block_tables.attn_nblocks[vu];
                attn_mix.base = base;
                attn_mix.write = write;
                attn_mix.visit = write != nullptr ? prev_mlp_edit : edit::Visit{};
                attn_mix.partial_out = partial_out;
                attn_mix.queries = attn_q;
                attn_mix.queries_count = attn_nq;
                attn_mix.out_f32 = pf.mixf;
                attn_mix.m = t_len;
                dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, stream);
                dense::GateRows grows{};
                for (int g = 0; g < 3; ++g) {
                    grows.h[g] = pf.mixf + (layer.full ? static_cast<std::size_t>(g) : 0u) * slab;
                    grows.msg[g] = pf.msgs + static_cast<std::size_t>(g) * slab;
                }
                run_gates(grows, 3, layer.qkv_gate_down, layer.qkv_gate_forget, layer.qkv_gate_gain,
                          layer.attn_norm3, pf.xin);
            } else {
                mix(pf.block_tables.attn_blocks_dev[vu], pf.block_tables.attn_nblocks[vu], base,
                    write, prev_mlp_edit, partial_out, attn_q, attn_nq, layer.attn_norm3, pf.xin,
                    nullptr);
            }

            if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
                if (record_taps) {
                    dense::store_tap(hid, t_len,
                                     pf.taps + static_cast<std::size_t>(tap) * k_hidden,
                                     static_cast<int64_t>(k_num_taps) * k_hidden, stream);
                }
                ++tap;
            }

            const int r_rows = proj_rows(layer.full);
            const bool single = !layer.full && !msgs;
            constexpr DensePart k_wproj_parts[5] = {
                {k_seg_begin[k_seg_q], k_seg_begin[k_seg_k], 0},
                {k_seg_begin[k_seg_k], k_seg_begin[k_seg_v], 1},
                {k_seg_begin[k_seg_v], k_seg_begin[k_seg_k_dyn], 2},
                {k_seg_begin[k_seg_k_dyn], k_seg_begin[k_seg_v_dyn], 1},
                {k_seg_begin[k_seg_v_dyn], k_seg_begin[k_num_segs], 2},
            };
            const DensePart single_part{0, r_rows, 0};
            const int n_wproj_parts = single ? 1 : (layer.full ? 5 : 3);
            if (!try_quant_dense(layer.wproj, pf.xin, single ? 1 : 3, pf.proj, r_rows, t_len,
                                 single ? &single_part : k_wproj_parts, n_wproj_parts, !single)) {
                const auto* wp = static_cast<const uint16_t*>(bf16_rows(layer.wproj));
                if (single) {
                    gemm_bf16(pf.xin, k_hidden, wp, k_hidden, pf.proj, r_rows, false, t_len, r_rows,
                              k_hidden);
                } else {
                    for (int pi = 0; pi < n_wproj_parts; ++pi) {
                        const DensePart& part = k_wproj_parts[pi];
                        gemm_bf16(pf.xin + static_cast<std::size_t>(part.input) * slab, k_hidden,
                                  wp + static_cast<std::size_t>(part.begin) * k_hidden, k_hidden,
                                  pf.proj + part.begin, r_rows, false, t_len, part.end - part.begin,
                                  k_hidden);
                    }
                }
            }

            attn::Prep ap{};
            ap.proj = pf.proj;
            ap.proj_ld = r_rows;
            ap.tokens = t_len;
            ap.pos0 = pos0;
            ap.full = layer.full;
            ap.q_scale = layer.q_scale;
            ap.r_scale = layer.r_scale;
            ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
            ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
            ap.conv_k_state = state.conv_k_at(v);
            ap.conv_v_state = state.conv_v_at(v);
            ap.q_out = pf.q;
            ap.rel_out = pf.rel16;

            attn::Prefill at{};
            at.q = pf.q;
            at.tokens = t_len;
            at.pos0 = pos0;
            at.rel = pf.rel;
            at.proj = pf.proj;
            at.proj_ld = r_rows;
            at.out = pf.attn_out;

            const bool packed_lb = layer.full && kv::is_low_bit(state.kv_format);
            if (packed_lb) {
                const int fi = k_full_index[vu];
                const auto fiu = static_cast<std::size_t>(fi);
                ap.k_out = pf.krows;
                ap.v_out = pf.vrows;
                ap.out_fp8 = false;
                attn::prep(ap, stream);
                attn::pack_kv(state.kv_cache_view(), fi, pf.krows, pf.vrows, t_len, pos0, stream);
                if (kv::is_sealed(state.kv_format) && pos0 == 0) {
                    at.k = pf.krows;
                    at.v = pf.vrows;
                    at.aux = nullptr;
                    at.format = kv::Format::bf16;
                    at.kv_len = t_len;
                    at.window = 0;
                } else {
                    at.k = state.k_full[fiu];
                    at.v = state.v_full[fiu];
                    at.aux = state.aux_full[fiu];
                    if (kv::is_sealed(state.kv_format)) {
                        at.k_sink = state.k_sink_at(fi);
                        at.v_sink = state.v_sink_at(fi);
                        at.k_win = state.k_win_at(fi);
                        at.v_win = state.v_win_at(fi);
                    }
                    at.format = state.kv_format;
                    at.kv_len = pos0 + t_len;
                    at.window = 0;
                }
            } else if (layer.full) {
                const auto fi = static_cast<std::size_t>(k_full_index[vu]);
                const bool fp8 = state.kv_format == kv::Format::fp8;
                const std::size_t off =
                    static_cast<std::size_t>(pos0) * k_kv_dim * (fp8 ? 1u : 2u);
                ap.k_out = static_cast<std::byte*>(state.k_full[fi]) + off;
                ap.v_out = static_cast<std::byte*>(state.v_full[fi]) + off;
                ap.out_fp8 = fp8;
                attn::prep(ap, stream);
                at.k = state.k_full[fi];
                at.v = state.v_full[fi];
                at.format = state.kv_format;
                at.kv_len = pos0 + t_len;
                at.window = 0;
            } else {
                const int ri = k_ring_index[vu];
                uint16_t* k_ring = state.k_ring_at(ri);
                uint16_t* v_ring = state.v_ring_at(ri);
                int64_t* rpos = state.ring_pos_at(ri);
                attn::ring_gather(k_ring, v_ring, rpos, pos0, t_len, pf.krows, pf.vrows, pf.kpos,
                                  pf.kpos_rows, stream);
                ap.k_out = pf.krows + static_cast<std::size_t>(k_window) * k_kv_dim;
                ap.v_out = pf.vrows + static_cast<std::size_t>(k_window) * k_kv_dim;
                ap.out_fp8 = false;
                attn::prep(ap, stream);
                attn::ring_update(pf.krows, pf.vrows, pos0, t_len, k_ring, v_ring, rpos, stream);
                attn::key_tile_bounds(pf.kpos, k_window + t_len, pf.bounds, stream);
                at.k = pf.krows;
                at.v = pf.vrows;
                at.format = kv::Format::bf16;
                at.kpos = pf.kpos;
                at.bounds = pf.bounds;
                at.kv_len = k_window + t_len;
                at.window = k_window;
            }

            dense::conv_state_update(state.conv_k_at(v), pf.proj + k_seg_begin[k_seg_k], r_rows,
                                     t_len, k_kv_dim, stream);
            dense::conv_state_update(state.conv_v_at(v), pf.proj + k_seg_begin[k_seg_v], r_rows,
                                     t_len, k_kv_dim, stream);

            constexpr bool fuse_rel = true;
            if (fuse_rel) {
                at.rel = pf.rel16;
                at.rel_proj = layer.rel_proj;
                gpu::Paths attn_paths = paths;
                attn_paths.sliding_prefill = gpu::SlidingPrefillPath::whole_chunk;
                attn::prefill(at, facts, attn_paths, stream);
            } else {
                const bool split_slide =
                    !layer.full &&
                    paths.sliding_prefill == gpu::SlidingPrefillPath::split_1024_l2 &&
                    t_len > k_slide_split_rows;
                if (!split_slide) {
                    attn::rel_logits(pf.rel16, layer.rel_proj, t_len, pf.rel, stream);
                    attn::prefill(at, facts, paths, stream);
                } else {
                    for (int t0 = 0; t0 < t_len; t0 += k_slide_split_rows) {
                        const int sub_t = std::min(k_slide_split_rows, t_len - t0);
                        attn::rel_logits(
                            pf.rel16 + static_cast<std::size_t>(t0) * k_q_heads * k_d_rel,
                            layer.rel_proj, sub_t, pf.rel, stream);
                        attn::Prefill sub = at;
                        sub.q = pf.q + static_cast<std::size_t>(t0) * k_q_heads * k_head_dim;
                        sub.tokens = sub_t;
                        sub.pos0 = pos0 + t0;
                        sub.rel = pf.rel;
                        sub.proj = pf.proj + static_cast<std::size_t>(t0) * r_rows;
                        sub.out = pf.attn_out + static_cast<std::size_t>(t0) * k_q_heads * k_head_dim;
                        attn::prefill(sub, facts, paths, stream);
                    }
                }
            }

            const DensePart wo_part{0, k_hidden, 0};
            if (!try_quant_dense(layer.wo, pf.attn_out, 1, pf.wo_out, k_hidden, t_len, &wo_part, 1,
                                 false)) {
                const void* wo_bf16 = bf16_rows(layer.wo);
                gemm_bf16(pf.attn_out, k_q_heads * k_head_dim, wo_bf16, k_q_heads * k_head_dim,
                          pf.wo_out, k_hidden, false, t_len, k_hidden, k_q_heads * k_head_dim);
            }
            dense::static_conv(pf.wo_out, k_hidden, t_len, k_hidden, layer.attn_conv,
                               state.conv_attn_at(v), pf.y, stream);
            dense::conv_state_update(state.conv_attn_at(v), pf.wo_out, k_hidden, t_len, k_hidden,
                                     stream);

            const float* mbase = boundary ? nullptr : hid;
            if (msgs) {
                mix(pf.block_tables.mlp_blocks_dev[vu], pf.block_tables.mlp_nblocks[vu], mbase,
                    pf.y, edit_plan.attn[vu], pf.part, layer.mlp_query, 1, nullptr, nullptr,
                    pf.mixm);
                dense::GateRows grows{};
                grows.h[0] = pf.mixm;
                grows.msg[0] = pf.msgs + 3 * slab;
                run_gates(grows, 1, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                          layer.mlp1_gate_gain, layer.mlp_norm, pf.xm);
            } else {
                mix(pf.block_tables.mlp_blocks_dev[vu], pf.block_tables.mlp_nblocks[vu], mbase,
                    pf.y, edit_plan.attn[vu], pf.part, layer.mlp_query, 1, layer.mlp_norm, pf.xm,
                    nullptr);
            }

            gemm_bf16(pf.xm, k_hidden, layer.router_bf16, k_hidden, pf.router_logits, k_experts,
                      true, t_len, k_experts, k_hidden);
            moe::topk(pf.router_logits, layer.router_bias, t_len, pf.idx, pf.wts, route_work.counts,
                      stream);
            moe::route(pf.idx, t_len, route_work, stream);
            const std::size_t proj_scratch_bytes =
                static_cast<std::size_t>(pf.max_chunk) * k_proj_rows_full * sizeof(uint16_t);
            auto bind_q_scratch = [&](int rows, int cols, uint8_t*& codes_out,
                                      float*& scales_out) -> bool {
                constexpr std::size_t k_q_align_bytes = 256;
                const std::size_t code_bytes =
                    math::align_up(static_cast<std::size_t>(rows) * cols, k_q_align_bytes);
                const std::size_t scale_bytes = static_cast<std::size_t>(rows) * sizeof(float);
                if (code_bytes + scale_bytes > proj_scratch_bytes) return false;
                codes_out = reinterpret_cast<uint8_t*>(pf.proj);
                scales_out = reinterpret_cast<float*>(codes_out + code_bytes);
                return true;
            };
            auto run_moe_stage = [&](weights::ExpertFormat fmt, weights::GateUpLayout layout,
                                     bool is_gate_up, const uint16_t* in_bf16, int q_rows,
                                     int q_cols, uint16_t* out_bf16, auto fp8_fn, auto int8_fn,
                                     auto bf16_fn) {
                uint8_t* q_bytes = nullptr;
                float* q_scales = nullptr;
                if (moe::wgemm_fp8_supported(fmt, layout, is_gate_up, facts) &&
                    bind_q_scratch(q_rows, q_cols, q_bytes, q_scales)) {
                    moe::quantize_fp8(in_bf16, q_rows, q_cols, q_bytes, q_scales, stream);
                    fp8_fn(layer.experts, q_bytes, q_scales, t_len, route_work, out_bf16, facts,
                           stream);
                    perf::state().moe_mma.hit(true);
                } else if (!facts.has_fp8 &&
                           moe::wgemm_int8_supported(fmt, layout, is_gate_up, facts) &&
                           bind_q_scratch(q_rows, q_cols, q_bytes, q_scales)) {
                    auto* q_i8 = reinterpret_cast<int8_t*>(q_bytes);
                    moe::quantize_int8(in_bf16, q_rows, q_cols, q_i8, q_scales, stream);
                    int8_fn(layer.experts, q_i8, q_scales, t_len, route_work, out_bf16, facts,
                            stream);
                    perf::state().moe_mma.hit(true);
                } else {
                    bf16_fn(layer.experts, in_bf16, t_len, route_work, out_bf16, facts, stream);
                }
            };
            run_moe_stage(layer.experts.w13_format, layer.experts.gate_up, true, pf.xm, t_len,
                          k_hidden, pf.act, moe::wgemm_gate_up_fp8, moe::wgemm_gate_up_int8,
                          moe::wgemm_gate_up);
            run_moe_stage(layer.experts.w2_format, weights::GateUpLayout::interleaved, false,
                          pf.act, t_len * k_top_k, k_inter, pf.down, moe::wgemm_down_fp8,
                          moe::wgemm_down_int8, moe::wgemm_down);
            moe::combine(pf.down, pf.wts, t_len, pf.moe_sum, stream);
            dense::static_conv(pf.moe_sum, k_hidden, t_len, k_hidden, layer.mlp_conv,
                               state.conv_mlp_at(v), pf.y2, stream);
            dense::conv_state_update(state.conv_mlp_at(v), pf.moe_sum, k_hidden, t_len, k_hidden,
                                     stream);

            prev_v = v;
        }

        mix(pf.block_tables.final_blocks_dev, 4, pf.part, pf.y2,
            edit_plan.mlp[static_cast<std::size_t>(prev_v)], nullptr, weights.final_query, 1,
            weights.final_norm, pf.xf, nullptr);

        if (record_taps) {
            CUDA_CHECK(cudaMemcpy2DAsync(pf.taps + static_cast<std::size_t>(k_num_taps - 1) * k_hidden,
                                         static_cast<std::size_t>(k_num_taps) * k_hidden * sizeof(uint16_t),
                                         pf.xf, static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
                                         static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
                                         static_cast<std::size_t>(t_len), cudaMemcpyDeviceToDevice,
                                         stream));
        }

        if (drafter != nullptr) {
            std::span<const int32_t> draft_toks = chunk_tokens;
            if (draft::has_negative_tokens(chunk_tokens)) {
                draft::sanitize_tokens(chunk_tokens, sanitized_tokens);
                draft_toks = sanitized_tokens;
            }
            drafter->note_prompt(draft_toks, record_taps ? pf.taps : nullptr, pos0, stream);
        }

        processed += t_len;
        state.length = req.start_pos + processed;

        if (processed == total) {
            dense::head(pf.xf + static_cast<std::size_t>(t_len - 1) * k_hidden, 1, weights.unembed,
                        ws.checkpoint_logits_dev, facts, no_pdl_paths, stream);
        }
    }

    const CheckpointSlice& ckpt = ws.borrow_checkpoint();
    state.save_checkpoint(ckpt.ptr, stream);
    return PrefillResult{ws.checkpoint_logits_dev, processed, false};
}

}  // namespace seppia::model
