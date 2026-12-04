#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32)
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) compact_unique_with_slot_map_warp0(idx, nslots, uexp, umask, slot_u, nuniq);
    __syncthreads();

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / D::k_down_groups;
    const int c = 4 * (warp % D::k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

            uint32_t xv[16];
            load_act_chunk_or_zero<true, kI>(act, umask[u], g, m, c, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
        reduce_down_par_tile<D::k_down_groups, D::k_down_warps>(warp, lane, g, t, base, u_count,
                                                                 d, part, ybuf);
    }
    pdl_trigger();
    combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf);
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool k_loop,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 1)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + kExperts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

        uint32_t xv[16];
        load_act_chunk_or_zero<true, kI>(act, mask, g, m, c, xv);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_down_split_tile<D::k_split_warps>(warp, lane, g, t, tile, slot, m, d, part, down_y);
    });

    finish_down_split<Tree, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state,
                                          out, conv_hist, down_y, arrived, first, sbuf, last,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
void launch_down_fast(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                      const gpu::Facts& facts, bool evict_first, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool small_sm_grid = facts.sms > 0 && facts.sms < 100;
                dispatch_bool(small_sm_grid, [&](auto pipe_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_stream4_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value,
                                                   std::decay_t<decltype(pipe_c)>::value>,
                        dim3(kH / 4), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, wf,
                        conv_w, conv_state, out, conv_hist));
                });
            } else if constexpr (kI == 1152) {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
            const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
            CUDA_CHECK(pdl_launch(
                moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                         std::decay_t<decltype(streamk_c)>::value,
                                         std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc,
                wf, m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
        };

        if (facts.sms > 0) {
            const bool want_streamk = (facts.sms >= 100) || (m >= 5);
            if (want_streamk) {
                const int grid_n = std::max(D::k_down_tiles + 1, 2 * facts.sms);
                const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                const std::size_t need_scratch_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) *
                    static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                    static_cast<std::size_t>(k_tile) * sizeof(float);
                const std::size_t need_counter_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                if (ws.scratch != nullptr && ws.counters != nullptr &&
                    ws.scratch_bytes >= need_scratch_bytes &&
                    ws.counter_bytes >= need_counter_bytes) {
                    launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                              ws.counters, max_sharers);
                    return;
                }
            }
            if constexpr (k_fmt == 0) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0, std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            } else {
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
            }
            return;
        }
        CUDA_CHECK(pdl_launch(
            moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt, std::decay_t<decltype(evict_c)>::value, Tree>,
            dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
            wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
    });
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                         bool use_split, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (!use_split) {
        CUDA_CHECK(pdl_launch(
            moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>, dim3(D::k_down_tiles),
            dim3(D::k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w, expert.w2_scale,
            expert.w2_factor, m, conv_w, conv_state, out, conv_hist, tree_mask));
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    dispatch_bool(gy < m * k_topk, [&](auto loop_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_split_generic_kernel<kH, kI, kExperts, k_fmt, std::decay_t<decltype(loop_c)>::value, Tree>,
            dim3(D::k_down_tiles, gy), dim3(D::k_split_warps * 32), 0, stream, false, act, idx,
            wts, w, expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out, conv_hist,
            static_cast<uint16_t*>(ws.scratch), ws.counters, tree_mask));
    });
}

template <int kH, int kI, int kExperts, weights::ExpertFormat kF, l2::Evict kE>
void launch_down_q4_fast(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out_f32, float* conv_hist_f32, const uint8_t* active_tree_mask,
                         const Workspace& ws, const gpu::Facts& facts, bool use_tree,
                         bool enable_pdl, Stream stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (m == 1) {
        if constexpr (kF == weights::ExpertFormat::q4_k) {
            CUDA_CHECK(pdl_launch(moe_down_q4k_m1_direct_kernel<kH, kI, kE>, dim3(kH / 4),
                                  dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        } else {
            CUDA_CHECK(pdl_launch(moe_down_q8_m1_fast_kernel<kH, kI, kF, kE>, dim3(kH / 8),
                                  dim3(256), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        }
    } else if (kF == weights::ExpertFormat::q4_k && facts.cc() >= 89) {
        if constexpr (kF == weights::ExpertFormat::q4_k) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q4k_multi_direct_kernel<kH, kI, kExperts,
                                                     std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 4), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        }
    } else {
        const int nslots = m * k_topk;
        const std::size_t q8_bytes =
            static_cast<std::size_t>(nslots) * (kI / 32) * sizeof(Q8Block);
        if (ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes) {
            auto* q_act = static_cast<Q8Block*>(ws.scratch);
            CUDA_CHECK(pdl_launch(
                quantize_q8_1_global_kernel<kI, kF == weights::ExpertFormat::q4_k>, dim3(nslots),
                dim3(64), 0, stream, enable_pdl, act_bf16, nslots, q_act));
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_preq_kernel<kH, kI, kExperts, kF,
                                                  std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 4), dim3(256), 0, stream, enable_pdl, q_act, idx, wts, w, m, conv_w,
                    conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        } else {
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                             std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        }
    }
}

template <int kH, int kI, int kExperts>
void down_impl(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::down: m must be in 1..8");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::down: conv_hist_f32 requires conv_w");

    const weights::ExpertFormat fmt = expert.w2_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    }
    SEPPIA_CHECK(kI % expert_block_qk(fmt) == 0,
                 "moe::down: inter dim is not divisible by expert w2 block size");

    bool use_split = false;
    if (fmt == weights::ExpertFormat::nvfp4) {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k;
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        use_split = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k;
    } else if (kH == 2048 && kI == 512 && kExperts == 256 &&
               (fmt == weights::ExpertFormat::iq4_xs || fmt == weights::ExpertFormat::q4_k)) {
        use_split = false;
    } else {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }
    if (use_split) {
        const Shape s{.hidden = kH, .inter = kI, .experts = kExperts, .top_k = k_topk};
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m, s),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m, s),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first =
        paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;

#ifdef SEPPIA_HAS_SM120A
    if (!use_tree && paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a &&
        facts.has_block_scaled_mma &&
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp8)) {
        detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                          conv_hist_f32, ws, use_split, evict_first, enable_pdl,
                          Shape{kH, kI, kExperts, k_topk, false}, stream);
        return;
    }
#endif
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (std::decay_t<decltype(fmt_tag)>::value == weights::ExpertFormat::nvfp4) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_fast<kH, kI, kExperts, 0, std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, facts, evict_first, enable_pdl, stream);
            });
        } else if constexpr (std::decay_t<decltype(fmt_tag)>::value ==
                             weights::ExpertFormat::mxfp8) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_fast<kH, kI, kExperts, 1, std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, facts, evict_first, enable_pdl, stream);
            });
        } else if constexpr (kH == 2048 && kI == 512 && kExperts == 256 &&
                             (std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::iq4_xs ||
                              std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::q4_k)) {
            dispatch_evict(evict_first, [&](auto evict_c) {
                launch_down_q4_fast<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(evict_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, facts, use_tree, enable_pdl, stream);
            });
        } else if constexpr (kI % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_generic<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, use_split, enable_pdl, stream);
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const weights::Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream, const Shape& shape) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            down_impl<2304, 1152, 128>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                       conv_hist_f32, nullptr, ws, facts, paths, stream);
            return;
        case TileSpec::h2048_i512_e256:
            down_impl<2048, 512, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, nullptr, ws, facts, paths, stream);
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::down: unsupported MoE shape");
            return;
    }
}

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
               const Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
               Stream stream, const Shape& shape) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            down_impl<2304, 1152, 128>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                       conv_hist_f32, tree_mask, ws, facts, paths, stream);
            return;
        case TileSpec::h2048_i512_e256:
            down_impl<2048, 512, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, tree_mask, ws, facts, paths, stream);
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::down_tree: unsupported MoE shape");
            return;
    }
}

}  // namespace seppia::kernels::moe
