#include "kernels/attn/gqa_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, Tag::k_is_seal ? 1 : 2)
gqa_prefill_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                   int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
                   const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                   const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                   const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads,
                   int kv_heads, int pos0, int kv_len, const int32_t* __restrict__ selected_blocks,
                   int top_blocks, int compress_ratio, int budget_tokens, float scale_log2e,
                   uint16_t* __restrict__ out) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int qi = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int q_local = static_cast<int>(blockIdx.z) * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);

    if constexpr (Tag::k_is_seal) {
        fill_seal_lut<1>(s_lut, tid, k_gqa_nt);
        __syncthreads();
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const std::size_t q_off =
            (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && kv_end > budget_tokens);
    const int n_pool_blocks = is_sparse ? (kv_end / compress_ratio) : 0;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = is_sparse ? (kv_end - tail_start) : 0;
    const int sel_tokens = is_sparse ? (top_blocks * compress_ratio) : 0;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : kv_end;

    for (int base = 0; base < total_slots; base += k_gqa_tile) {
        const int n_tile = (total_slots - base < k_gqa_tile) ? (total_slots - base) : k_gqa_tile;
        if (warp < n_tile) {
            const int slot = base + warp;
            int tok = slot;
            if (is_sparse) {
                if (slot < sel_tokens) {
                    const int b_ord = slot / compress_ratio;
                    const int b_rem = slot - b_ord * compress_ratio;
                    const int blk =
                        selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                    tok = blk * compress_ratio + b_rem;
                } else {
                    tok = tail_start + (slot - sel_tokens);
                }
            }
            load_gqa_kv_token<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                   kv_heads, g, tok, boundary, s_lut, lane,
                                   s_k + warp * k_gqa_d, s_v + warp * k_gqa_d);
        }
        __syncthreads();

        if (active_q) {
            gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                            lane, m_max, l_sum, acc0, acc1);
        }
        __syncthreads();
    }

    if (!active_q) return;

    const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr =
        out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
    gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane);
}

template <class Tag>
void run_gqa_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                     float scale_log2e, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
    if constexpr (Tag::k_is_seal) {
        static const bool attr_ok = [] {
            configure_max_smem(gqa_prefill_kernel<Tag>, k_smem);
            return true;
        }();
        (void)attr_ok;
    }

    const int gqa = args.shape.gqa();
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(q_groups));
    gqa_prefill_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
        static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
        args.v_win, args.shape.q_heads, args.shape.kv_heads, args.pos0, kv_len,
        args.selected_blocks, args.top_blocks, args.compress_ratio, args.budget_tokens, scale_log2e,
        static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void gqa_prefill(const GqaPrefill& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_prefill: invalid shape");
    SEPPIA_CHECK(args.pos0 >= 0, "gqa_prefill: negative pos0");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_prefill: null q/out");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_prefill: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_prefill: null kv cache");
    }

    if (args.selected_blocks != nullptr && args.top_blocks > 0) {
        SEPPIA_CHECK(args.compress_ratio > 0 &&
                         args.budget_tokens >= args.top_blocks * args.compress_ratio,
                     "gqa_prefill: invalid sparse QSA parameters");
    }
    const int kv_len = args.kv_len > 0 ? args.kv_len : (args.pos0 + args.tokens);
    SEPPIA_CHECK(kv_len >= args.pos0 + args.tokens, "gqa_prefill: kv_len < pos0 + tokens");

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs = args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    auto s = static_cast<cudaStream_t>(stream);
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs, scale_log2e, s);
    });
}

}  // namespace seppia::kernels::attn
