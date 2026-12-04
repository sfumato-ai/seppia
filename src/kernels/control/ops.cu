#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/control/control.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace seppia::kernels::control {
namespace {

constexpr int k_threads = 256;
constexpr int k_row_vec = k_conv_row_floats / 4;
constexpr int k_hidden_fast = 2304;
constexpr int k_visits_fast = 48;
constexpr int k_sliding_visits_fast = 40;
constexpr int k_conv_vecs = k_visits_fast * k_row_vec;
constexpr int k_ring_vec = (k_kv_dim * 2) / 16;

struct ConvAt {
    int t;
    int v;
    int c;
    int cols;
};

__device__ __forceinline__ ConvAt conv_at(int q) {
    const int v = q / k_row_vec;
    const int c = q % k_row_vec;
    constexpr int k_k4 = k_kv_dim / 4;
    constexpr int k_h4 = k_hidden_fast / 4;
    if (c < k_k4) return {0, v, c, k_k4};
    if (c < 2 * k_k4) return {1, v, c - k_k4, k_k4};
    if (c < 2 * k_k4 + k_h4) return {2, v, c - 2 * k_k4, k_h4};
    return {3, v, c - 2 * k_k4 - k_h4, k_h4};
}

template <class Ptr>
__device__ __forceinline__ Ptr pick4(Ptr const (&p)[4], int t) {
    return t == 0 ? p[0] : (t == 1 ? p[1] : (t == 2 ? p[2] : p[3]));
}

__device__ __forceinline__ float4* conv_row(float* const (&conv)[4], const ConvAt& a, int row) {
    return reinterpret_cast<float4*>(pick4(conv, a.t)) +
           (static_cast<std::size_t>(a.v) * 3 + row) * a.cols + a.c;
}

__device__ __forceinline__ uint4* ring_row(uint16_t* ring, int r, int slot) {
    return reinterpret_cast<uint4*>(
        ring + (static_cast<std::size_t>(r) * k_sliding_window + slot) * k_kv_dim);
}

template <bool Save>
__device__ __forceinline__ void copy_ring_slot(int j, int slot, StatePtrs st, StepUndo undo) {
    if (j < k_sliding_visits_fast * 2 * k_ring_vec) {
        const int r = j / (2 * k_ring_vec);
        const int k = j % (2 * k_ring_vec);
        const bool is_k = k < k_ring_vec;
        const int col = is_k ? k : (k - k_ring_vec);
        uint4* ring_p = ring_row(is_k ? st.k_ring : st.v_ring, r, slot) + col;
        uint4* undo_p = reinterpret_cast<uint4*>(is_k ? undo.k : undo.v) + r * k_ring_vec + col;
        if constexpr (Save) *undo_p = *ring_p;
        else *ring_p = *undo_p;
        return;
    }
    j -= k_sliding_visits_fast * 2 * k_ring_vec;
    if (j < k_sliding_visits_fast) {
        int64_t& rp = st.ring_pos[static_cast<std::size_t>(j) * k_sliding_window + slot];
        if constexpr (Save) undo.pos[j] = rp;
        else rp = undo.pos[j];
    }
}

template <bool Save>
__device__ __forceinline__ void copy_verify_ring(int j, int p, int commit, int m, StatePtrs st,
                                                 VerifyBackup bk) {
    const int per_ring = m * 2 * k_ring_vec;
    if (j < k_sliding_visits_fast * per_ring) {
        const int r = j / per_ring;
        const int k = j % per_ring;
        const int row = k / (2 * k_ring_vec);
        if constexpr (!Save) {
            if (row < commit) return;
        }
        const int c = k % (2 * k_ring_vec);
        const int slot = (p + row) % k_sliding_window;
        const std::size_t b = (static_cast<std::size_t>(r) * k_max_decode_rows + row) * k_ring_vec;
        const bool is_k = c < k_ring_vec;
        const int col = is_k ? c : (c - k_ring_vec);
        uint4* ring_p = ring_row(is_k ? st.k_ring : st.v_ring, r, slot) + col;
        uint4* bk_p = reinterpret_cast<uint4*>(is_k ? bk.k : bk.v) + b + col;
        if constexpr (Save) *bk_p = *ring_p;
        else *ring_p = *bk_p;
        return;
    }
    j -= k_sliding_visits_fast * per_ring;
    if (j < k_sliding_visits_fast * m) {
        const int r = j / m;
        const int row = j % m;
        if constexpr (!Save) {
            if (row < commit) return;
        }
        int64_t& rp =
            st.ring_pos[static_cast<std::size_t>(r) * k_sliding_window + (p + row) % k_sliding_window];
        int64_t& bp = bk.pos[r * k_max_decode_rows + row];
        if constexpr (Save) bp = rp;
        else rp = bp;
    }
}

unsigned blocks_for(int64_t items) noexcept {
    return static_cast<unsigned>((items + k_threads - 1) / k_threads);
}

struct StepInputs {
    int64_t tokens[k_max_decode_rows];
    int64_t pos;
    int m;
};

struct HistPtrs {
    const float* p[4];
};

__global__ void set_step_inputs_kernel(StepInputs in, int64_t* __restrict__ token,
                                       int64_t* __restrict__ pos) {
    const int i = threadIdx.x;
    if (i < in.m) {
        int64_t v = 0;
#pragma unroll
        for (int k = 0; k < k_max_decode_rows; ++k) {
            if (k == i) v = in.tokens[k];
        }
        token[i] = v;
    }
    if (i == 0) *pos = in.pos;
}

__global__ void __launch_bounds__(k_threads)
chain_advance_kernel(const int32_t* __restrict__ sampled, int64_t* __restrict__ token,
                     int64_t* __restrict__ pos, int position, volatile int32_t* host_token,
                     StatePtrs st, StepUndo undo) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i == 0) {
        const int32_t t = *sampled;
        *token = static_cast<int64_t>(t);
        *pos = static_cast<int64_t>(position);
        if (host_token != nullptr) *host_token = t;
    }
    if (i < k_conv_vecs) {
        reinterpret_cast<float4*>(undo.conv)[i] = *conv_row(st.conv, conv_at(i), 0);
        return;
    }
    copy_ring_slot<true>(i - k_conv_vecs, position % k_sliding_window, st, undo);
}

__global__ void __launch_bounds__(k_threads)
chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i < k_conv_vecs) {
        const ConvAt a = conv_at(i);
        float4* r0 = conv_row(st.conv, a, 0);
        float4* r1 = conv_row(st.conv, a, 1);
        float4* r2 = conv_row(st.conv, a, 2);
        const float4 x0 = *r0;
        const float4 x1 = *r1;
        *r2 = x1;
        *r1 = x0;
        *r0 = reinterpret_cast<const float4*>(undo.conv)[i];
        return;
    }
    copy_ring_slot<false>(i - k_conv_vecs, position % k_sliding_window, st, undo);
}

__global__ void __launch_bounds__(k_threads)
verify_save_kernel(StatePtrs st, VerifyBackup bk, const int64_t* __restrict__ pos_dev, int pos_host,
                   int m) {
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i < 2 * k_conv_vecs) {
        const int row = 1 + i / k_conv_vecs;
        const ConvAt a = conv_at(i % k_conv_vecs);
        *conv_row(bk.conv, a, row) = *conv_row(st.conv, a, row);
        return;
    }
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    copy_verify_ring<true>(i - 2 * k_conv_vecs, p, 0, m, st, bk);
}

__global__ void __launch_bounds__(k_threads)
verify_rollback_kernel(StatePtrs st, VerifyBackup bk, HistPtrs hist,
                       const int64_t* __restrict__ pos_dev, int pos_host,
                       const int32_t* __restrict__ accepted_dev, int commit_host, int m) {
    const int commit = accepted_dev != nullptr ? (*accepted_dev + 1) : commit_host;
    if (commit >= m) return;
    const int i = blockIdx.x * k_threads + threadIdx.x;
    if (i < 3 * k_conv_vecs) {
        const int j = i / k_conv_vecs;
        const int src = commit + j;
        const ConvAt a = conv_at(i % k_conv_vecs);
        const float4 x =
            src < 3
                ? *conv_row(bk.conv, a, src)
                : reinterpret_cast<const float4*>(
                      pick4(hist.p, a.t))[(static_cast<std::size_t>(a.v) * m + src - 3) * a.cols + a.c];
        *conv_row(st.conv, a, j) = x;
        return;
    }
    const int p = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos_host;
    copy_verify_ring<false>(i - 3 * k_conv_vecs, p, commit, m, st, bk);
}

__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
    unsigned idx = static_cast<unsigned>(widths.n);
#pragma unroll
    for (int k = 0; k < k_max_verify_widths; ++k) {
        if (k < widths.n && widths.w[k] == m && idx == static_cast<unsigned>(widths.n)) {
            idx = static_cast<unsigned>(k);
        }
    }
    return idx;
}

__global__ void verify_select_kernel(const float* __restrict__ conf,
                                     const int32_t* __restrict__ drafts,
                                     const int32_t* __restrict__ count_dev, int max_drafts,
                                     float threshold, Widths widths, int64_t* __restrict__ token,
                                     int32_t* __restrict__ m_out, ConditionalHandle handle) {
    const int avail = count_dev != nullptr ? min(max(*count_dev, 0), max_drafts) : max_drafts;
    const int i = threadIdx.x;
    if (i < max_drafts) token[1 + i] = i < avail ? static_cast<int64_t>(drafts[i]) : 0;
    if (i == 0) {
        int lead = 0;
        if (conf != nullptr) {
            while (lead < avail && conf[lead] > threshold) ++lead;
        } else {
            lead = avail;
        }
        int m = widths.w[0];
#pragma unroll
        for (int k = 0; k < k_max_verify_widths; ++k) {
            if (k == widths.n - 1) m = widths.w[k];
        }
#pragma unroll
        for (int k = k_max_verify_widths - 1; k >= 0; --k) {
            if (k < widths.n && widths.w[k] >= lead + 1) m = widths.w[k];
        }
        *m_out = m;
#if CUDART_VERSION >= 12080
        static_assert(sizeof(ConditionalHandle) == sizeof(cudaGraphConditionalHandle));
        if (handle != 0) {
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle),
                                    width_index(widths, m));
        }
#else
        (void)handle;
#endif
    }
}

#if CUDART_VERSION >= 12080
__global__ void width_select_kernel(const int32_t* __restrict__ m, Widths widths,
                                    cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, width_index(widths, *m));
}
#endif

__global__ void verify_publish_kernel(const int32_t* __restrict__ m,
                                      const int32_t* __restrict__ accepted,
                                      const int32_t* __restrict__ next,
                                      const int64_t* __restrict__ token,
                                      volatile VerifyRecord* rec) {
    const int i = threadIdx.x;
    if (i < k_max_draft_tokens) rec->drafts[i] = static_cast<int32_t>(token[1 + i]);
    if (i == 0) {
        rec->m = *m;
        rec->accepted = *accepted;
        if (next != nullptr) rec->next = *next;
    }
}

const StatePtrs& checked_state(const StatePtrs& st) {
    SEPPIA_CHECK(st.geom.is_supported_geom(), "control: unsupported geometry");
    for (float* c : st.conv) SEPPIA_CHECK(c != nullptr, "control: null conv state");
    SEPPIA_CHECK(st.k_ring != nullptr && st.v_ring != nullptr && st.ring_pos != nullptr,
                 "control: null sliding ring");
    return st;
}

const StepUndo& checked_undo(const StepUndo& u) {
    SEPPIA_CHECK(u.conv && u.k && u.v && u.pos, "control: null step undo");
    return u;
}

const VerifyBackup& checked_backup(const VerifyBackup& bk) {
    for (float* c : bk.conv) SEPPIA_CHECK(c != nullptr, "control: null backup conv");
    SEPPIA_CHECK(bk.k && bk.v && bk.pos, "control: null backup ring");
    return bk;
}

}  // namespace

void set_step_inputs(const int32_t* tokens_host, int m, int position, int64_t* token_dev,
                     int64_t* pos_dev, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::set_step_inputs: m out of range");
    SEPPIA_CHECK(tokens_host && token_dev && pos_dev, "control::set_step_inputs: null pointer");
    StepInputs in{};
    for (int i = 0; i < m; ++i) in.tokens[i] = static_cast<int64_t>(tokens_host[i]);
    in.pos = static_cast<int64_t>(position);
    in.m = m;
    set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, token_dev, pos_dev);
    CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const int32_t* sampled_dev, int64_t* token_dev, int64_t* pos_dev, int position,
                   int32_t* host_token_mapped, const StatePtrs& state, const StepUndo& undo,
                   Stream stream) {
    SEPPIA_CHECK(sampled_dev && token_dev && pos_dev, "control::chain_advance: null pointer");
    const int64_t items = k_conv_vecs + k_sliding_visits_fast * (2 * k_ring_vec + 1);
    chain_advance_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        sampled_dev, token_dev, pos_dev, position, host_token_mapped, checked_state(state),
        checked_undo(undo));
    CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& state, const StepUndo& undo, int position, Stream stream) {
    const int64_t items = k_conv_vecs + k_sliding_visits_fast * (2 * k_ring_vec + 1);
    chain_undo_kernel<<<blocks_for(items), k_threads, 0, stream>>>(checked_state(state),
                                                                   checked_undo(undo), position);
    CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& state, const VerifyBackup& backup, const int64_t* pos_dev,
                 int pos_host, int m, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::verify_save: m out of range");
    const int64_t items =
        2LL * k_conv_vecs + static_cast<int64_t>(k_sliding_visits_fast) * m * (2 * k_ring_vec + 1);
    verify_save_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        checked_state(state), checked_backup(backup), pos_dev, pos_host, m);
    CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& state, const VerifyBackup& backup,
                     const float* const hist[4], const int64_t* pos_dev, int pos_host,
                     const int32_t* accepted_dev, int commit_host, int m, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_rows, "control::verify_rollback: m out of range");
    SEPPIA_CHECK(accepted_dev != nullptr || (commit_host >= 1 && commit_host <= m),
                 "control::verify_rollback: commit out of range");
    for (int i = 0; i < 4; ++i) SEPPIA_CHECK(hist[i] != nullptr, "control::verify_rollback: null hist");
    const int64_t items =
        3LL * k_conv_vecs + static_cast<int64_t>(k_sliding_visits_fast) * m * (2 * k_ring_vec + 1);
    const HistPtrs h{{hist[0], hist[1], hist[2], hist[3]}};
    verify_rollback_kernel<<<blocks_for(items), k_threads, 0, stream>>>(
        checked_state(state), checked_backup(backup), h, pos_dev, pos_host, accepted_dev,
        commit_host, m);
    CUDA_CHECK(cudaGetLastError());
}

void verify_select(const float* conf_dev, const int32_t* drafts_dev, const int32_t* count_dev,
                   int max_draft_tokens, float threshold, const Widths& widths, int64_t* token_dev,
                   int32_t* m_out_dev, ConditionalHandle handle, Stream stream) {
    SEPPIA_CHECK(widths.n >= 1 && widths.n <= k_max_verify_widths,
                 "control::verify_select: 1 to 4 widths required");
    SEPPIA_CHECK(max_draft_tokens >= 1 && max_draft_tokens <= k_max_draft_tokens,
                 "control::verify_select: max_draft_tokens out of range");
    SEPPIA_CHECK(drafts_dev && token_dev && m_out_dev, "control::verify_select: null pointer");
#if CUDART_VERSION < 12080
    if (handle != 0) {
        throw std::runtime_error("control::verify_select: CUDA 12.8+ required for conditional handle");
    }
#endif
    verify_select_kernel<<<1, 32, 0, stream>>>(conf_dev, drafts_dev, count_dev, max_draft_tokens,
                                               threshold, widths, token_dev, m_out_dev, handle);
    CUDA_CHECK(cudaGetLastError());
}

void width_select(const int32_t* m_dev, const Widths& widths, ConditionalHandle handle,
                  Stream stream) {
    SEPPIA_CHECK(widths.n >= 1 && widths.n <= k_max_verify_widths,
                 "control::width_select: 1 to 4 widths required");
    SEPPIA_CHECK(m_dev && handle != 0, "control::width_select: null argument");
#if CUDART_VERSION >= 12080
    width_select_kernel<<<1, 1, 0, stream>>>(m_dev, widths,
                                             static_cast<cudaGraphConditionalHandle>(handle));
    CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("control::width_select: CUDA 12.8+ required for conditional handle");
#endif
}

void verify_publish(const int32_t* m_dev, const int32_t* accepted_dev, const int32_t* next_dev,
                    const int64_t* token_dev, VerifyRecord* rec_mapped, Stream stream) {
    SEPPIA_CHECK(m_dev && accepted_dev && token_dev && rec_mapped,
                 "control::verify_publish: null pointer");
    verify_publish_kernel<<<1, 32, 0, stream>>>(m_dev, accepted_dev, next_dev, token_dev,
                                                rec_mapped);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::control
