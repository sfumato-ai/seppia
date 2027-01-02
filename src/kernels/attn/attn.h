#pragma once

#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace seppia::kernels::attn {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_splits = 32;
inline constexpr int k_hq = 24;
inline constexpr int k_hkv = 8;
inline constexpr int k_d = 128;
inline constexpr int k_gqa = k_hq / k_hkv;
inline constexpr int k_pstr = k_d + 4;
inline constexpr int k_decode_paged_max_splits = 64;
inline constexpr int k_decode_paged_min_pages_per_split = 4;
inline constexpr std::size_t k_decode_paged_max_scratch_bytes = 16u * 1024u * 1024u;
inline constexpr int k_window = 1024;
inline constexpr int k_rel_dim = 16;
inline constexpr int k_rel_extent = 1024;
inline constexpr int k_proj_cols_sliding = 8600;
inline constexpr int k_proj_cols_full = 8664;
inline constexpr int k_prefill_key_tile = 64;
inline constexpr int k_prefill_max_tiles = 64;
inline constexpr int k_prefill_block_rows = 128;

struct Shape {
    int q_heads = 24;
    int kv_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int hidden = 2304;
    int num_visits = 48;
    int full_visits = 8;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
    constexpr bool is_supported_geom() const noexcept {
        return q_heads == 24 && kv_heads == 8 && head_dim == 128 && d_rel == 16 &&
               rel_extent == 1024 && hidden == 2304 && num_visits == 48 && full_visits == 8;
    }

    static constexpr Shape from(const ModelConfig& cfg) noexcept {
        return Shape{
            .q_heads = cfg.q_heads,
            .kv_heads = cfg.kv_heads,
            .head_dim = cfg.head_dim,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .hidden = cfg.hidden,
            .num_visits = cfg.effective_visits(),
            .full_visits = cfg.effective_full_visits(),
        };
    }
};
static_assert(std::is_trivially_copyable_v<Shape>);

enum class DecodePath : uint8_t { none, seal, low_bit, m1_atomic, m1_cluster, tc_atomic, tc_cluster };
enum class PrefillPath : uint8_t { none, seal, low_bit, std_whole, std_sliding_split_1024 };

struct DispatchQuery {
    gpu::Facts facts{};
    gpu::Paths paths{};
    kv::Format format = kv::Format::bf16;
    Shape shape{};
    int tokens = 1;
    int window = 0;
};
static_assert(std::is_trivially_copyable_v<DispatchQuery>);

constexpr inline DecodePath pick_decode_path(const DispatchQuery& q) noexcept {
    if (!kv::is_supported_format(q.format) ||
        (q.window != 0 && q.window != k_window) || q.tokens < 1 || q.tokens > k_max_decode_m ||
        q.shape.q_heads != 24 || q.shape.kv_heads != 8 || q.shape.head_dim != 128 ||
        (q.facts.cc_major > 0 && q.facts.cc_major < 8)) {
        return DecodePath::none;
    }
    const bool full = (q.window == 0);
    if (!full && q.format != kv::Format::bf16) return DecodePath::none;
    if (full && kv::is_sealed(q.format)) return DecodePath::seal;
    if (full && kv::is_low_bit(q.format)) return DecodePath::low_bit;
    const bool use_cluster = (q.paths.attn == gpu::AttnPath::cluster_reduce) && q.facts.has_clusters;
    if (q.tokens == 1) return use_cluster ? DecodePath::m1_cluster : DecodePath::m1_atomic;
    return use_cluster ? DecodePath::tc_cluster : DecodePath::tc_atomic;
}

constexpr inline PrefillPath pick_prefill_path(const DispatchQuery& q) noexcept {
    if (!kv::is_supported_format(q.format) ||
        q.tokens <= 0 || q.window < 0 || q.shape.q_heads != 24 || q.shape.kv_heads != 8 ||
        q.shape.head_dim != 128 || (q.facts.cc_major > 0 && q.facts.cc_major < 8)) {
        return PrefillPath::none;
    }
    if (kv::is_sealed(q.format)) return (q.window == 0) ? PrefillPath::seal : PrefillPath::none;
    if (kv::is_low_bit(q.format)) return (q.window == 0) ? PrefillPath::low_bit : PrefillPath::none;
    if (q.window > 0 && q.paths.sliding_prefill == gpu::SlidingPrefillPath::split_1024_l2 &&
        q.tokens > 1024) {
        return PrefillPath::std_sliding_split_1024;
    }
    return PrefillPath::std_whole;
}

constexpr inline bool supports_decode(const DispatchQuery& q) noexcept {
    return pick_decode_path(q) != DecodePath::none;
}
constexpr inline bool supports_prefill(const DispatchQuery& q) noexcept {
    return pick_prefill_path(q) != PrefillPath::none;
}

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths,
                               int max_m, int max_ctx_tokens, kv::Format format,
                               const Shape& shape = {});

struct Decode {
    const float* proj = nullptr;
    int m = 1;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state = nullptr;
    float* conv_v_state = nullptr;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    kv::Format format = kv::Format::bf16;
    int64_t cache_rows = 0;
    int64_t* kpos = nullptr;
    const int64_t* pos = nullptr;
    int window = 0;
    bool log_scaling = false;
    const uint64_t* tree_mask = nullptr;
    const int8_t* pos_delta = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    Workspace workspace{};
    void* out = nullptr;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<Decode>);

void decode(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct SealStep {
    kv::Format format = kv::Format::seal4;
    const int64_t* pos = nullptr;
    int m = 1;
    int full_visits = 8;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    const void* k_win[kv::k_max_full_visits]{};
    const void* v_win[kv::k_max_full_visits]{};
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<SealStep>);

void seal_step(const SealStep& args, Stream stream);

struct CompactKv {
    kv::Format format = kv::Format::bf16;
    int window = 0;
    int64_t pos0 = 0;
    const int64_t* pos = nullptr;
    int m = 0;
    int path_len = 0;
    uint8_t path[k_max_decode_m]{};
    int num_rings = 1;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    int64_t* kpos = nullptr;
    const void* backup_k = nullptr;
    const void* backup_v = nullptr;
    const int64_t* backup_pos = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CompactKv>);

void compact_kv(const CompactKv& args, Stream stream);

struct CompactConv {
    float* conv[4]{};
    const float* backup[4]{};
    const float* hist[4]{};
    int m = 0;
    int path_len = 0;
    uint8_t path[k_max_decode_m]{};
    Shape shape{};
};

void compact_conv(const CompactConv& args, Stream stream);

struct PackKv {
    kv::Format format = kv::Format::int8;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    Shape shape{};
};

void pack_kv(const PackKv& args, Stream stream);

void pack_kv(const kv::CacheView& cache, int full_visit_idx, const void* k_bf16,
             const void* v_bf16, int tokens, int64_t pos0, Stream stream);

struct Prefill {
    const void* q = nullptr;
    const void* k = nullptr;
    const void* v = nullptr;
    const void* aux = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    const float* rel_proj = nullptr;
    kv::Format format = kv::Format::bf16;
    const int* kpos = nullptr;
    const void* bounds = nullptr;
    int kv_len = 0;
    int tokens = 0;
    int pos0 = 0;
    int window = 0;
    const void* rel = nullptr;
    const void* proj = nullptr;
    int proj_ld = 0;
    void* out = nullptr;
    Shape shape{};
};

void prefill(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct Prep {
    const void* proj = nullptr;
    int proj_ld = 0;
    int tokens = 0;
    int pos0 = 0;
    bool full = false;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    const float* conv_k_state = nullptr;
    const float* conv_v_state = nullptr;
    void* q_out = nullptr;
    void* rel_out = nullptr;
    void* k_out = nullptr;
    void* v_out = nullptr;
    bool out_fp8 = false;
    Shape shape{};
};

void prep(const Prep& args, Stream stream);

void rel_logits(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                Stream stream);

void ring_gather(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                 int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                 int kpos_rows, Stream stream);

void ring_update(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                 void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream);

void key_tile_bounds(const int* kpos, int kv_len, void* bounds_int4, Stream stream);

struct DecodePagedScratchSpec {
    std::size_t partials_offset_bytes = 0;
    std::size_t kv_cur_offset_bytes = 0;
    std::size_t total_bytes = 0;
};

constexpr DecodePagedScratchSpec decode_paged_scratch_spec(
    int max_rows, int splits, const Shape& shape = {}) noexcept {
    if (splits <= 1 || max_rows <= 0 || shape.q_heads <= 0 || shape.kv_heads <= 0 ||
        shape.head_dim <= 0) {
        return {};
    }
    const auto rows = static_cast<std::size_t>(max_rows);
    const auto hq = static_cast<std::size_t>(shape.q_heads);
    const auto hkv = static_cast<std::size_t>(shape.kv_heads);
    const auto sp = static_cast<std::size_t>(splits);
    const auto d = static_cast<std::size_t>(shape.head_dim);
    const auto pstr = d + 4u;
    const std::size_t partials_bytes =
        math::align_up(rows * hq * sp * pstr * sizeof(float), std::size_t{256});
    const std::size_t kv_stage_bytes =
        math::align_up(rows * hkv * 2u * d * sizeof(uint16_t), std::size_t{256});
    return {0u, partials_bytes, partials_bytes + kv_stage_bytes};
}

constexpr std::size_t decode_paged_scratch_bytes(int max_rows, int splits,
                                                 const Shape& shape = {}) noexcept {
    return decode_paged_scratch_spec(max_rows, splits, shape).total_bytes;
}

constexpr int plan_decode_paged_splits(int bucket_slots, int max_rows, int sms, int window,
                                       const Shape& shape = {}) noexcept {
    if (window != 0 || bucket_slots <= 0 || max_rows <= 0 || shape.q_heads <= 0 ||
        shape.kv_heads <= 0 || shape.head_dim <= 0) {
        return 1;
    }
    const int eff_sms = sms > 0 ? sms : 64;
    const int target_ctas = eff_sms * 2;
    const int base_ctas = bucket_slots * shape.kv_heads;
    const int want =
        std::clamp(math::ceil_div(target_ctas, base_ctas), 1, k_decode_paged_max_splits);

    const auto rows = static_cast<std::size_t>(max_rows);
    const std::size_t kv_stage_bytes = math::align_up(
        rows * static_cast<std::size_t>(shape.kv_heads) * 2u *
            static_cast<std::size_t>(shape.head_dim) * sizeof(uint16_t),
        std::size_t{256});
    const std::size_t per_split_bytes =
        rows * static_cast<std::size_t>(shape.q_heads) *
        static_cast<std::size_t>(shape.head_dim + 4) * sizeof(float);
    if (kv_stage_bytes >= k_decode_paged_max_scratch_bytes || per_split_bytes == 0u) return 1;
    const std::size_t partials_budget =
        ((k_decode_paged_max_scratch_bytes - kv_stage_bytes) / 256u) * 256u;
    const std::size_t max_fit = partials_budget / per_split_bytes;
    const int capped = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(want), max_fit));
    return capped >= 1 ? capped : 1;
}

constexpr std::size_t decode_paged_scratch_bytes_for(int bucket_slots, int max_rows, int sms,
                                                     int window,
                                                     const Shape& shape = {}) noexcept {
    const int splits = plan_decode_paged_splits(bucket_slots, max_rows, sms, window, shape);
    return decode_paged_scratch_bytes(max_rows, splits, shape);
}

struct DecodePagedMeasurePair {
    int bucket_slots = 1;
    int rows = 1;
    bool is_spec = false;
};

inline std::vector<DecodePagedMeasurePair> plan_decode_paged_measure_pairs(
    int max_slots, int max_rows, int sms, int fused_decode_m = k_max_decode_m,
    const Shape& shape = {}) {
    std::vector<DecodePagedMeasurePair> out;
    if (max_slots <= 0 || max_rows <= 0) return out;
    auto push_unique = [&](int b, int r, bool spec) {
        if (b <= 0 || r <= 0 || b > max_slots || r > max_rows || b > r) return;
        for (const auto& cur : out) {
            if (cur.bucket_slots == b && cur.rows == r && cur.is_spec == spec) return;
        }
        out.push_back(DecodePagedMeasurePair{b, r, spec});
    };

    const int max_nonspec = std::min(max_rows, max_slots);
    push_unique(1, 1, false);
    push_unique(max_nonspec, max_nonspec, false);
    if (fused_decode_m > 0) {
        const int fused_b = std::min(max_nonspec, fused_decode_m);
        push_unique(fused_b, fused_b, false);
    }
    for (int b = 1; b < max_nonspec; ++b) {
        if (plan_decode_paged_splits(b, b, sms, 0, shape) !=
            plan_decode_paged_splits(b + 1, b + 1, sms, 0, shape)) {
            push_unique(b, b, false);
        }
    }

    push_unique(1, max_rows, true);
    if (fused_decode_m > 0) {
        push_unique(1, std::min(max_rows, fused_decode_m), true);
    }
    for (int r = 1; r < max_rows; ++r) {
        if (plan_decode_paged_splits(1, r, sms, 0, shape) >
            plan_decode_paged_splits(1, r + 1, sms, 0, shape)) {
            push_unique(1, r, true);
        }
    }
    return out;
}

struct ActiveSplitPlan {
    int eff_splits;
    int page_chunk;
};

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
constexpr ActiveSplitPlan plan_decode_paged_active_splits(int pos0, int splits) noexcept {
    const int n_pages = pos0 > 0 ? (pos0 + 15) / 16 : 0;
    if (splits <= 1 || n_pages <= 0) return {1, n_pages};
    const int want =
        (n_pages + k_decode_paged_min_pages_per_split - 1) / k_decode_paged_min_pages_per_split;
    const int clamped = want < 1 ? 1 : (want > splits ? splits : want);
    const int page_chunk = (n_pages + clamped - 1) / clamped;
    const int eff_splits = (n_pages + page_chunk - 1) / page_chunk;
    return {eff_splits, page_chunk};
}

enum class DecodePagedKernel : uint8_t {
    none,
    sliding_bf16,
    full_bf16,
    full_fp8,
    seal4,
    seal42,
    seal3,
    seal2,
    lb_int8,
};

struct DecodePagedPath {
    DecodePagedKernel kernel = DecodePagedKernel::none;
    int splits = 1;
    bool l2_evict_first = false;
    bool use_pdl = false;
};
static_assert(std::is_trivially_copyable_v<DecodePagedPath>);

constexpr DecodePagedPath pick_decode_paged_path(
    kv::Format fmt, int bucket_slots, int max_rows, int window, bool has_scratch,
    const gpu::Facts& facts, const gpu::Paths& paths, const Shape& shape = {}) noexcept {
    if (!kv::is_supported_format(fmt) || !shape.is_supported_geom() ||
        (facts.cc_major > 0 && facts.cc_major < 8) || window < 0) {
        return {};
    }
    if (window > 0) {
        if (fmt != kv::Format::bf16) return {};
        return DecodePagedPath{
            .kernel = DecodePagedKernel::sliding_bf16,
            .splits = 1,
            .l2_evict_first = false,
            .use_pdl = facts.has_pdl && paths.pdl,
        };
    }
    DecodePagedKernel kernel = DecodePagedKernel::none;
    switch (fmt) {
        case kv::Format::bf16:   kernel = DecodePagedKernel::full_bf16; break;
        case kv::Format::fp8:    kernel = DecodePagedKernel::full_fp8; break;
        case kv::Format::seal4:  kernel = DecodePagedKernel::seal4; break;
        case kv::Format::seal42: kernel = DecodePagedKernel::seal42; break;
        case kv::Format::seal3:  kernel = DecodePagedKernel::seal3; break;
        case kv::Format::seal2:  kernel = DecodePagedKernel::seal2; break;
        case kv::Format::int8:   kernel = DecodePagedKernel::lb_int8; break;
    }
    return DecodePagedPath{
        .kernel = kernel,
        .splits =
            has_scratch ? plan_decode_paged_splits(bucket_slots, max_rows, facts.sms, 0, shape) : 1,
        .l2_evict_first = facts.has_l2_evict_first && paths.l2_evict_first,
        .use_pdl = facts.has_pdl && paths.pdl,
    };
}

constexpr bool supports_decode_paged(  // dead-wiring-ok: public-api
    kv::Format fmt, int bucket_slots, int max_rows, int window, bool has_scratch,
    const gpu::Facts& facts, const gpu::Paths& paths, const Shape& shape = {}) noexcept {
    return pick_decode_paged_path(fmt, bucket_slots, max_rows, window, has_scratch, facts, paths,
                                  shape)
               .kernel != DecodePagedKernel::none;
}

struct DecodePaged {
    const float* proj = nullptr;
    const SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state_base = nullptr;
    float* conv_v_state_base = nullptr;
    int64_t conv_slot_stride_elems = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t ring_slot_stride_bytes = 0;
    void* k_sink_base = nullptr;
    void* v_sink_base = nullptr;
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base = nullptr;
    void* v_win_base = nullptr;
    int64_t win_slot_stride_bytes = 0;
    void* kv_stash = nullptr;
    float* conv_k_stash = nullptr;
    float* conv_v_stash = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    kv::Format format = kv::Format::bf16;
    int64_t* kpos_base = nullptr;
    int window = 0;
    bool log_scaling = false;
    bool read_only_verify = false;
    void* out = nullptr;
    Shape shape{};
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<DecodePaged>);

void decode_paged(const DecodePaged& args, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream);

struct CommitConvKvSlots {
    int num_visits = 48;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const float* conv_k_stash_base = nullptr;
    const float* conv_v_stash_base = nullptr;
    float* conv_k_state_base = nullptr;
    float* conv_v_state_base = nullptr;
    int64_t conv_slot_stride_elems = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitConvKvSlots>);

void commit_conv_kv_slots(const CommitConvKvSlots& args, Stream stream);

struct CommitSlidingSlots {
    int num_rings = 40;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const void* kv_stash_base = nullptr;
    void* k_ring_base = nullptr;
    void* v_ring_base = nullptr;
    int64_t* kpos_base = nullptr;
    int64_t ring_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitSlidingSlots>);

void commit_sliding_slots(const CommitSlidingSlots& args, Stream stream);

struct CommitFullKvSlots {
    kv::Format format = kv::Format::bf16;
    int full_visits = 8;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const void* kv_stash_base = nullptr;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    void* k_sink_base[kv::k_max_full_visits]{};
    void* v_sink_base[kv::k_max_full_visits]{};
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base[kv::k_max_full_visits]{};
    void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitFullKvSlots>);

void commit_full_kv_slots(const CommitFullKvSlots& args, Stream stream);

struct PackKvPaged {
    kv::Format format = kv::Format::int8;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<PackKvPaged>);

void pack_kv_paged(const PackKvPaged& args, Stream stream);

struct SealStepSlots {
    kv::Format format = kv::Format::seal4;
    int full_visits = 8;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    const void* k_win_base[kv::k_max_full_visits]{};
    const void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<SealStepSlots>);

void seal_step_slots(const SealStepSlots& args, Stream stream);

}  // namespace seppia::kernels::attn
