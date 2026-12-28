#pragma once

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/kv_resident.h"
#include "models/common/kv_slabs.h"
#include "nn/ctx.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace seppia::models {

struct KvResidentConfig {
    int num_layers = 0;
    int max_pages = 0;
    int resident_pages = 0;
    int initial_pages = 0;
    int max_active_slots = 1;
    int page_tokens = kernels::attn::k_kv_resident_page_tokens;
    int sparse_block_tokens = 4;
    int max_selected_blocks_per_row = 512;
    int max_step_rows = 16;
    int prefill_stage_pages = 128;
    std::span<const KvResidentPlaneSpec> planes{};
    std::size_t headroom_bytes = 0;
};

struct KvResidentPackView {
    const int32_t* res_table = nullptr;
    int res_table_pages = 0;
    const uint64_t* host_chunks = nullptr;
    int host_slab_pages = k_kv_resident_slab_pages;
    std::size_t host_k_slab_offset_bytes = 0;
    std::size_t host_v_slab_offset_bytes = 0;
    std::size_t host_aux_slab_offset_bytes = 0;
    int64_t host_k_page_stride_bytes = 0;
    int64_t host_v_page_stride_bytes = 0;
    int64_t host_aux_page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentPackView>);

struct KvResidentStageTarget {
    void* k = nullptr;
    void* v = nullptr;
    void* aux = nullptr;
    const int32_t* identity_block_table = nullptr;
    int capacity_pages = 0;
    int page_tokens = kernels::attn::k_kv_resident_page_tokens;
    int sparse_block_tokens = 1;
};
static_assert(std::is_trivially_copyable_v<KvResidentStageTarget>);

struct KvResidentPrefillSlice {
    int row_offset = 0;
    int num_rows = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    const int32_t* res_table = nullptr;
    int res_table_pages = 0;
    bool is_linear_staged = false;
    bool is_dense_prefix = false;
};
static_assert(std::is_trivially_copyable_v<KvResidentPrefillSlice>);

struct KvSlabEntry {
    std::variant<cuda::MappedHost, cuda::PinnedHost> storage;
    std::byte* host_ptr = nullptr;
    std::uint64_t device_addr = 0;
    std::size_t bytes = 0;
};

class KvResident {
  public:
    static constexpr std::size_t k_transient_prefill_stage_budget_bytes = std::size_t{64} << 20;

    KvResident() = default;
    ~KvResident() noexcept;

    KvResident(const KvResident&) = delete;
    KvResident& operator=(const KvResident&) = delete;
    KvResident(KvResident&&) = delete;
    KvResident& operator=(KvResident&&) = delete;

    void init(const KvResidentConfig& cfg, Stream compute_stream);
    void release() noexcept;

    bool is_active() const noexcept { return active_; }
    bool uses_pinned_slabs() const noexcept;
    [[maybe_unused]] int slab_count() const noexcept;
    int max_pages() const noexcept { return max_pages_; }
    int page_tokens() const noexcept { return page_tokens_; }
    int layer_sparse_block_tokens(int layer) const;
    const int32_t* res_table(int layer) const;
    KvResidentPackView pack_view(int layer) const;

    int ensure_pages(int target_pages, Stream compute_stream);
    void reset_maps(Stream compute_stream);
    void invalidate_pages(std::span<const int32_t> hpids, Stream compute_stream);

    void wait_d2h_on_compute(Stream compute_stream);
    void drain_d2h_host();

    void fill_pack_fields(int layer, kernels::attn::GqaPackKvPaged& pk) const;
    void fill_pack_fields(int layer, kernels::attn::GqaPackKvSlots& pk) const;

    void resolve_and_copy(int layer, const kernels::SlotInput* slots_dev, int bucket_slots,
                          const int32_t* block_tables, int max_pages_per_slot,
                          const int32_t* selected_blocks, int top_blocks, bool read_only_verify,
                          void* vram_k, void* vram_v, void* vram_aux, Stream compute_stream);

    void resolve_and_copy_solo(int layer, int pos0, int tokens, const int32_t* block_table,
                               int max_pages, const int32_t* selected_blocks, int top_blocks,
                               bool read_only_verify, void* vram_k, void* vram_v, void* vram_aux,
                               Stream compute_stream);

    template <class PackFn>
    void prefill_stage_and_d2h(int layer, int first_page, int num_pages, bool preserve_first_page,
                               const int32_t* block_table_dev,
                               std::span<const int32_t> host_slot_pages, void* vram_k, void* vram_v,
                               void* vram_aux, Stream compute_stream, PackFn&& pack_fn) {
        int buf_idx = 0;
        const KvResidentStageTarget target =
            start_prefill_stage(layer, first_page, num_pages, preserve_first_page, block_table_dev,
                                host_slot_pages, vram_k, vram_v, vram_aux, compute_stream, buf_idx);
        pack_fn(target);
        commit_prefill_stage(layer, first_page, num_pages, block_table_dev, host_slot_pages,
                             compute_stream, buf_idx);
    }

    void prefill_pack_and_d2h(int layer, kv::Format fmt, const kernels::attn::GqaShape& shape,
                              const void* k, const void* v, int tokens, int pos0,
                              const int32_t* block_table_dev,
                              std::span<const int32_t> host_slot_pages, void* vram_k, void* vram_v,
                              void* vram_aux, Stream compute_stream);

    void measure_prefill_stage(int layer, nn::Ctx& c) const;

    template <class AttnFn>
    void run_prefill_staged(int layer, int pos0, int num_rows, int kv_len,
                            const int32_t* block_table_dev, int max_pages,
                            const int32_t* selected_blocks, int top_blocks, int budget_tokens,
                            void* vram_k, void* vram_v, void* vram_aux, nn::Ctx& c,
                            AttnFn&& attn_fn, bool allow_transient_stage = true) {
        SEPPIA_CHECK(active_ && block_table_dev != nullptr && num_rows > 0,
                     "kv_resident::run_prefill_staged: invalid args");
        const int pt = page_tokens_;
        const int seq_pages = math::ceil_div(kv_len, pt);
        const int stage_cap =
            allow_transient_stage
                ? transient_stage_cap_pages(layer, k_transient_prefill_stage_budget_bytes)
                : 0;
        if (seq_pages > 0 && seq_pages <= stage_cap) {
            auto stg_sc = c.scope();
            auto stg_ws = c.alloc_ws(transient_stage_bytes(layer, seq_pages));
            const StageView sv = stage_prefill_into_scratch(layer, block_table_dev, seq_pages,
                                                            vram_k, vram_v, vram_aux, stg_ws.data,
                                                            stg_ws.bytes, c.stream);
            attn_fn(KvResidentPrefillSlice{
                .row_offset = 0,
                .num_rows = num_rows,
                .k_cache = sv.k,
                .v_cache = sv.v,
                .aux_cache = sv.aux,
                .res_table = nullptr,
                .res_table_pages = 0,
                .is_linear_staged = true,
                .is_dense_prefix = false,
            });
            return;
        }

        const bool use_sparse = (selected_blocks != nullptr && top_blocks > 0);
        const int sbt = layer_sparse_block_tokens(layer);
        const int dense_limit = use_sparse ? std::max(budget_tokens, top_blocks * sbt) : 0;
        const int dense_prefix =
            use_sparse ? std::clamp(dense_limit - pos0, 0, num_rows) : num_rows;
        if (dense_prefix > 0) {
            const int dense_kv_len = pos0 + dense_prefix;
            const int dense_pages = math::ceil_div(dense_kv_len, pt);
            if (dense_pages <= prefill_stage_pages_) {
                const StageView sv = stage_prefill_dense(layer, block_table_dev, dense_pages,
                                                         vram_k, vram_v, vram_aux, c.stream);
                attn_fn(KvResidentPrefillSlice{
                    .row_offset = 0,
                    .num_rows = dense_prefix,
                    .k_cache = sv.k,
                    .v_cache = sv.v,
                    .aux_cache = sv.aux,
                    .res_table = nullptr,
                    .res_table_pages = 0,
                    .is_linear_staged = true,
                    .is_dense_prefix = true,
                });
            } else {
                resolve_and_copy_solo(layer, pos0, dense_prefix, block_table_dev, max_pages,
                                      nullptr, 0, false, vram_k, vram_v, vram_aux, c.stream);
                attn_fn(KvResidentPrefillSlice{
                    .row_offset = 0,
                    .num_rows = dense_prefix,
                    .k_cache = vram_k,
                    .v_cache = vram_v,
                    .aux_cache = vram_aux,
                    .res_table = res_table(layer),
                    .res_table_pages = max_pages_,
                    .is_linear_staged = false,
                    .is_dense_prefix = true,
                });
            }
        }

        if (dense_prefix < num_rows) {
            const int max_plan = kernels::attn::k_kv_resident_max_plan_spans;
            for (int base = dense_prefix; base < num_rows; base += max_plan) {
                const int slice_rows = std::min(max_plan, num_rows - base);
                const int32_t* const slice_sel =
                    selected_blocks +
                    static_cast<std::size_t>(base) * static_cast<std::size_t>(top_blocks);
                const std::span<const int32_t> span_ends = plan_sparse_prefill_spans(
                    layer, pos0 + base, slice_rows, slice_sel, top_blocks, max_pages, 8, c.stream);
                int prev_end = 0;
                for (int32_t end_row : span_ends) {
                    const int off = base + prev_end;
                    const int step = end_row - prev_end;
                    prev_end = end_row;
                    if (step <= 0) continue;
                    const int32_t* const sub_sel =
                        selected_blocks +
                        static_cast<std::size_t>(off) * static_cast<std::size_t>(top_blocks);
                    resolve_and_copy_solo(layer, pos0 + off, step, block_table_dev, max_pages,
                                          sub_sel, top_blocks, false, vram_k, vram_v, vram_aux,
                                          c.stream);
                    attn_fn(KvResidentPrefillSlice{
                        .row_offset = off,
                        .num_rows = step,
                        .k_cache = vram_k,
                        .v_cache = vram_v,
                        .aux_cache = vram_aux,
                        .res_table = res_table(layer),
                        .res_table_pages = max_pages_,
                        .is_linear_staged = false,
                        .is_dense_prefix = false,
                    });
                }
            }
        }
    }

    void run_prefill(int layer, const kernels::attn::GqaPrefill& pf, void* vram_k, void* vram_v,
                     void* vram_aux, nn::Ctx& c, bool allow_transient_stage = true);

    void copy_pages(std::span<const int32_t> dst_pages, std::span<const int32_t> src_pages,
                    Stream compute_stream);

    std::size_t host_pages_bytes(std::span<const int32_t> page_ids) const;
    void pack_host_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                         std::size_t len_bytes, std::byte* dst) const;
    void unpack_host_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                           std::size_t len_bytes, const std::byte* src, Stream compute_stream);

    void poll_stats(Stream compute_stream) noexcept;
    KvResidentStats cached_stats() const noexcept;

    void set_fail_slab_index_for_test(int slab_index) noexcept {  // dead-wiring-ok: test-hook
        fail_slab_index_ = slab_index;
    }

  private:
    struct StageView {
        void* k = nullptr;
        void* v = nullptr;
        void* aux = nullptr;
        int capacity_pages = 0;
    };

    static constexpr int k_inv_stage_cap = 2048;
    static constexpr int k_solo_slot_ring = 1024;
    static_assert((k_solo_slot_ring & (k_solo_slot_ring - 1)) == 0);

    int num_layers() const noexcept { return static_cast<int>(maps_.size()); }
    const kernels::attn::KvResidentMap& map(int layer) const;
    int grow_slabs_locked(int target_pages, Stream compute_stream);
    void publish_device_addrs(int start_slab, std::span<const std::uint64_t> addrs, Stream stream);

    KvResidentStageTarget start_prefill_stage(int layer, int first_page, int num_pages,
                                              bool preserve_first_page,
                                              const int32_t* block_table_dev,
                                              std::span<const int32_t> host_slot_pages,
                                              void* vram_k, void* vram_v, void* vram_aux,
                                              Stream compute_stream, int& buf_idx_out);
    void commit_prefill_stage(int layer, int first_page, int num_pages,
                              const int32_t* block_table_dev,
                              std::span<const int32_t> host_slot_pages, Stream compute_stream,
                              int buf_idx);

    template <class PackArgs>
    void fill_pack_fields_impl(int layer, PackArgs& pk) const;

    template <class CopyFn>
    std::size_t visit_host_page_slice(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                      std::size_t len_bytes, CopyFn&& copy_fn) const;

    int transient_stage_cap_pages(int layer, std::size_t budget_bytes) const noexcept;
    std::size_t transient_stage_bytes(int layer, int num_pages) const noexcept;
    StageView stage_prefill_into_scratch(int layer, const int32_t* block_table_dev, int num_pages,
                                         const void* vram_k, const void* vram_v,
                                         const void* vram_aux, void* scratch_ptr,
                                         std::size_t scratch_bytes, Stream compute_stream);
    StageView stage_prefill_dense(int layer, const int32_t* block_table_dev, int num_pages,
                                  const void* vram_k, const void* vram_v, const void* vram_aux,
                                  Stream compute_stream);
    std::span<const int32_t> plan_sparse_prefill_spans(int layer, int pos0, int num_rows,
                                                       const int32_t* selected_blocks,
                                                       int top_blocks, int max_pages, int row_align,
                                                       Stream compute_stream);
    void flush_slab_slice_d2h(int layer, int buf_idx, int stage_start, int count, int first_hpid);
    const KvResidentLayerLayout& layer_layout(int layer) const;
    std::byte* host_plane_ptr(int layer, int hpid, KvPlaneKind kind) const;

    bool active_ = false;
    int device_ = -1;
    int max_pages_ = 0;
    int resident_pages_ = 0;
    int page_tokens_ = kernels::attn::k_kv_resident_page_tokens;
    int sparse_block_tokens_ = 4;
    int prefill_stage_pages_ = 0;
    std::size_t headroom_bytes_ = 0;
    int fail_slab_index_ = -1;

    KvSlabLayout layout_{};
    mutable std::mutex slabs_mu_;
    std::vector<KvSlabEntry> slabs_;

    cuda::PinnedHost d_chunks_stage_;
    cuda::PinnedHost inv_stage_;
    cuda::PinnedHost slot_stage_;
    cuda::PinnedHost stats_stage_;
    cuda::PinnedHost plan_stage_;

    cuda::Arena map_arena_;
    cuda::Arena stage_arena_;
    uint64_t* d_chunks_dev_ = nullptr;
    int32_t* inv_dev_ = nullptr;
    kernels::SlotInput* slot_dev_ = nullptr;
    int32_t* identity_bt_dev_ = nullptr;
    int32_t* plan_dev_ = nullptr;
    std::vector<kernels::attn::KvResidentMap> maps_;

    StageView stage_views_[2]{};

    cuda::OwnedStream copy_stream_;
    cuda::Event stage_ready_ev_[2]{};
    cuda::Event d2h_done_ev_[2]{};
    cuda::Event chunks_h2d_ev_{};
    cuda::Event stats_ev_{};
    cuda::Event plan_ev_{};
    bool d2h_pending_compute_[2]{false, false};
    bool d2h_pending_host_[2]{false, false};
    bool chunks_h2d_pending_ = false;
    bool stats_copy_pending_ = false;
    int stage_buf_idx_ = 0;
    int solo_slot_ring_idx_ = 0;
    std::atomic<uint64_t> cached_hits_{0};
    std::atomic<uint64_t> cached_misses_{0};
    uint64_t last_overflows_ = 0;
};

}  // namespace seppia::models

namespace seppia::models::detail {

using KvSlabStorage = std::variant<cuda::MappedHost, cuda::PinnedHost>;

std::optional<cuda::PinnedHost> default_try_pin_silent(std::size_t bytes,
                                                       std::size_t headroom_bytes,
                                                       std::string* error_out);

template <class PinFn = decltype(&default_try_pin_silent)>
KvSlabEntry alloc_wsl_kv_slab(std::size_t bytes, std::size_t headroom_bytes,
                              PinFn&& pin_fn = default_try_pin_silent) {
    std::string pin_err;
    auto pinned = pin_fn(bytes, headroom_bytes, &pin_err);
    if (pinned.has_value() && pinned->is_pinned() && pinned->device_ptr() != nullptr) {
        std::byte* const hptr = pinned->data();
        const auto daddr = reinterpret_cast<std::uint64_t>(pinned->device_ptr());
        const std::size_t sz = pinned->bytes();
        return KvSlabEntry{
            .storage = std::move(*pinned),
            .host_ptr = hptr,
            .device_addr = daddr,
            .bytes = sz,
        };
    }
    pinned.reset();
    cuda::MappedHost host(bytes, headroom_bytes);
    std::byte* const hptr = static_cast<std::byte*>(host.data());
    const auto daddr = reinterpret_cast<std::uint64_t>(host.device_ptr());
    const std::size_t sz = host.bytes();
    perf::state().note("kv_resident_wsl_mapped_fallback",
                       "kv_resident: WSL2 try_pin unavailable; fell back to MappedHost");
    return KvSlabEntry{
        .storage = std::move(host),
        .host_ptr = hptr,
        .device_addr = daddr,
        .bytes = sz,
    };
}

}  // namespace seppia::models::detail
