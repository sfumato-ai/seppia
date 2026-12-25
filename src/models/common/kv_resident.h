#pragma once

#include "core/arena.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/kv_resident.h"
#include "models/common/kv_resident_host.h"
#include "nn/ctx.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace seppia::model {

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
static_assert(!std::is_polymorphic_v<KvResidentPackView>);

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
static_assert(!std::is_polymorphic_v<KvResidentStageTarget>);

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
static_assert(!std::is_polymorphic_v<KvResidentPrefillSlice>);

struct KvResidentStats {
    bool is_active = false;
    int resident_pages = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    double hit_pct = 0.0;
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

    void prefill_stage_and_d2h(int layer, int first_page, int num_pages, bool preserve_first_page,
                               const int32_t* block_table_dev,
                               std::span<const int32_t> host_slot_pages, void* vram_k, void* vram_v,
                               void* vram_aux, Stream compute_stream,
                               const std::function<void(const KvResidentStageTarget&)>& pack_fn);

    void prefill_pack_and_d2h(int layer, kv::Format fmt, const kernels::attn::GqaShape& shape,
                              const void* k, const void* v, int tokens, int pos0,
                              const int32_t* block_table_dev,
                              std::span<const int32_t> host_slot_pages, void* vram_k, void* vram_v,
                              void* vram_aux, Stream compute_stream);

    void measure_prefill_stage(int layer, nn::Ctx& c) const;
    void run_prefill_staged(int layer, int pos0, int num_rows, int kv_len,
                            const int32_t* block_table_dev, int max_pages,
                            const int32_t* selected_blocks, int top_blocks, int budget_tokens,
                            void* vram_k, void* vram_v, void* vram_aux, nn::Ctx& c,
                            const std::function<void(const KvResidentPrefillSlice&)>& attn_fn,
                            bool allow_transient_stage = true);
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

    bool active_ = false;
    int device_ = -1;
    int max_pages_ = 0;
    int resident_pages_ = 0;
    int page_tokens_ = kernels::attn::k_kv_resident_page_tokens;
    int sparse_block_tokens_ = 4;
    int prefill_stage_pages_ = 0;
    std::size_t headroom_bytes_ = 0;
    Stream bound_compute_stream_ = nullptr;
    std::mutex ensure_mu_;

    std::vector<std::variant<cuda::MappedHost, cuda::PinnedHost>> slabs_;
    KvResidentMirrorCore mirror_{};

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

}  // namespace seppia::model

namespace seppia::models::detail {

using KvSlabStorage = std::variant<cuda::MappedHost, cuda::PinnedHost>;
using WslPinSlabFn =
    std::function<std::optional<cuda::PinnedHost>(std::size_t, std::size_t, std::string*)>;

std::optional<cuda::PinnedHost> default_try_pin_silent(std::size_t bytes,
                                                       std::size_t headroom_bytes,
                                                       std::string* error_out);

model::KvResidentSlab alloc_wsl_kv_slab(std::size_t bytes, std::size_t headroom_bytes,
                                        std::vector<KvSlabStorage>& slabs,
                                        WslPinSlabFn pin_fn = default_try_pin_silent);

}  // namespace seppia::models::detail
