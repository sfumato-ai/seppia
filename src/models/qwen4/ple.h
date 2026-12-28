#pragma once

#include "weights/io/checkpoint.h"
#include "weights/host_table.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

struct PleParams {
    int layer_idx = k_ple_layer;
    int ngram_size = k_ple_ngram_size;
    int heads_per_ngram = k_ple_heads_per_ngram;
    int n_heads = k_ple_n_heads;
    int head_dim = k_ple_head_dim;
    int embed_dim = k_ple_embed_dim;
    int conv_k = k_ple_conv_k;
    int eos_token_id = 248044;
    int image_token_id = 248056;
    std::array<uint64_t, k_max_ple_ngram> multipliers{};
    std::array<uint32_t, k_max_ple_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_ple_heads> head_offsets{};
    uint64_t total_rows = 0;

    static PleParams dimensions(const ModelConfig& cfg);
    static PleParams from_config(const ModelConfig& cfg, uint64_t seed = 42, int ple_index = 0);
    static PleParams from_bundle(const ModelConfig& cfg, const weights::checkpoint::Bundle& bundle);
};

struct PleTableSource {
    std::vector<const weights::checkpoint::TensorInfo*> shards;
    const weights::checkpoint::TensorInfo* scale = nullptr;
    std::size_t bytes = 0;

    static PleTableSource find(const weights::checkpoint::Bundle& bundle, int layer_idx);
    std::optional<uint64_t> rows(int head_dim) const;
};

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows,
                 std::span<const int8_t> tree_parents = {}) noexcept;

std::size_t storage_row_bytes(weights::Storage storage, int cols);

using PleIoMode = weights::HostTableIoMode;
using PleCacheStats = weights::HostTableCacheStats;

PleIoMode select_ple_host_io_mode(
    std::size_t table_bytes, std::optional<std::size_t> avail_ram_bytes = std::nullopt) noexcept;
std::size_t select_ple_cache_bytes(std::size_t table_bytes, std::optional<std::size_t> requested,
                                   std::optional<std::size_t> avail_ram_bytes = std::nullopt);

struct PleStagingSlotState {
    bool host_in_flight = false;
    bool dev_in_use = false;
    bool tree_spec_d2h_pending = false;
    int staged_tree_rows = 0;
    int staged_unique_rows = 0;
    bool staged_deduped = false;
};

class PleStagingRing {
  public:
    static constexpr int k_slots = 2;

    PleStagingRing() noexcept = default;

    void reset() noexcept;
    int active_slot() const noexcept { return active_slot_; }
    int next_slot() const noexcept { return 1 - active_slot_; }
    const PleStagingSlotState& slot(int slot_idx) const noexcept {
        return slots_[static_cast<std::size_t>(slot_idx & 1)];
    }

    int acquire_prefetch_slot() noexcept {
        const int s = prefetch_slot_;
        prefetch_slot_ ^= 1;
        return s;
    }

    void mark_tree_spec_d2h_queued(int slot_idx) noexcept;
    bool has_tree_spec_d2h_pending(int slot_idx) const noexcept;
    void mark_tree_spec_d2h_ready(int slot_idx) noexcept;

    void mark_host_in_flight(int slot_idx) noexcept;
    bool is_host_in_flight(int slot_idx) const noexcept;
    void mark_host_done(int slot_idx) noexcept;

    void mark_dev_in_use(int slot_idx) noexcept;
    bool is_dev_in_use(int slot_idx) const noexcept;
    void mark_dev_consumed(int slot_idx) noexcept;

    void activate_slot(int slot_idx, int tree_rows = 0, int unique_rows = 0,
                       bool deduped = false) noexcept;

    template <class DrainSlotFn>
    void drain_all(DrainSlotFn&& drain_slot) noexcept {
        for (int s = 0; s < k_slots; ++s) {
            auto& slot_state = slots_[static_cast<std::size_t>(s)];
            if (slot_state.tree_spec_d2h_pending || slot_state.host_in_flight ||
                slot_state.dev_in_use) {
                drain_slot(s, slot_state);
            }
            slot_state = {};
        }
        active_slot_ = 0;
        prefetch_slot_ = 0;
    }

  private:
    std::array<PleStagingSlotState, k_slots> slots_{};
    int active_slot_ = 0;
    int prefetch_slot_ = 0;
};

class PleHostTable {
  public:
    PleHostTable() noexcept = default;
    ~PleHostTable() noexcept = default;
    PleHostTable(const PleHostTable&) = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;
    PleHostTable(PleHostTable&&) noexcept = default;
    PleHostTable& operator=(PleHostTable&&) noexcept = default;

    bool load_from_bundle(const PleParams& params, const weights::checkpoint::Bundle& bundle,
                          bool auto_prefault = true);

    bool loaded() const noexcept { return table_.loaded(); }
    bool is_single_shard() const noexcept { return table_.is_single_shard(); }
    PleIoMode io_mode() const noexcept { return table_.io_mode(); }
    bool is_unbuffered_direct() const noexcept { return table_.is_unbuffered_direct(); }
    std::size_t total_bytes() const noexcept { return table_.total_bytes(); }
    void copy_all_shards_to(std::byte* dst) { table_.copy_all_shards_to(dst); }
    void adopt_external_contiguous(const std::byte* data) noexcept {
        table_.adopt_external_contiguous(data);
    }
    bool enable_direct_io(std::size_t cache_bytes = 0) noexcept {
        return table_.enable_direct_io(cache_bytes, "ple_cache_alloc_failed");
    }
    bool has_ram_cache() const noexcept { return table_.has_ram_cache(); }
    std::size_t ram_cache_bytes() const noexcept { return table_.ram_cache_bytes(); }
    std::size_t ram_cache_slots() const noexcept { return table_.ram_cache_slots(); }
    PleCacheStats cache_stats() const noexcept { return table_.cache_stats(); }
    void start_prefault(std::optional<std::size_t> avail_ram_bytes = std::nullopt);
    const PleParams& params() const noexcept { return params_; }
    weights::Storage storage() const noexcept { return storage_; }
    float fp8_scale() const noexcept { return fp8_scale_; }
    std::size_t row_bytes() const noexcept { return table_.row_bytes(); }
    uint64_t total_rows() const noexcept { return table_.total_rows(); }
    bool prefault_done() const noexcept { return table_.prefault_done(); }
    std::size_t prefaulted_bytes() const noexcept { return table_.prefaulted_bytes(); }
    void stop_prefault() noexcept { table_.stop_prefault(); }
    const weights::HostTable& host_table() const noexcept { return table_; }
    weights::HostTable& host_table() noexcept { return table_; }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
        table_.gather_rows_raw(row_ids, dst);
    }
    void gather_rows_u64(std::span<const uint64_t> row_ids, std::byte* dst) const {
        table_.gather_rows_u64(row_ids, dst);
    }

  private:
    PleParams params_{};
    weights::Storage storage_ = weights::Storage::bf16;
    float fp8_scale_ = 1.0f;
    weights::HostTable table_;
};

struct PlePrefetchJob {
    int slot = 0;
    const PleHostTable* table = nullptr;
    std::vector<int32_t> row_ids;
    std::byte* host_dst = nullptr;
    std::function<void()> before_gather;
    std::function<void()> after_gather;
};

class PlePrefetchWorker {
  public:
    PlePrefetchWorker() = default;
    ~PlePrefetchWorker() noexcept = default;
    PlePrefetchWorker(const PlePrefetchWorker&) = delete;
    PlePrefetchWorker& operator=(const PlePrefetchWorker&) = delete;

    void submit(PlePrefetchJob job) {
        worker_.submit(weights::HostTablePrefetchJob{
            .slot = job.slot,
            .table = job.table != nullptr ? &job.table->host_table() : nullptr,
            .row_ids = std::move(job.row_ids),
            .host_dst = job.host_dst,
            .before_gather = std::move(job.before_gather),
            .after_gather = std::move(job.after_gather),
        });
    }
    void wait_slot(int slot) { worker_.wait_slot(slot); }
    void cancel_pending() { worker_.cancel_pending(); }
    void drain() { worker_.drain(); }
    void cancel_noexcept() noexcept { worker_.cancel_noexcept(); }
    void shutdown() noexcept { worker_.shutdown(); }

  private:
    weights::HostTablePrefetchWorker worker_;
};

}  // namespace seppia::models::qwen4
