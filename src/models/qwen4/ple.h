#pragma once

#include "weights/io/checkpoint.h"
#include "weights/host_table.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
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

struct PleTable {
    PleParams params{};
    weights::Storage storage = weights::Storage::bf16;
    float fp8_scale = 1.0f;
    weights::HostTable host;

    bool loaded() const noexcept { return host.loaded(); }
};

bool load_ple_table(PleTable& out, const PleParams& params, const weights::checkpoint::Bundle& bundle,
                    bool auto_prefault = true);
void start_ple_prefault(weights::HostTable& table,
                        std::optional<std::size_t> avail_ram_bytes = std::nullopt);

}  // namespace seppia::models::qwen4
