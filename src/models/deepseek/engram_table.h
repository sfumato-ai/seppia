#pragma once

#include "weights/io/checkpoint.h"
#include "weights/host_table.h"
#include "models/deepseek/arch.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace seppia::models::deepseek {

struct EngramHashConfig {
    int layer_id = 1;
    int vocab_size = k_vocab_size;
    int max_ngram_size = k_engram_max_ngram;
    int heads_per_ngram = k_engram_heads_per_ngram;
    int head_dim = k_engram_head_dim;
    int vocab_base = k_engram_vocab_base;
    int32_t pad_token_id = k_pad_token_id;
    int32_t image_token_id = k_image_token_id;
    int layer_ordinal = 0;
};

struct EngramParams {
    EngramHashConfig cfg{};
    int total_heads = k_engram_total_heads;
    int32_t compressed_vocab_size = 0;
    int32_t compressed_pad_id = 0;
    std::vector<int32_t> compressed_vocab;
    std::array<uint64_t, k_engram_max_ngram> multipliers{};
    std::array<uint64_t, k_engram_total_heads> head_primes{};
    std::array<uint64_t, k_engram_total_heads> head_offsets{};
    uint64_t total_rows = 0;

    static EngramParams build(const EngramHashConfig& cfg,
                              std::span<const std::string> vocab_pieces = {});

    static EngramParams from_bundle(const EngramHashConfig& cfg, const weights::checkpoint::Bundle& bundle,
                                    std::span<const std::string> vocab_pieces = {});
};

std::vector<uint64_t> compute_engram_primes(int vocab_base, int count);

std::array<uint64_t, k_engram_max_ngram> compute_engram_multipliers(int layer_id,
                                                                    int compressed_vocab_size);

void hash_engram_tokens(const EngramParams& params, std::span<const int32_t> tokens,
                        std::span<const int32_t> prev_tokens, std::span<uint64_t> out_rows) noexcept;

std::size_t engram_storage_row_bytes(weights::Storage storage, int head_dim = k_engram_head_dim);

struct EngramTable {
    EngramParams params{};
    weights::Storage storage = weights::Storage::fp8_e8m0;
    weights::HostTable table;
};

bool load_engram_shards(EngramTable& out, const EngramParams& params,
                        const weights::checkpoint::Bundle& bundle,
                        std::span<const std::string> shard_names, bool auto_prefault = false);

[[maybe_unused]] void bind_engram_memory_view(EngramTable& out, const EngramParams& params,
                                              const std::byte* data, uint64_t row_count,
                                              weights::Storage storage);

}  // namespace seppia::models::deepseek
