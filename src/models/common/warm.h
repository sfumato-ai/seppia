#pragma once

#include "cuda/graph_cache.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/batch.h"
#include "seppia/function_ref.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace seppia::models {

class Model;

enum class WarmHead : std::uint8_t { greedy, dense, topk, masked };

enum WarmFlag : std::uint32_t {
    k_warm_none = 0u,
    k_warm_graphs_enabled = 1u << 0,
    k_warm_pool_ready = 1u << 1,
    k_warm_fast_head = 1u << 2,
    k_warm_record_taps = 1u << 3,
    k_warm_trees = 1u << 4,
    k_warm_second_slot = 1u << 5,
    k_warm_topk_verify = 1u << 6,
    k_warm_dense_verify_slow = 1u << 7,
    k_warm_dense_decode = 1u << 8,
    k_warm_seal_after = 1u << 9,
};
using WarmFlags = std::uint32_t;

constexpr bool has_warm_flag(WarmFlags flags, WarmFlag f) noexcept {
    return (flags & static_cast<WarmFlags>(f)) != 0u;
}

struct WarmBatch {
    int slots;
    int rows;
    WarmHead head = WarmHead::greedy;
    bool record_taps = false;
    bool use_tree = false;
    bool allow_graph = true;
    int first_slot = 0;
    bool force_verify = false;
};

struct WarmDecodeConfig {
    int slots = 1;
    int first_slot = 0;
    WarmFlags flags = k_warm_none;
};

struct WarmVerifyConfig {
    int slots = 1;
    int rows = 2;
    WarmFlags flags = k_warm_none;
};

struct WarmGraphPlan {
    WarmFlags flags = k_warm_none;
    int max_slots = 0;
    int max_verify_rows = 0;
    int max_decode_m = 0;
    std::size_t vram_floor_bytes = 0;
};

void prepare_batch(Model& runtime, WarmBatch batch);
void prepare_decode(Model& runtime, const WarmDecodeConfig& cfg);
void prepare_verify(Model& runtime, const WarmVerifyConfig& cfg);
void prepare_solo(Model& runtime, int rows, FunctionRef<void(std::span<const int32_t>)> dispatch);

void warm_runtime_graphs(Model& model, cuda::GraphCache<nn::StepKey>& cache,
                         const WarmGraphPlan& plan, std::span<const int> slot_buckets,
                         std::span<const int> verify_row_buckets,
                         FunctionRef<void()> extra_warm = {});

struct DecodeScratchProbeConfig {
    int max_decode_m = 8;
    int max_rows = 8;
    std::span<const std::uint8_t> row_buckets{};
    bool probe_prefill_last = false;
    bool has_fast_head = false;
    bool probe_solo_mega = false;
    int max_pruned_rows = kernels::head::pruned::k_max_batch_rows;
};

std::size_t measure_decode_scratch(
    const DecodeScratchProbeConfig& cfg,
    FunctionRef<std::size_t(int rows, nn::StepHeadKind head, nn::StepKind kind,
                            bool prefill_last)>
        measure_one);

int clamp_prefill_chunk_to_vram(int requested_chunk, int min_chunk, std::size_t vram_floor_bytes,
                                std::size_t current_scratch_bytes, std::size_t reserve_bytes,
                                std::string_view log_prefix,
                                FunctionRef<std::size_t(int)> measure_peak,
                                std::size_t& out_peak_bytes);

}  // namespace seppia::models
