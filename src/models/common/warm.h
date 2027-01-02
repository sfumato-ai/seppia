#pragma once

#include "cuda/graph_cache.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/graph_cost.h"
#include "nn/batch.h"
#include "seppia/function_ref.h"
#include "seppia/spec.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace seppia::models {

class Model;

using mem::has_warm_flag;
using mem::k_warm_fast_head;
using mem::k_warm_graphs_enabled;
using mem::k_warm_none;
using mem::k_warm_pool_ready;
using mem::k_warm_record_taps;
using mem::k_warm_seal_after;
using mem::k_warm_second_slot;
using mem::k_warm_suffix_burst;
using mem::k_warm_topk_verify;
using mem::k_warm_trees;
using mem::WarmBatch;
using mem::WarmDecodeConfig;
using mem::WarmFlag;
using mem::WarmFlags;
using mem::WarmGraphPlan;
using mem::WarmHead;
using mem::WarmVerifyConfig;

inline bool has_suffix_drafter(spec::Kind profile_drafter,
                               const spec::Drafter* drafter) noexcept {
    return profile_drafter == spec::Kind::suffix || profile_drafter == spec::Kind::hybrid ||
           (drafter != nullptr && drafter->caps().suffix_by_default);
}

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
