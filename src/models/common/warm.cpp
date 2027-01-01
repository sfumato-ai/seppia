#include "models/common/warm.h"

#include "core/checked.h"
#include "core/log.h"
#include "core/math.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/common/tree_spec.h"
#include "mem/pool.h"
#include "models/common/footprint.h"
#include "models/common/model.h"
#include "nn/ctx.h"
#include "spec/plan/timing.h"
#include "weights/layout.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models {
namespace {

template <class Fn>
void prepare_slots(Model& runtime, int first_slot, int slots, int rows, bool force_verify,
                   Fn&& dispatch) {
    const auto spec = runtime.batch_spec();
    if (first_slot < 0 || first_slot >= spec.max_slots || slots < 1 ||
        slots > std::min(spec.max_slots - first_slot, nn::k_max_active_slots) || rows < slots ||
        rows > nn::k_max_spec_verify_rows || spec.page_tokens < 1) {
        throw std::invalid_argument("invalid preparation batch");
    }
    const int active_slots = (force_verify && rows == slots && slots >= 2) ? (slots - 1) : slots;
    std::vector<nn::SlotInput> inputs(static_cast<std::size_t>(active_slots));
    std::vector<int32_t> pages(static_cast<std::size_t>(rows));
    std::iota(pages.begin(), pages.end(), 0);
    const auto clear = [&] {
        cuda::sync_setup(runtime.stream());
        for (int i = 0; i < active_slots; ++i) {
            runtime.reset_slot(first_slot + i);
            runtime.set_slot_pages(first_slot + i, {});
        }
        cuda::sync_setup(runtime.stream());
    };
    try {
        int offset = 0;
        int page = 0;
        for (int i = 0; i < active_slots; ++i) {
            const int count = rows / active_slots + (i < rows % active_slots);
            const int need = math::ceil_div(count, spec.page_tokens);
            if (page + need > spec.mapped_kv_pages) {
                throw std::logic_error("preparation batch exceeds mapped KV pages");
            }
            runtime.reset_slot(first_slot + i);
            runtime.set_slot_pages(first_slot + i,
                                   std::span<const int32_t>(pages).subspan(
                                       static_cast<std::size_t>(page),
                                       static_cast<std::size_t>(need)));
            inputs[static_cast<std::size_t>(i)] = {
                .slot_id = first_slot + i, .draft_tokens = count - 1, .offset_rows = offset};
            offset += count;
            page += need;
        }
        dispatch(inputs);
    } catch (...) {
        clear();
        throw;
    }
    clear();
}

}  // namespace

void prepare_solo(Model& runtime, int rows, FunctionRef<void(std::span<const int32_t>)> dispatch) {
    prepare_slots(runtime, 0, 1, rows, false, [&](const auto&) {
        const std::vector<int32_t> tokens(static_cast<std::size_t>(rows));
        dispatch(tokens);
    });
}

void prepare_batch(Model& runtime, WarmBatch batch) {
    const auto [slots, rows, head, record_taps, use_tree, allow_graph, first_slot, force_verify] =
        batch;
    prepare_slots(
        runtime, first_slot, slots, rows, force_verify, [&](std::span<const nn::SlotInput> inputs) {
            const int active_slots = static_cast<int>(inputs.size());
            const bool masked = head == WarmHead::masked;
            const int stride = masked ? math::ceil_div(runtime.vocab_size(), 32) : 0;
            std::vector<uint32_t> masks(checked::mul(active_slots, stride), ~uint32_t{0});
            std::vector<kernels::TreeSpec> trees(
                use_tree ? static_cast<std::size_t>(active_slots) : 0u);
            std::vector<nn::SlotSampling> sampling(static_cast<std::size_t>(active_slots));
            const std::vector<int32_t> drafts(static_cast<std::size_t>(rows - active_slots));
            for (int i = 0; i < active_slots; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                if (use_tree) trees[ui] = kernels::make_linear_tree_spec(1 + inputs[ui].draft_tokens);
                if (head == WarmHead::greedy || masked) sampling[ui].params.temperature = 0.0f;
                if (head == WarmHead::topk) {
                    sampling[ui].params.top_k = kernels::head::pruned::k_max_top_k;
                }
                sampling[ui].has_bitmask = masked;
            }
            const auto result = runtime.step_batch({
                .bucket_slots = slots,
                .verify_bucket_rows = (rows > slots || force_verify) ? rows : 0,
                .active_slots = active_slots,
                .total_rows = rows,
                .slots = inputs,
                .sampling = sampling,
                .draft_token_ids = drafts,
                .slot_trees = trees,
                .bitmasks_host = masked ? masks.data() : nullptr,
                .bitmask_stride_words = stride,
                .record_taps = record_taps,
                .allow_graph = allow_graph,
            });
            if (std::ranges::any_of(result.slot_errors,
                                    [](auto e) { return e != nn::SlotError::none; })) {
                throw std::runtime_error("invalid decode result during graph preparation");
            }
        });
}

static_assert(mem::k_max_batch_tree_slots == kernels::k_max_batch_tree_slots);
static_assert(mem::k_batch_suffix_burst_tokens == spec::k_batch_suffix_burst_tokens);
static_assert(mem::k_max_pruned_batch_rows == kernels::head::pruned::k_max_batch_rows);

void prepare_decode(Model& runtime, const WarmDecodeConfig& cfg) {
    const auto emit = [&](const WarmBatch& batch) { prepare_batch(runtime, batch); };
    mem::for_each_decode_graph(cfg, emit);
}

void prepare_verify(Model& runtime, const WarmVerifyConfig& cfg) {
    const auto emit = [&](const WarmBatch& batch) { prepare_batch(runtime, batch); };
    mem::for_each_verify_graph(cfg, emit);
}

void warm_runtime_graphs(Model& model, cuda::GraphCache<nn::StepKey>& cache,
                         const WarmGraphPlan& plan, std::span<const int> slot_buckets,
                         std::span<const int> verify_row_buckets, FunctionRef<void()> extra_warm) {
    if (!has_warm_flag(plan.flags, k_warm_graphs_enabled) ||
        !has_warm_flag(plan.flags, k_warm_pool_ready)) {
        return;
    }
    const auto emit = [&](const WarmBatch& batch) { prepare_batch(model, batch); };
    cache.prepare(plan.vram_floor_bytes, [&] {
        mem::for_each_warm_graph(plan, slot_buckets, verify_row_buckets, emit);
        if (extra_warm) extra_warm();
    });
    if (has_warm_flag(plan.flags, k_warm_seal_after)) cache.seal();
}

std::size_t measure_decode_scratch(
    const DecodeScratchProbeConfig& cfg,
    FunctionRef<std::size_t(int rows, nn::StepHeadKind head, nn::StepKind kind,
                            bool prefill_last)>
        measure_one) {
    std::size_t peak = 4096;
    const int cap_rows = std::max(cfg.max_decode_m, cfg.max_rows);
    const auto probe = [&](int rows, nn::StepHeadKind head, nn::StepKind kind,
                           bool prefill_last = false) {
        if (rows <= 0 || rows > cap_rows) return;
        peak = std::max(peak, measure_one(rows, head, kind, prefill_last));
    };
    const auto probe_row = [&](int rows) {
        if (rows <= 0 || rows > cap_rows) return;
        if (rows <= cfg.max_decode_m) {
            probe(rows, nn::StepHeadKind::dense_logits, nn::StepKind::linear_decode);
            if (cfg.probe_prefill_last) {
                probe(rows, nn::StepHeadKind::dense_logits, nn::StepKind::linear_decode, true);
            }
            if (cfg.has_fast_head) {
                probe(rows, nn::StepHeadKind::pruned_topk, nn::StepKind::linear_decode);
                if (cfg.probe_solo_mega) {
                    probe(rows, nn::StepHeadKind::pruned_topk, nn::StepKind::solo_drafter_mega);
                }
            }
        }
        probe(rows, nn::StepHeadKind::dense_logits, nn::StepKind::batch_verify);
        probe(rows, nn::StepHeadKind::dense_logits, nn::StepKind::solo_verify_only);
        if (cfg.has_fast_head && rows <= cfg.max_pruned_rows) {
            probe(rows, nn::StepHeadKind::pruned_topk, nn::StepKind::batch_verify);
            probe(rows, nn::StepHeadKind::pruned_topk, nn::StepKind::solo_verify_only);
        }
    };
    for (std::uint8_t b : cfg.row_buckets) probe_row(static_cast<int>(b));
    probe_row(cfg.max_decode_m);
    probe_row(cap_rows);
    return math::align_up(peak, weights::k_align_bytes);
}

int clamp_prefill_chunk_to_vram(int requested_chunk, int min_chunk, std::size_t vram_floor_bytes,
                                std::size_t current_scratch_bytes, std::size_t reserve_bytes,
                                std::string_view log_prefix,
                                FunctionRef<std::size_t(int)> measure_peak,
                                std::size_t& out_peak_bytes) {
    int cap = std::max(min_chunk, requested_chunk);
    out_peak_bytes = measure_peak(cap);
    if (cap <= min_chunk) return cap;

    const std::size_t free_bytes =
        cuda::try_available_vram_above_floor(-1, vram_floor_bytes).value_or(0);
    const std::size_t avail_bytes = free_bytes + current_scratch_bytes;
    const std::size_t budget_bytes =
        avail_bytes > reserve_bytes ? (avail_bytes - reserve_bytes) : std::size_t{0};
    const int req_cap = cap;
    while (cap > min_chunk && out_peak_bytes > budget_bytes) {
        cap = step_down_prefill_chunk(cap, min_chunk);
        out_peak_bytes = measure_peak(cap);
    }
    if (cap < req_cap) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "%.*s: clamped prefill_chunk %d -> %d to fit VRAM (scratch %.0f MiB)",
                      static_cast<int>(log_prefix.size()), log_prefix.data(), req_cap, cap,
                      static_cast<double>(out_peak_bytes) / (1024.0 * 1024.0));
        log::info(msg);
    }
    return cap;
}

}  // namespace seppia::models
