#include "mem/graph_cost.h"

#include "core/checked.h"
#include "seppia/memory_cost.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::mem {
namespace {

int snap_step_rows(int rows, const WarmGraphProfile& profile) noexcept {
    if (profile.step_row_bucket_count == 0) return rows;
    for (std::uint8_t i = 0; i < profile.step_row_bucket_count; ++i) {
        const int b = static_cast<int>(profile.step_row_buckets[i]);
        if (rows <= b) return b;
    }
    return static_cast<int>(profile.step_row_buckets[profile.step_row_bucket_count - 1u]);
}

void emit_verify_pass(int slots, int rows, bool force_verify, WarmFlags flags,
                      FunctionRef<void(const WarmBatch&)> emit) {
    const bool fast_head = has_warm_flag(flags, k_warm_fast_head);
    const bool rec_taps = has_warm_flag(flags, k_warm_record_taps);
    const bool with_tree = has_warm_flag(flags, k_warm_trees);
    emit({slots, rows, WarmHead::greedy, rec_taps, false, true, 0, force_verify});
    if (fast_head) {
        emit({slots, rows, WarmHead::topk, rec_taps, false, true, 0, force_verify});
        emit({slots, rows, WarmHead::dense, rec_taps, false, true, 0, force_verify});
    }
    if (with_tree) {
        emit({slots, rows, WarmHead::greedy, rec_taps, true, true, 0, force_verify});
        if (fast_head) {
            emit({slots, rows, WarmHead::topk, rec_taps, true, true, 0, force_verify});
        }
    }
}

}  // namespace

void for_each_decode_graph(const WarmDecodeConfig& cfg,
                           FunctionRef<void(const WarmBatch&)> emit) {
    const bool fast_head = has_warm_flag(cfg.flags, k_warm_fast_head);
    const bool record_taps = has_warm_flag(cfg.flags, k_warm_record_taps);
    WarmBatch batch{.slots = cfg.slots, .rows = cfg.slots, .first_slot = cfg.first_slot};
    emit(batch);
    if (fast_head) {
        batch.head = WarmHead::dense;
        emit(batch);
        batch.head = WarmHead::topk;
        emit(batch);
    }
    if (record_taps) {
        batch.head = WarmHead::greedy;
        batch.record_taps = true;
        emit(batch);
        if (fast_head) {
            batch.head = WarmHead::topk;
            emit(batch);
            batch.head = WarmHead::dense;
            emit(batch);
        }
    }
}

void for_each_verify_graph(const WarmVerifyConfig& cfg,
                           FunctionRef<void(const WarmBatch&)> emit) {
    const bool fast_head = has_warm_flag(cfg.flags, k_warm_fast_head);
    const bool record_taps = has_warm_flag(cfg.flags, k_warm_record_taps);
    const bool force_verify = (cfg.rows == cfg.slots);
    const WarmFlags head_flag = fast_head ? k_warm_fast_head : k_warm_none;
    const WarmFlags tree_flag = has_warm_flag(cfg.flags, k_warm_trees) ? k_warm_trees : k_warm_none;
    if (record_taps) {
        emit_verify_pass(cfg.slots, cfg.rows, force_verify,
                         head_flag | k_warm_record_taps | tree_flag, emit);
        emit_verify_pass(cfg.slots, cfg.rows, force_verify, head_flag | tree_flag, emit);
    } else {
        emit_verify_pass(cfg.slots, cfg.rows, force_verify, head_flag | tree_flag, emit);
    }
}

void for_each_warm_graph(const WarmGraphPlan& plan, std::span<const int> slot_buckets,
                         std::span<const int> verify_row_buckets,
                         FunctionRef<void(const WarmBatch&)> emit) {
    if (!has_warm_flag(plan.flags, k_warm_graphs_enabled) ||
        !has_warm_flag(plan.flags, k_warm_pool_ready)) {
        return;
    }
    const bool record_taps = has_warm_flag(plan.flags, k_warm_record_taps);
    const bool supports_trees = has_warm_flag(plan.flags, k_warm_trees);
    const bool warm_second = has_warm_flag(plan.flags, k_warm_second_slot);
    const bool warm_topk_verify = has_warm_flag(plan.flags, k_warm_topk_verify);
    const bool warm_suffix_burst = has_warm_flag(plan.flags, k_warm_suffix_burst);
    const WarmFlags base_flags = plan.flags & (k_warm_fast_head | k_warm_record_taps);
    for (int slots : slot_buckets) {
        if (slots < 1 || slots > plan.max_slots) continue;
        for_each_decode_graph({.slots = slots, .first_slot = 0, .flags = base_flags}, emit);
        if (slots == 1 && warm_second && plan.max_slots > 1) {
            for_each_decode_graph({.slots = 1, .first_slot = 1, .flags = base_flags}, emit);
        }
        const int max_per_slot =
            plan.max_decode_m > 0
                ? (warm_suffix_burst
                       ? std::max(plan.max_decode_m, 1 + k_batch_suffix_burst_tokens)
                       : plan.max_decode_m)
                : 0;
        const int max_rows_for_slots =
            max_per_slot > 0 ? pick_verify_bucket_rows(slots * max_per_slot) : 0;
        for (int rows : verify_row_buckets) {
            if (rows < slots || (rows == slots && slots < 4) || rows > plan.max_verify_rows) {
                continue;
            }
            if (max_rows_for_slots > 0 && rows > max_rows_for_slots) continue;
            const bool force_verify = (rows == slots);
            const bool suffix_burst_only =
                plan.max_decode_m > 0 && rows > slots * plan.max_decode_m;
            const bool tree = !force_verify && !suffix_burst_only && supports_trees &&
                              slots >= 2 && slots <= k_max_batch_tree_slots && rows >= slots * 4;
            if (warm_topk_verify) {
                const WarmFlags verify_flags =
                    suffix_burst_only ? (base_flags & k_warm_record_taps)
                                      : (base_flags | (tree ? k_warm_trees : k_warm_none));
                for_each_verify_graph({.slots = slots, .rows = rows, .flags = verify_flags}, emit);
            } else {
                const WarmFlags plain_flags =
                    suffix_burst_only ? k_warm_none : (tree ? k_warm_trees : k_warm_none);
                if (record_taps) {
                    emit_verify_pass(slots, rows, force_verify, k_warm_record_taps | plain_flags,
                                     emit);
                    emit_verify_pass(slots, rows, force_verify, plain_flags, emit);
                } else {
                    emit_verify_pass(slots, rows, force_verify, plain_flags, emit);
                }
            }
        }
    }
}

std::uint64_t warm_batch_graph_key(const WarmBatch& batch,
                                   const WarmGraphProfile& profile) noexcept {
    const int eff_rows = snap_step_rows(batch.rows, profile);
    const bool fast_head = has_warm_flag(profile.flags, k_warm_fast_head);
    const int pruned_cap = profile.max_pruned_batch_rows > 0 ? profile.max_pruned_batch_rows
                                                             : k_max_pruned_batch_rows;
    const WarmHead eff_head =
        (batch.head == WarmHead::dense || batch.head == WarmHead::masked || !fast_head ||
         eff_rows > pruned_cap)
            ? WarmHead::dense
            : batch.head;
    const bool is_verify = (batch.rows > batch.slots) || batch.force_verify;
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(batch.slots) & 0xFFFFu) << 32) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(eff_rows) & 0xFFFFu) << 16) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(batch.first_slot) & 0xFFu) << 8) |
           (static_cast<std::uint64_t>(static_cast<std::uint8_t>(eff_head) & 0x3u) << 4) |
           (static_cast<std::uint64_t>(batch.record_taps ? 1u : 0u) << 2) |
           (static_cast<std::uint64_t>(batch.use_tree ? 1u : 0u) << 1) |
           static_cast<std::uint64_t>(is_verify ? 1u : 0u);
}

std::size_t count_warm_graphs(const WarmGraphProfile& profile, const PoolConfig& pool,
                              bool has_drafter, GraphCostFlags flags) {
    const WarmGraphProfile eff =
        profile.empty() ? default_warm_graph_profile(has_drafter) : profile;
    const int max_slots = std::max(1, pool.max_slots);
    std::array<int, k_slot_buckets.size()> slot_buf{};
    std::size_t slot_n = 0;
    for (int bucket : k_slot_buckets) {
        const int slots = std::min(bucket, max_slots);
        if (slot_n == 0 || slot_buf[slot_n - 1] != slots) slot_buf[slot_n++] = slots;
        if (slots == max_slots) break;
    }

    const int raw_verify_cap = floor_verify_bucket_rows(pool.max_spec_verify_rows);
    const int verify_cap =
        eff.max_verify_rows_cap >= 0 ? std::min(raw_verify_cap, eff.max_verify_rows_cap)
                                     : raw_verify_cap;
    std::array<int, k_verify_bucket_rows.size()> verify_buf{};
    std::size_t verify_n = 0;
    if (verify_cap > 1) {
        for (int rows : k_verify_bucket_rows) {
            if (rows > 1 && rows <= verify_cap) verify_buf[verify_n++] = rows;
        }
    }

    WarmFlags plan_flags = eff.flags | k_warm_graphs_enabled | k_warm_pool_ready;
    if (pool.suffix_slots > 0) plan_flags |= k_warm_suffix_burst;
    const WarmGraphPlan plan{
        .flags = plan_flags,
        .max_slots = max_slots,
        .max_verify_rows = verify_cap,
        .max_decode_m = eff.max_decode_m,
    };

    std::vector<std::uint64_t> keys;
    keys.reserve(128);
    const auto record = [&](const WarmBatch& batch) {
        keys.push_back(warm_batch_graph_key(batch, eff));
    };
    for_each_warm_graph(plan, std::span<const int>(slot_buf.data(), slot_n),
                        std::span<const int>(verify_buf.data(), verify_n), record);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    std::size_t total = keys.size();
    if (eff.doubles_sparse_batches) total = checked::mul(total, std::size_t{2});
    total = checked::add(total, static_cast<std::size_t>(std::max(0, eff.extra_solo_graphs)));
    if (verify_cap > 1) {
        total = checked::add(
            total, static_cast<std::size_t>(std::max(0, eff.extra_verify_solo_graphs)));
        if (!flags.embed_on_host && (!eff.solo_requires_unsealed_kv || !flags.kv_is_sealed)) {
            total = checked::add(
                total,
                static_cast<std::size_t>(std::max(0, eff.extra_verify_solo_gpu_embed_graphs)));
        }
        if (eff.solo_wide_graphs_per_bucket > 0 && flags.solo_wide != SoloWideMode::none &&
            (!eff.solo_wide_requires_gpu_embed || !flags.embed_on_host) &&
            (!eff.solo_requires_unsealed_kv || !flags.kv_is_sealed)) {
            const int wide_cap = std::max(verify_cap, pool.max_slots);
            const int pruned_cap = eff.max_pruned_batch_rows > 0 ? eff.max_pruned_batch_rows
                                                                 : k_max_pruned_batch_rows;
            const std::size_t above_pruned =
                eff.solo_wide_graphs_above_pruned > 0
                    ? static_cast<std::size_t>(eff.solo_wide_graphs_above_pruned)
                    : static_cast<std::size_t>(eff.solo_wide_graphs_per_bucket);
            for (int rows : solo_wide_warm_buckets(flags.solo_wide)) {
                if (rows > eff.max_decode_m && rows <= wide_cap) {
                    const std::size_t per_bucket =
                        rows <= pruned_cap
                            ? static_cast<std::size_t>(eff.solo_wide_graphs_per_bucket)
                            : above_pruned;
                    total = checked::add(total, per_bucket);
                }
            }
        }
    }
    return total;
}

std::size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                const PoolConfig& pool, const WarmGraphProfile& profile,
                                GraphCostFlags flags) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t layers = static_cast<std::size_t>(
        profile.graph_layers > 0 ? profile.graph_layers : num_layers);
    const std::size_t total_graphs = count_warm_graphs(profile, pool, has_drafter, flags);
    const std::size_t dispatch_sets = flags.dual_dispatch ? std::size_t{2} : std::size_t{1};
    const std::size_t graph_bytes =
        checked::mul(checked::mul(checked::mul(layers, total_graphs), dispatch_sets),
                     k_prepare_graph_per_layer_per_graph_bytes);
    std::size_t drafter_bytes = 0;
    if (has_drafter) {
        drafter_bytes = k_prepare_drafter_graph_bytes;
        for (int bucket : {2, 3, 4, 8}) {
            if (pool.neural_slots >= bucket) {
                drafter_bytes = checked::add(drafter_bytes, k_prepare_drafter_slot_graph_bytes);
            }
        }
    }
    return checked::add(k_prepare_graph_context_baseline_bytes,
                        checked::add(graph_bytes, drafter_bytes));
}

std::size_t estimate_second_graph_set_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                            const PoolConfig& pool,
                                            const WarmGraphProfile& profile,
                                            std::size_t measured_first_set_bytes,
                                            int extra_resident_verify_pairs,
                                            GraphCostFlags flags) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t layers = static_cast<std::size_t>(
        profile.graph_layers > 0 ? profile.graph_layers : num_layers);
    const std::size_t extra_pairs =
        static_cast<std::size_t>(std::max(0, extra_resident_verify_pairs));
    const std::size_t extra_verify_graphs =
        extra_pairs > 0 ? std::max<std::size_t>(checked::mul(extra_pairs, std::size_t{2}),
                                                std::size_t{6})
                        : std::size_t{0};
    const std::size_t extra_verify_bytes =
        checked::mul(checked::mul(layers, extra_verify_graphs),
                     k_prepare_graph_per_layer_per_graph_bytes);
    const std::size_t extra_drafter_bytes =
        (has_drafter && extra_pairs > 0)
            ? checked::mul(k_prepare_drafter_graph_bytes, std::size_t{2})
            : std::size_t{0};
    const std::size_t incremental_bytes = sat_add(extra_verify_bytes, extra_drafter_bytes);
    if (flags.trim_inactive) return incremental_bytes;
    if (measured_first_set_bytes > 0) {
        const std::size_t measured_with_margin =
            sat_add(measured_first_set_bytes, measured_first_set_bytes / 8u);
        return sat_add(measured_with_margin, incremental_bytes);
    }
    GraphCostFlags single_flags = flags;
    single_flags.dual_dispatch = false;
    const std::size_t single =
        prepare_graph_bytes(num_layers, true, has_drafter, pool, profile, single_flags);
    GraphCostFlags dual_flags = flags;
    dual_flags.dual_dispatch = true;
    const std::size_t dual =
        prepare_graph_bytes(num_layers, true, has_drafter, pool, profile, dual_flags);
    const std::size_t planned_second = sat_sub(dual, single);
    return sat_add(planned_second, incremental_bytes);
}

ElasticFillHeadroom plan_elastic_fill_headroom(
    const ElasticFillHeadroomConfig& cfg) noexcept {
    std::size_t graph_floor_bytes = 0;
    if (cfg.use_cuda_graphs) {
        if (cfg.graphs_captured) {
            graph_floor_bytes = cfg.pending_second_graph_set_bytes;
        } else {
            const std::size_t unspent_graph_bytes =
                sat_sub(cfg.planned_graph_bytes, cfg.graph_pool_reserved_bytes);
            graph_floor_bytes =
                std::max(unspent_graph_bytes, cfg.pending_second_graph_set_bytes);
        }
    }
    const std::size_t floor_bytes = sat_add(graph_floor_bytes, cfg.reserved_vram_grow_bytes);
    const std::size_t base_cap_bytes =
        sat_add(std::max(k_min_safety_bytes, graph_floor_bytes), cfg.reserved_vram_grow_bytes);
    const std::size_t cap_bytes = cfg.add_dual_cap_safety
                                      ? sat_add(base_cap_bytes, k_dual_cap_safety_bytes)
                                      : base_cap_bytes;
    return {floor_bytes, cap_bytes};
}

}  // namespace seppia::mem
