#include "models/nemochonk/internal.h"

#include "core/check.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/dispatch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

struct BatchSlotFlags {
    bool any_sparse = false;
    bool any_draft = false;
};

BatchSlotFlags record_batch_slot_pages(models::KvSlots& slots, const BatchRequest& req,
                                       int indexer_budget) {
    BatchSlotFlags out{};
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            slots.record_page(si.slot_id, si.new_logical_page, si.new_page_id);
        }
        if (si.seq_tokens + 1 + std::max(0, si.draft_tokens) > indexer_budget) {
            out.any_sparse = true;
        }
        if (si.draft_tokens > 0) out.any_draft = true;
    }
    return out;
}

void finish_batch_gdp_and_positions(State& st, models::KvSlots& slots, SpillMoe* spill,
                                    const BatchRequest& req, const BatchResult& res,
                                    int capture_slots, int exec_rows, bool defer_gdp) {
    if (spill != nullptr && st.pending_spill_settle_rows > 0) {
        int total_acc = 0;
        for (int i = 0; i < req.active_slots; ++i) {
            if (i < static_cast<int>(res.slot_accepted_tokens.size())) {
                total_acc += std::max<int>(0, res.slot_accepted_tokens[static_cast<std::size_t>(i)]);
            }
        }
        spill->settle_accepted(total_acc > 0 ? total_acc : st.pending_spill_settle_rows);
        st.pending_spill_settle_rows = 0;
    }
    if (defer_gdp) {
        std::array<seppia::kernels::SlotInput, k_max_active_slots> b_slots{};
        std::array<int32_t, k_max_active_slots> b_acc{};
        std::array<seppia::kernels::SlotTreeCommit, k_max_active_slots> b_commits{};
        for (int i = 0; i < req.active_slots; ++i) {
            b_slots[static_cast<std::size_t>(i)] = req.slots[static_cast<std::size_t>(i)];
            const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                    ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                    : 0;
            b_acc[static_cast<std::size_t>(i)] = acc;
            seppia::kernels::SlotTreeCommit lin{};
            lin.count = static_cast<int8_t>(std::clamp(acc, 0, k_nemochonk_max_tree_nodes));
            for (int j = 0; j < static_cast<int>(lin.count); ++j) lin.path[j] = static_cast<int8_t>(j);
            b_commits[static_cast<std::size_t>(i)] = lin;
        }
        const auto n = static_cast<std::size_t>(capture_slots);
        st.pending_gdp.arm_batch(
            0, capture_slots, req.active_slots, true, exec_rows,
            std::span<const seppia::kernels::SlotInput>(b_slots.data(), n),
            std::span<const int32_t>(b_acc.data(), n),
            std::span<const seppia::kernels::SlotTreeCommit>(b_commits.data(), n));
    }
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= slots.max_slots) continue;
        const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                : 0;
        if (acc > 0) {
            slots.host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) st.cur_pos = si.seq_tokens + acc;
        }
    }
}

}  // namespace
namespace {

constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

}  // namespace

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_slot_logits: init_batch_pool not called");
    return models::sample_slot_logits(sampler_, slot_id, slots_.max_slots, state_->dev_batch_logits,
                                     state_->batch_logits_rows, state_->dev_logits,
                                     model_.vocab_size, sampling, bitmask_host,
                                     bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_logits_row: init_batch_pool not called");
    flush_pending_gdp_if_needed(stream_.get());
    return models::sample_logits_row(sampler_, slot_id, slots_.max_slots, logits_dev,
                                    state_->dev_batch_logits, logits_stride_elems,
                                    model_.vocab_size, row_idx, sampling, bitmask_host,
                                    bitmask_stride_words, stream_.get());
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_gdp_if_needed(stream);
    if (req.active_slots <= 0) return BatchResult{};

    spec::BatchStepPlan plan = spec::plan_batch_step(
        req, slots_.max_slots, state_->batch_logits_rows, false, false, k_step_row_buckets);
    plan.effective_req.total_rows = plan.exec_rows;
    const int exec_rows = plan.exec_rows;
    const int capture_slots = plan.capture_slots;
    SEPPIA_CHECK(req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= state_->batch_logits_rows,
                 "nemochonk::step_batch: bucket dimensions out of range");

    const BatchSlotFlags slot_flags =
        record_batch_slot_pages(slots_, req, model_.indexer_budget);
    const bool any_sparse = slot_flags.any_sparse;
    const bool any_draft = slot_flags.any_draft;

    const bool has_pruned =
        pruned_head_.ready && exec_rows <= seppia::kernels::head::pruned::k_max_rows;
    const SamplerGraphKey sk = sampler_.pick_graph_key(plan.effective_req, has_pruned, false);
    const nn::HeadSamplePath head_path = sk.head_path;

    sampler_.stage_request(plan.effective_req, stream);
    seppia::kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      sampler_.slot_inputs_dev(), capture_slots, stream);

    const spec::BatchStepStage stage{
        .sampler = &sampler_,
        .stream = stream,
        .host_tokens_pinned = state_->host_batch_tokens_pinned,
        .dev_tokens = state_->dev_batch_tokens,
        .max_tree_nodes = k_nemochonk_max_tree_nodes,
    };
    spec::stage_batch_step_inputs(plan, stage);
    spec::emit_batch_step_patch(plan, stage);

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}.forward_host(
            c, std::span<const int32_t>(state_->host_batch_tokens_pinned,
                                        static_cast<std::size_t>(exec_rows)),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, exec_rows, model_.hidden});
    }

    const bool defer_gdp = any_draft;
    const bool record_dflash_taps =
        req.record_taps && num_taps_ > 0 && state_->dev_taps != nullptr;
    const uint8_t flags =
        static_cast<uint8_t>(k_step_paged_kv) |
        (any_sparse ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
        (defer_gdp ? static_cast<uint8_t>(k_step_defer_gdp) : uint8_t{0}) |
        (record_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0});
    const models::StepKey key = make_step_key(
        exec_rows, capture_slots, static_cast<uint8_t>(head_path),
        static_cast<uint8_t>(models::StepKind::batch_verify), flags);

    const core::ScopedRestore<bool> restore_graphs(graphs_enabled_);
    if (!req.allow_graph) {
        if (graphs_enabled_) {
            perf::state().note("batch_graph_bypass", "nemochonk: disabled by batch request");
        }
        graphs_enabled_ = false;
    }

    std::optional<cuda::L2SuspendScope> l2_suspend;
    if (capture_slots > 1) l2_suspend.emplace(stream);

    const bool had_graph = step_graphs_.contains(key);
    run_or_replay_step(key, false, [&](nn::Ctx& c) {
        emit_step_body(c, key, exec_rows, 0, nullptr, state_->dev_batch_tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                       sampler_.slot_inputs_dev(), capture_slots, false, defer_gdp,
                       slots_.dev_block_tables, slots_.max_pages_per_slot,
                       state_->dev_batch_logits, state_->dev_y_final, 0,
                       record_dflash_taps ? state_->dev_taps : nullptr, nullptr);
    });
    const bool was_capture = graphs_enabled_ && !had_graph && step_graphs_.contains(key);

    BatchResult res = spec::finalize_batch_step(
        plan, sampler_, head_path, state_->dev_argmax, state_->dev_topk_ids,
        state_->dev_topk_vals, k_graph_top_k, state_->dev_batch_logits, model_.vocab_size,
        sk.has_modifiers, nullptr, stream);
    spec::commit_gqa_batch(make_gqa_commit_target(), sampler_.slot_inputs_dev(),
                           sampler_.slot_accepted_tokens_dev(), nullptr, capture_slots, false,
                           slots_.dev_block_tables, slots_.max_pages_per_slot, stream);

    res.was_graph_capture = was_capture;
    if (record_dflash_taps) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_taps);
        res.tap_row_stride_elems = num_taps_ * model_.hidden;
    } else if (req.record_taps && state_->dev_y_final != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_y_final);
        res.tap_row_stride_elems = model_.hidden;
    }
    finish_batch_gdp_and_positions(*state_, slots_, weights_->spill_moe.get(), req, res,
                                   capture_slots, exec_rows, defer_gdp);
    if (kv_.resident.is_active()) kv_.resident.poll_stats(stream);
    return res;
}

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || layer_dump_cb_ || !state_->batch_pool_initialized) return;

    const bool fast = pruned_head_.ready;
    const bool taps = drafter_ && num_taps_ > 0 && state_->dev_taps;
    const Stream stream = stream_.get();
    const models::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = state_->batch_pool_initialized,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = false,
        .warm_second_slot_decode = false,
        .warm_topk_verify = true,
        .warm_dense_verify_when_slow = false,
        .use_extended_decode_flags = true,
        .max_slots = slots_.max_slots,
        .max_verify_rows = state_->batch_logits_rows,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };
    const bool warm_sparse_dsa =
        model_.indexer_budget > 0 && kv_.max_ctx > model_.indexer_budget;
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
        const auto warm_sparse_batch = [&](int slots, int rows, models::WarmHead head,
                                           bool rec_taps) {
            if (!warm_sparse_dsa || slots < 1 || slots > slots_.max_slots) return;
            const int seq_tokens = model_.indexer_budget;
            const int max_count = rows / slots + (rows % slots != 0 ? 1 : 0);
            const int shared_pages = seq_tokens / kv_.page_tokens;
            const int total_need = math::ceil_div(seq_tokens + max_count, kv_.page_tokens);
            const int tail_pages = std::max(1, total_need - shared_pages);
            if (shared_pages + slots * tail_pages > kv_.mapped_pages) return;
            if (seq_tokens + max_count > kv_.max_ctx) return;

            const auto clear = [&] {
                for (int i = 0; i < slots; ++i) reset_slot(i);
            };
            try {
                std::vector<SlotInput> inputs(static_cast<std::size_t>(slots));
                int offset = 0;
                for (int i = 0; i < slots; ++i) {
                    const int count = rows / slots + (i < rows % slots ? 1 : 0);
                    const int slot_pages_n = math::ceil_div(seq_tokens + count, kv_.page_tokens);
                    std::vector<int32_t> pages(static_cast<std::size_t>(slot_pages_n));
                    for (int p = 0; p < std::min(shared_pages, slot_pages_n); ++p) {
                        pages[static_cast<std::size_t>(p)] = p;
                    }
                    for (int p = shared_pages; p < slot_pages_n; ++p) {
                        pages[static_cast<std::size_t>(p)] =
                            shared_pages + i * tail_pages + (p - shared_pages);
                    }
                    reset_slot(i);
                    set_slot_pages(i, pages);
                    inputs[static_cast<std::size_t>(i)] = {
                        .slot_id = i,
                        .seq_tokens = seq_tokens,
                        .draft_tokens = count - 1,
                        .offset_rows = offset,
                    };
                    offset += count;
                }
                const bool masked = (head == models::WarmHead::masked);
                const int stride = masked ? math::ceil_div(model_.vocab_size, 32) : 0;
                std::vector<uint32_t> masks(
                    static_cast<std::size_t>(slots) * static_cast<std::size_t>(stride),
                    ~uint32_t{0});
                std::vector<SlotSampling> sampling(static_cast<std::size_t>(slots));
                const std::vector<int32_t> drafts(static_cast<std::size_t>(rows - slots), 0);
                for (int i = 0; i < slots; ++i) {
                    if (head == models::WarmHead::greedy || masked) {
                        sampling[static_cast<std::size_t>(i)].params.temperature = 0.0f;
                    }
                    if (head == models::WarmHead::topk) {
                        sampling[static_cast<std::size_t>(i)].params.top_k =
                            seppia::kernels::head::pruned::k_max_top_k;
                    }
                    sampling[static_cast<std::size_t>(i)].has_bitmask = masked;
                }
                const BatchResult result = step_batch({
                    .bucket_slots = slots,
                    .verify_bucket_rows = rows > slots ? rows : 0,
                    .active_slots = slots,
                    .total_rows = rows,
                    .slots = inputs,
                    .sampling = sampling,
                    .draft_token_ids = drafts,
                    .bitmasks_host = masked ? masks.data() : nullptr,
                    .bitmask_stride_words = stride,
                    .record_taps = rec_taps,
                    .allow_graph = true,
                });
                if (std::ranges::any_of(result.slot_errors,
                                        [](auto e) { return e != SlotError::none; })) {
                    throw std::runtime_error("invalid sparse decode result during graph warmup");
                }
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };

        if (warm_sparse_dsa) {
            for (int slots : slot_buckets) {
                if (slots < 1 || slots > slots_.max_slots) continue;
                warm_sparse_batch(slots, slots, models::WarmHead::greedy, false);
                if (slots == 1) warm_sparse_batch(1, 1, models::WarmHead::masked, false);
                if (fast) {
                    warm_sparse_batch(slots, slots, models::WarmHead::dense, false);
                    warm_sparse_batch(slots, slots, models::WarmHead::topk, false);
                }
                if (taps) {
                    warm_sparse_batch(slots, slots, models::WarmHead::greedy, true);
                    if (fast) warm_sparse_batch(slots, slots, models::WarmHead::dense, true);
                }
                for (int rows : verify_row_buckets) {
                    if (rows <= slots || rows > state_->batch_logits_rows) continue;
                    if (rows > slots * k_max_decode_m) continue;
                    warm_sparse_batch(slots, rows, models::WarmHead::greedy, taps);
                    if (fast) {
                        warm_sparse_batch(slots, rows, models::WarmHead::topk, taps);
                        warm_sparse_batch(slots, rows, models::WarmHead::dense, taps);
                    }
                }
            }
        }

        const auto warm_solo = [&](int rows, nn::HeadSamplePath head_path, bool sparse_dsa,
                                   bool rec_taps, bool device_handoff) {
            if (rows < 1 || rows > kv_.max_ctx) return;
            const int pos = sparse_dsa ? model_.indexer_budget : 0;
            if (pos + rows > kv_.max_ctx) return;
            const int need_pages = math::ceil_div(pos + rows, kv_.page_tokens);
            if (need_pages > kv_.mapped_pages) return;
            uint8_t flags = k_step_paged_kv;
            if (sparse_dsa) flags |= k_step_sparse_dsa;
            if (edit_plan_.is_active()) flags |= k_step_has_edit;
            if (rows > 1) flags |= k_step_defer_gdp;
            if (rec_taps) flags |= k_step_record_taps;
            if (device_handoff) flags |= k_step_device_handoff;
            const models::StepKey key = make_step_key(
                rows, 1, static_cast<uint8_t>(head_path),
                static_cast<uint8_t>(rows > 1 ? models::StepKind::wide_verify
                                              : models::StepKind::linear_decode),
                flags);
            if (step_graphs_.contains(key)) return;
            const auto clear = [&] { reset_slot(0); };
            try {
                reset_slot(0);
                std::vector<int32_t> pages(static_cast<std::size_t>(need_pages));
                for (int p = 0; p < need_pages; ++p) pages[static_cast<std::size_t>(p)] = p;
                set_slot_pages(0, pages);
                const std::vector<int32_t> tokens(static_cast<std::size_t>(rows), 0);
                set_inputs(tokens, pos);
                if (device_handoff) stage_step_in(stream);
                if (weights_->embed_on_host) {
                    auto c = nn::Ctx::over(state_->decode_scratch.data(),
                                           state_->decode_scratch.capacity_bytes(), stream);
                    nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}
                        .forward_host(c, tokens, {state_->dev_embed_stage, rows, model_.hidden});
                }
                run_or_replay_step(key, !device_handoff, [&](nn::Ctx& c) {
                    emit_step_body(c, key, rows, pos, state_->step_in_dev->pos,
                                   state_->step_in_dev->tokens,
                                   weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                                   nullptr, 1, false, rows > 1, slots_.dev_block_tables,
                                   slots_.max_pages_per_slot, state_->dev_logits,
                                   state_->dev_y_final, 0, rec_taps ? state_->dev_taps : nullptr,
                                   nullptr);
                });
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };

        const auto warm_solo_for_row = [&](int rows, bool rec_taps) {
            warm_solo(rows, nn::HeadSamplePath::dense_logits, false, rec_taps, false);
            if (warm_sparse_dsa) {
                warm_solo(rows, nn::HeadSamplePath::dense_logits, true, rec_taps, false);
            }
            if (fast) {
                const nn::HeadSamplePath hp = nn::pick_head_path(nn::HeadSampleQuery{
                    .m = rows,
                    .top_k = 1,
                    .pruned_max_m = seppia::kernels::head::pruned::k_max_rows,
                    .pruned_max_k = seppia::kernels::head::pruned::k_max_top_k,
                    .has_pruned = true,
                });
                if (hp != nn::HeadSamplePath::dense_logits) {
                    warm_solo(rows, hp, false, rec_taps, false);
                    if (warm_sparse_dsa) warm_solo(rows, hp, true, rec_taps, false);
                    if (rows > 1 && rows <= k_max_decode_m && drafter_ &&
                        !weights_->embed_on_host) {
                        warm_solo(rows, hp, false, rec_taps, true);
                        if (warm_sparse_dsa) warm_solo(rows, hp, true, rec_taps, true);
                    }
                }
            }
        };

        warm_solo_for_row(1, false);
        if (taps) warm_solo_for_row(1, true);
        const int drafter_cap =
            (drafter_ && drafter_->max_verify_nodes() > 0)
                ? std::min(k_max_decode_m, drafter_->max_verify_nodes())
                : 0;
        const int bucket_cap =
            verify_row_buckets.empty() ? 0 : *std::ranges::max_element(verify_row_buckets);
        const int solo_cap = std::min(kv_.max_ctx, std::max(drafter_cap, bucket_cap));
        if (solo_cap > 1) {
            for (int rows : verify_widths_) {
                if (rows <= 1 || rows > solo_cap) continue;
                warm_solo_for_row(rows, false);
                if (taps) warm_solo_for_row(rows, true);
            }
        }
    });
}

}  // namespace seppia::models::nemochonk
