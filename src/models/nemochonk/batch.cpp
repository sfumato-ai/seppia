#include "models/nemochonk/internal.h"

#include "core/check.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/pool.h"
#include "nn/dispatch.h"
#include "spec/plan/timing.h"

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

BatchSlotFlags record_batch_slot_pages(models::KvSlots& slots, const nn::BatchRequest& req,
                                       int indexer_budget) {
    BatchSlotFlags out{};
    for (int i = 0; i < req.active_slots; ++i) {
        const nn::SlotInput& si = req.slots[static_cast<std::size_t>(i)];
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

void finish_batch_gdp_and_positions(State& st, models::KvSlots& slots, moe::Spill* spill,
                                    const nn::BatchRequest& req, const nn::BatchOut& res,
                                    int capture_slots, int exec_rows, bool defer_gdp) {
    if (spill != nullptr && st.pending_spill_settle_rows > 0) {
        std::array<int32_t, nn::k_max_spec_verify_rows> acc_rows{};
        int acc_count = 0;
        for (int i = 0; i < req.active_slots; ++i) {
            const nn::SlotInput& si = req.slots[static_cast<std::size_t>(i)];
            if (si.slot_id < 0) continue;
            const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                    ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                    : 0;
            const int max_slot_rows = 1 + std::max(0, si.draft_tokens);
            const int n_acc = std::clamp<int>(acc, 0, max_slot_rows);
            for (int d = 0; d < n_acc && acc_count < nn::k_max_spec_verify_rows; ++d) {
                acc_rows[static_cast<std::size_t>(acc_count++)] = si.offset_rows + d;
            }
        }
        if (acc_count > 0) {
            spill->settle_accepted(
                std::span<const int32_t>(acc_rows.data(), static_cast<std::size_t>(acc_count)));
        } else {
            spill->settle_accepted(st.pending_spill_settle_rows);
        }
        st.pending_spill_settle_rows = 0;
    }
    if (defer_gdp) {
        std::array<seppia::kernels::SlotInput, nn::k_max_active_slots> b_slots{};
        std::array<int32_t, nn::k_max_active_slots> b_acc{};
        for (int i = 0; i < req.active_slots; ++i) {
            b_slots[static_cast<std::size_t>(i)] = req.slots[static_cast<std::size_t>(i)];
            b_acc[static_cast<std::size_t>(i)] =
                i < static_cast<int>(res.slot_accepted_tokens.size())
                    ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                    : 0;
        }
        const auto n = static_cast<std::size_t>(capture_slots);
        st.pending_gdp.arm_batch(
            0, capture_slots, req.active_slots, false, exec_rows,
            std::span<const seppia::kernels::SlotInput>(b_slots.data(), n),
            std::span<const int32_t>(b_acc.data(), n), {});
    }
    for (int i = 0; i < req.active_slots; ++i) {
        const nn::SlotInput& si = req.slots[static_cast<std::size_t>(i)];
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

constexpr int k_graph_top_k = seppia::kernels::head::pruned::k_max_top_k;

}  // namespace

nn::SlotSample Model::sample_logits(const SampleRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_logits: init_batch_pool not called");
    if (req.row_idx >= 0) {
        flush_pending_gdp_if_needed(stream_.get());
    }
    return sampler_.sample_row({
        .slot_id = req.slot_id,
        .max_slots = slots_.max_slots,
        .logits_dev = req.row_idx >= 0 ? req.logits_dev : state_->dev_batch_logits,
        .fallback_logits_dev =
            req.row_idx >= 0 ? state_->dev_batch_logits : state_->dev_logits,
        .logits_stride_elems =
            req.logits_stride_elems > 0 ? req.logits_stride_elems : model_.vocab_size,
        .row_idx = req.row_idx,
        .batch_rows = state_->batch_logits_rows,
        .sampling = req.sampling,
        .bitmask_host = req.bitmask_host,
        .bitmask_stride_words = req.bitmask_stride_words,
        .stream = stream_.get(),
    });
}

nn::BatchOut Model::step_batch(const nn::BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_gdp_if_needed(stream);
    if (req.active_slots <= 0) return nn::BatchOut{};

    models::BatchStepPlan plan = models::plan_batch_step(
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

    const bool has_pruned = pruned_head_.ready && exec_rows <= k_max_step_rows;
    const nn::SamplerGraphKey sk = sampler_.pick_graph_key(plan.effective_req, has_pruned, false);
    const nn::HeadSamplePath head_path = sk.head_path;

    sampler_.stage_request(plan.effective_req, stream);
    seppia::kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      sampler_.slot_inputs_dev(), capture_slots, stream);

    const models::BatchStepStage stage{
        .sampler = &sampler_,
        .stream = stream,
        .host_tokens_pinned = state_->host_batch_tokens_pinned,
        .dev_tokens = state_->dev_batch_tokens,
        .max_tree_nodes = k_nemochonk_max_tree_nodes,
    };
    models::stage_batch_step_inputs(plan, stage);
    models::emit_batch_step_patch(plan, stage);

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
    const nn::StepKey key = make_step_key(
        exec_rows, capture_slots, static_cast<uint8_t>(head_path),
        static_cast<uint8_t>(nn::StepKind::batch_verify), flags);

    if (!req.allow_graph && graphs_enabled_) {
        perf::state().note("batch_graph_bypass", "nemochonk: disabled by batch request");
    }

    auto emit_batch = [&](nn::Ctx& c) {
        emit_step_body(c, key, exec_rows, 0, nullptr, state_->dev_batch_tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                       sampler_.slot_inputs_dev(), capture_slots, false, defer_gdp,
                       slots_.dev_block_tables, slots_.max_pages_per_slot,
                       state_->dev_batch_logits, state_->dev_y_final, 0,
                       record_dflash_taps ? state_->dev_taps : nullptr, nullptr);
    };
    const cuda::GraphOutcome replay =
        run_step_graphed(key, req.allow_graph, false, emit_batch);

    nn::BatchOut res = models::finalize_batch_step(
        plan, sampler_, head_path, state_->dev_argmax, state_->dev_topk_ids,
        state_->dev_topk_vals, k_graph_top_k, state_->dev_batch_logits, model_.vocab_size,
        sk.has_modifiers, nullptr, stream);
    models::commit_gqa_batch(make_gqa_commit_target(), sampler_.slot_inputs_dev(),
                           sampler_.slot_accepted_tokens_dev(), nullptr, capture_slots, false,
                           slots_.dev_block_tables, slots_.max_pages_per_slot, stream);

    res.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
    models::attach_batch_taps(res, req.record_taps, record_dflash_taps ? state_->dev_taps : nullptr,
                              record_dflash_taps ? num_taps_ : 0, state_->dev_y_final,
                              model_.hidden);
    finish_batch_gdp_and_positions(*state_, slots_, weights_->spill_moe.get(), req, res,
                                   capture_slots, exec_rows, defer_gdp);
    if (kv_.resident.is_active()) kv_.resident.poll_stats(stream);
    moe_tier_.refresh_stats();
    return res;
}

void Model::warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                        std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;

    const bool fast = pruned_head_.ready;
    const bool taps = drafter_ && num_taps_ > 0 && state_->dev_taps;
    const bool supports_tree =
        fast && taps && drafter_ != nullptr && drafter_->caps().supports_tree &&
        weights_->moe_host_layers == 0 && !weights_->embed_on_host &&
        state_->dev_tree_spec != nullptr && state_->dev_tree_commit != nullptr &&
        state_->dev_tree_emitted != nullptr && state_->dev_taps_compact != nullptr;
    const bool warm_sparse_dsa =
        model_.indexer_budget > 0 && kv_.max_ctx > model_.indexer_budget;
    const Stream stream = stream_.get();
    models::WarmFlags warm_flags = k_base_warm_flags;
    if (graphs_enabled_) warm_flags |= models::k_warm_graphs_enabled;
    if (state_->batch_pool_initialized) warm_flags |= models::k_warm_pool_ready;
    if (fast) warm_flags |= models::k_warm_fast_head;
    if (taps) warm_flags |= models::k_warm_record_taps;
    const bool has_suffix = models::has_suffix_drafter(cfg_.profile.drafter, drafter_);
    if (has_suffix) warm_flags |= models::k_warm_suffix_burst;

    const int mtp_warm_plans =
        (drafter_ != nullptr && drafter_->caps().kind == spec::Kind::mtp && warm_sparse_dsa)
            ? dsa_mtp_warm_plan_count(kv_.max_ctx, model_.indexer_budget)
            : 1;
    const int fitted_verify_rows = batch_spec().max_spec_verify_rows;
    const mem::WarmGraphProfile profile = warm_graph_profile({
        .fast_head = fast,
        .has_drafter = drafter_ != nullptr,
        .record_taps = taps,
        .use_trees = supports_tree,
        .has_sparse_attn = warm_sparse_dsa,
        .drafter_warm_plans = mtp_warm_plans,
    });
    const mem::PoolConfig pool_cfg{
        .max_slots = std::max(1, slots_.max_slots),
        .max_spec_verify_rows = fitted_verify_rows,
        .suffix_slots = has_suffix ? 1 : 0,
    };
    const bool has_dual_dispatch = weights_ != nullptr && weights_->moe_cache.has_planes();
    const std::size_t need_entries = mem::step_graph_cache_capacity(
        mem::count_warm_graphs(profile, pool_cfg, drafter_ != nullptr,
                               {.embed_on_host = weights_ != nullptr && weights_->embed_on_host,
                                .kv_is_sealed = kv::is_sealed(kv_.format)}),
        has_dual_dispatch);
    if (need_entries > step_graphs_.max_entries()) {
        step_graphs_.set_max_entries(need_entries);
    }
    const models::WarmGraphPlan plan{
        .flags = warm_flags,
        .max_slots = slots_.max_slots,
        .max_verify_rows = fitted_verify_rows,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
    };
    const auto extra_warm = [&] {
        const auto warm_sparse_batch = [&](int first_slot, int slots, int rows,
                                           models::WarmHead head, bool rec_taps,
                                           bool force_verify = false) {
            if (!warm_sparse_dsa || slots < 1 || first_slot < 0 ||
                first_slot + slots > slots_.max_slots) {
                return;
            }
            if (kv_.page_tokens <= 0 || kv_.mapped_pages <= 0) return;
            const int active_slots =
                (force_verify && rows == slots && slots >= 2) ? (slots - 1) : slots;
            const int seq_tokens = model_.indexer_budget;
            const int max_count = rows / active_slots + (rows % active_slots != 0 ? 1 : 0);
            if (seq_tokens + max_count > kv_.max_ctx) return;
            const int shared_pages = seq_tokens / kv_.page_tokens;
            int total_write_pages = 0;
            for (int i = 0; i < active_slots; ++i) {
                const int count = rows / active_slots + (i < rows % active_slots ? 1 : 0);
                const int slot_pages_n = math::ceil_div(seq_tokens + count, kv_.page_tokens);
                total_write_pages += std::max(0, slot_pages_n - shared_pages);
            }
            if (total_write_pages <= 0 || total_write_pages > kv_.mapped_pages) return;
            const int read_pool = kv_.mapped_pages - total_write_pages;
            const int read_mod = read_pool > 0 ? read_pool : kv_.mapped_pages;

            const auto clear = [&] {
                for (int i = 0; i < active_slots; ++i) reset_slot(first_slot + i);
            };
            try {
                std::vector<nn::SlotInput> inputs(static_cast<std::size_t>(active_slots));
                int offset = 0;
                int write_page_cursor = read_pool;
                for (int i = 0; i < active_slots; ++i) {
                    const int sid = first_slot + i;
                    const int count = rows / active_slots + (i < rows % active_slots ? 1 : 0);
                    const int slot_pages_n = math::ceil_div(seq_tokens + count, kv_.page_tokens);
                    std::vector<int32_t> pages(static_cast<std::size_t>(slot_pages_n));
                    for (int p = 0; p < std::min(shared_pages, slot_pages_n); ++p) {
                        pages[static_cast<std::size_t>(p)] = p % read_mod;
                    }
                    for (int p = shared_pages; p < slot_pages_n; ++p) {
                        pages[static_cast<std::size_t>(p)] = write_page_cursor++;
                    }
                    reset_slot(sid);
                    set_slot_pages(sid, pages);
                    inputs[static_cast<std::size_t>(i)] = {
                        .slot_id = sid,
                        .seq_tokens = seq_tokens,
                        .draft_tokens = count - 1,
                        .offset_rows = offset,
                    };
                    offset += count;
                }
                const bool masked = (head == models::WarmHead::masked);
                const int stride = masked ? math::ceil_div(model_.vocab_size, 32) : 0;
                std::vector<uint32_t> masks(
                    static_cast<std::size_t>(active_slots) * static_cast<std::size_t>(stride),
                    ~uint32_t{0});
                std::vector<nn::SlotSampling> sampling(static_cast<std::size_t>(active_slots));
                const std::vector<int32_t> drafts(static_cast<std::size_t>(rows - active_slots), 0);
                for (int i = 0; i < active_slots; ++i) {
                    if (head == models::WarmHead::greedy || masked) {
                        sampling[static_cast<std::size_t>(i)].params.temperature = 0.0f;
                    }
                    if (head == models::WarmHead::topk) {
                        sampling[static_cast<std::size_t>(i)].params.top_k =
                            seppia::kernels::head::pruned::k_max_top_k;
                    }
                    sampling[static_cast<std::size_t>(i)].has_bitmask = masked;
                }
                const nn::BatchOut result = step_batch({
                    .bucket_slots = slots,
                    .verify_bucket_rows = (rows > slots || force_verify) ? rows : 0,
                    .active_slots = active_slots,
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
                                        [](auto e) { return e != nn::SlotError::none; })) {
                    throw std::runtime_error("invalid sparse decode result during graph warmup");
                }
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };

        if (warm_sparse_dsa) {
            const auto emit_sparse = [&](const mem::WarmBatch& b) {
                warm_sparse_batch(b.first_slot, b.slots, b.rows, b.head, b.record_taps,
                                  b.force_verify);
            };
            mem::for_each_warm_graph(plan, slot_buckets, verify_row_buckets, emit_sparse);
        }

        const bool warm_solo_verify = drafter_ != nullptr && !verify_row_buckets.empty();
        const int drafter_cap =
            (warm_solo_verify && drafter_->caps().max_verify_nodes > 0)
                ? std::min(k_max_decode_m, drafter_->caps().max_verify_nodes)
                : 0;
        const int bucket_cap =
            verify_row_buckets.empty() ? 0 : *std::ranges::max_element(verify_row_buckets);
        const int solo_cap = verify_row_buckets.empty()
                                 ? 1
                                 : std::min(kv_.max_ctx, std::max(drafter_cap, bucket_cap));
        int wide_cap = std::min(kv_.max_ctx, k_max_wide_verify_m);
        if (solo_cap > 1 && !fast && !kv::is_sealed(kv_.format) && wide_cap > k_max_decode_m) {
            wide_cap = std::min(wide_cap, ensure_wide_verify_ready(wide_cap));
        }

        const SoloWarmConfig solo_cfg{
            .fast_head = fast,
            .has_drafter = warm_solo_verify,
            .has_taps = taps,
            .supports_tree = supports_tree,
            .warm_sparse_dsa = warm_sparse_dsa,
            .embed_on_host = weights_->embed_on_host,
            .kv_is_sealed = kv::is_sealed(kv_.format),
            .solo_cap = solo_cap,
            .wide_cap = wide_cap,
            .max_ctx = kv_.max_ctx,
        };
        const auto run_solo_spec = [&](const SoloWarmSpec& sp) {
            if (kv_.page_tokens <= 0 || kv_.mapped_pages <= 0) return;
            const int pos = sp.sparse_dsa ? model_.indexer_budget : 0;
            if (pos + sp.rows > kv_.max_ctx) return;
            const int shared_pages = pos / kv_.page_tokens;
            const int need_pages = math::ceil_div(pos + sp.rows, kv_.page_tokens);
            const int write_pages = need_pages - shared_pages;
            if (write_pages <= 0 || write_pages > kv_.mapped_pages) return;
            const int read_pool = kv_.mapped_pages - write_pages;
            const int read_mod = read_pool > 0 ? read_pool : kv_.mapped_pages;
            const uint8_t flags = make_solo_step_flags(
                true, sp.sparse_dsa, edit_plan_.is_active(), sp.rows, sp.record_taps, sp.is_tree,
                sp.is_device_handoff);
            const nn::StepKey key = make_step_key(
                sp.rows, 1, static_cast<uint8_t>(sp.head_path),
                static_cast<uint8_t>(sp.rows > 1 ? nn::StepKind::wide_verify
                                                 : nn::StepKind::linear_decode),
                flags);
            if (step_graphs_.contains(key)) return;
            float* const logits_dst =
                solo_logits_dst(sp.rows, sp.head_path == nn::HeadSamplePath::dense_logits);
            const auto clear = [&] { reset_slot(0); };
            try {
                reset_slot(0);
                std::vector<int32_t> pages(static_cast<std::size_t>(need_pages));
                for (int p = 0; p < std::min(shared_pages, need_pages); ++p) {
                    pages[static_cast<std::size_t>(p)] = p % read_mod;
                }
                for (int p = shared_pages; p < need_pages; ++p) {
                    pages[static_cast<std::size_t>(p)] = read_pool + (p - shared_pages);
                }
                set_slot_pages(0, pages);
                const std::vector<int32_t> tokens(static_cast<std::size_t>(sp.rows), 0);
                set_inputs(tokens, pos);
                if (sp.is_device_handoff) stage_step_in(stream);
                if (sp.is_tree) {
                    const auto proposal = seppia::kernels::make_linear_tree_spec(sp.rows);
                    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, &proposal, sizeof(proposal),
                                               cudaMemcpyHostToDevice, stream));
                }
                if (weights_->embed_on_host) {
                    auto c = nn::Ctx::over(state_->decode_scratch.data(),
                                           state_->decode_scratch.capacity_bytes(), stream);
                    nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}
                        .forward_host(c, tokens, {state_->dev_embed_stage, sp.rows, model_.hidden});
                }
                const int32_t* const tok_dev =
                    sp.is_tree ? state_->dev_tree_spec->tokens : state_->step_in_dev->tokens;
                auto emit_warm = [&](nn::Ctx& c) {
                    emit_step_body(c, key, sp.rows, pos, state_->step_in_dev->pos, tok_dev,
                                   weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                                   nullptr, 1, false, sp.rows > 1, slots_.dev_block_tables,
                                   slots_.max_pages_per_slot, logits_dst, state_->dev_y_final, 0,
                                   sp.record_taps ? state_->dev_taps : nullptr,
                                   sp.is_tree ? state_->dev_tree_spec : nullptr);
                };
                (void)run_step_graphed(key, true, !sp.is_device_handoff, emit_warm);
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };
        for_each_solo_warm_spec(solo_cfg, run_solo_spec);
    };
    models::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets,
                                extra_warm);
}

}  // namespace seppia::models::nemochonk
