#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"
#include "models/common/hybrid.h"
#include "nn/embedding.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::muse_glimmer {
namespace {

constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;

StepHeadKind head_kind_from_sampler(const models::SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return StepHeadKind::pruned_topk;
    return StepHeadKind::dense_logits;
}

void record_slot_new_page(State& st, int slot_id, int logical_page, int phys_page) {
    if (slot_id < 0 || slot_id >= st.max_slots || logical_page < 0 ||
        logical_page >= st.max_pages_per_slot || phys_page < 0) {
        return;
    }
    auto& pages = st.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), 0);
    }
    pages[static_cast<std::size_t>(logical_page)] = phys_page;
}

}  // namespace

SlotSampleResult Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                             const uint32_t* bitmask_host,
                                             int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "muse_glimmer::sample_slot_logits: init_batch_pool not called");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "muse_glimmer::sample_slot_logits: invalid slot_id");
    const float* logits_dev =
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;
    return state_->batch_sampler.sample_single_logits(
        slot_id, logits_dev, model_.vocab_size, sampling, bitmask_host, bitmask_stride_words,
        stream_.get());
}

SlotSampleResult Runtime::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                            int64_t logits_stride_elems, int row_idx,
                                            const SlotSampling& sampling,
                                            const uint32_t* bitmask_host,
                                            int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "muse_glimmer::sample_logits_row: init_batch_pool not called");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "muse_glimmer::sample_logits_row: invalid slot_id");
    const float* base = logits_dev != nullptr ? logits_dev : state_->dev_batch_logits;
    const int64_t stride =
        logits_stride_elems > 0 ? logits_stride_elems : static_cast<int64_t>(model_.vocab_size);
    SEPPIA_CHECK(base != nullptr && row_idx >= 0,
                 "muse_glimmer::sample_logits_row: invalid logits");
    flush_pending_swa_if_needed(stream_.get());
    const float* logits_ptr =
        base + static_cast<std::size_t>(row_idx) * static_cast<std::size_t>(stride);
    return state_->batch_sampler.sample_single_logits(
        slot_id, logits_ptr, static_cast<int>(stride), sampling, bitmask_host, bitmask_stride_words,
        stream_.get());
}

BatchResult Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "muse_glimmer::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_swa_if_needed(stream);

    if (req.active_slots <= 0) {
        return BatchResult{};
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = pick_step_row_bucket(req_rows);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), state_->max_slots));
    SEPPIA_CHECK(req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= state_->batch_logits_rows,
                 "muse_glimmer::step_batch: bucket dimensions out of range");

    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            record_slot_new_page(*state_, si.slot_id, si.new_logical_page, si.new_page_id);
        }
        if (si.draft_tokens > 0) any_draft = true;
    }

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                state_->dev_batch_slot_trees != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    const bool use_dev_draft_trees = use_batch_tree && req.dev_drafts.use_trees &&
                                     req.dev_drafts.slot_trees_dev != nullptr;
    const bool use_dev_draft_linear = !use_batch_tree && !weights_->embed_on_host &&
                                      req.dev_drafts.tokens_dev != nullptr &&
                                      req.dev_drafts.stride_tokens > 0;

    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    effective_req.total_rows = exec_rows;

    const bool has_pruned = state_->pruned_unembed.ready && exec_rows <= k_max_step_rows;
    const models::SamplerGraphKey sk =
        state_->batch_sampler.select_graph_key(effective_req, has_pruned, false);
    const StepHeadKind head_kind = head_kind_from_sampler(sk);

    state_->batch_sampler.stage_request(effective_req, stream);
    kernels::attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                      state_->batch_sampler.slot_inputs_dev(), capture_slots,
                                      stream);

    int32_t* const host_toks = state_->host_batch_tokens_pinned;
    std::fill_n(host_toks, exec_rows, 0);
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= exec_rows) continue;
        host_toks[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - slot_idx;
        if (use_batch_tree && !req.slot_trees.empty() &&
            slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + si.draft_tokens);
            for (int j = 1; j < n_nodes; ++j) {
                if (si.offset_rows + j < exec_rows) {
                    host_toks[si.offset_rows + j] = ts.tokens[j];
                }
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int d = 0; d < si.draft_tokens; ++d) {
                const int r = si.offset_rows + 1 + d;
                if (r < exec_rows && draft_base + d >= 0 &&
                    draft_base + d < static_cast<int>(req.draft_token_ids.size())) {
                    host_toks[r] = req.draft_token_ids[static_cast<std::size_t>(draft_base + d)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, host_toks,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    if (use_batch_tree && (!req.slot_trees.empty() || !req.dev_drafts.use_trees)) {
        for (int slot_idx = 0; slot_idx < capture_slots; ++slot_idx) {
            if (slot_idx < req.active_slots &&
                slot_idx < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(slot_idx)].token_id;
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else if (slot_idx < req.active_slots) {
                const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, si.draft_tokens), kernels::k_max_tree_nodes));
                ts.tokens[0] = si.token_id;
                const int draft_base = si.offset_rows - slot_idx;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 >= 0 &&
                        draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else {
                state_->host_batch_slot_trees_pinned[slot_idx] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_batch_slot_trees, state_->host_batch_slot_trees_pinned,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    if (use_dev_draft_trees || use_dev_draft_linear) {
        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.active_rows = exec_rows;
        in.active_slots = req.active_slots;
        if (use_dev_draft_trees) {
            in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        } else {
            in.dev_draft_tokens = req.dev_drafts.tokens_dev;
            in.dev_draft_stride = req.dev_drafts.stride_tokens;
        }
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
        const StepInDev* in_dev = state_->step_io.in_mapped_dev();
        if (in_dev == nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->step_in_dev, &in, sizeof(StepInDev),
                                       cudaMemcpyHostToDevice, stream));
            in_dev = state_->step_in_dev;
        }
        if (use_dev_draft_trees) {
            hybrid_ops::patch_batch_tree_specs(
                state_->dev_batch_tokens, state_->dev_batch_slot_trees,
                state_->batch_sampler.slot_inputs_dev(), capture_slots,
                &in_dev->dev_draft_slot_trees, in_dev->draft_src_idx, exec_rows, stream);
        } else {
            hybrid_ops::patch_batch_draft_tokens(
                state_->dev_batch_tokens, state_->batch_sampler.draft_token_ids_dev_mut(),
                state_->batch_sampler.slot_inputs_dev(), capture_slots, &in_dev->dev_draft_tokens,
                &in_dev->dev_draft_stride, in_dev->draft_src_idx, exec_rows, stream);
        }
    }

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), weights_->arch.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(host_toks, static_cast<std::size_t>(exec_rows)),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, exec_rows, model_.hidden});
    }

    const bool defer_swa = any_draft;
    const bool record_dflash_taps =
        req.record_taps && num_taps_ > 0 && state_->dev_taps != nullptr;
    const kernels::TreeSpec* const trees_dev =
        use_batch_tree ? state_->dev_batch_slot_trees : nullptr;

    StepGraphKey key{};
    key.bucket_rows = bucket_rows;
    key.bucket_slots = static_cast<uint8_t>(capture_slots);
    key.head_kind = head_kind;
    key.step_kind = StepKind::batch_decode;
    key.flags = static_cast<uint16_t>(k_step_paged_kv) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                (sk.has_modifiers ? static_cast<uint16_t>(k_step_has_modifiers) : uint16_t{0}) |
                (sk.has_bitmask ? static_cast<uint16_t>(k_step_has_bitmask) : uint16_t{0}) |
                (defer_swa ? static_cast<uint16_t>(k_step_defer_swa) : uint16_t{0}) |
                (record_dflash_taps ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0}) |
                (use_batch_tree ? static_cast<uint16_t>(k_step_batch_tree) : uint16_t{0});
    key.kv_generation = state_->kv_generation;
    key.edit_plan_hash = edit_plan_.hash;

    const bool prev_graphs = graphs_enabled_;
    if (!req.allow_graph) {
        if (graphs_enabled_) {
            perf::state().note("batch_graph_bypass", "muse_glimmer: disabled by batch request");
        }
        graphs_enabled_ = false;
    }
    struct RestoreGraphs {
        bool& dst;
        bool val;
        ~RestoreGraphs() noexcept { dst = val; }
    } restore_graphs{graphs_enabled_, prev_graphs};

    const bool had_graph = step_graphs_.contains(key);
    run_or_replay_step(key, [&](nn::Ctx& c) {
        forward_step(c, key, exec_rows, 0, nullptr, state_->dev_batch_tokens,
                     weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                     state_->batch_sampler.slot_inputs_dev(), capture_slots, false, defer_swa,
                     state_->dev_block_tables, state_->max_pages_per_slot, state_->dev_batch_logits,
                     state_->dev_y_final, 0, record_dflash_taps ? state_->dev_taps : nullptr,
                     trees_dev);
    });
    const bool was_capture = graphs_enabled_ && !had_graph && step_graphs_.contains(key);
    if (use_batch_tree) {
        perf::state().record_batch_tree(graphs_enabled_ && step_graphs_.contains(key),
                                        graphs_enabled_ ? nullptr : "graphs_disabled", false);
    }

    if (head_kind == StepHeadKind::pruned_argmax) {
        state_->batch_sampler.emit_sample_argmax(state_->dev_argmax, effective_req, stream,
                                                 trees_dev);
    } else if (head_kind == StepHeadKind::pruned_topk) {
        state_->batch_sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                               k_graph_top_k, effective_req, stream, trees_dev);
    } else {
        state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                    effective_req, stream, sk.has_modifiers,
                                                    trees_dev);
    }

    if (state_->num_full > 0) {
        const ArchParams& arch = weights_->arch;
        const kernels::attn::GqaShape gshape{arch.q_heads, arch.kv_heads, arch.head_dim};
        if (!kv::is_sealed(state_->kv_fmt)) {
            if (use_batch_tree) {
                kernels::attn::GqaCompactKvSlots cargs{
                    .format = state_->kv_fmt,
                    .layers = state_->num_full,
                    .slots_dev = state_->batch_sampler.slot_inputs_dev(),
                    .slot_commits_dev = state_->batch_sampler.slot_tree_commits_dev(),
                    .bucket_slots = capture_slots,
                    .block_tables = state_->dev_block_tables,
                    .max_pages_per_slot = state_->max_pages_per_slot,
                    .k_page_stride_bytes = state_->kv_k_page_stride,
                    .v_page_stride_bytes = state_->kv_v_page_stride,
                    .aux_page_stride_bytes = state_->kv_aux_page_stride,
                    .shape = gshape,
                };
                std::copy_n(state_->kv_k, state_->num_full, cargs.k_cache);
                std::copy_n(state_->kv_v, state_->num_full, cargs.v_cache);
                std::copy_n(state_->kv_aux, state_->num_full, cargs.aux_cache);
                kernels::attn::gqa_compact_kv_slots(cargs, stream);
            }
        } else {
            static_assert(k_max_spec_verify_rows <=
                          kv::k_seal_eff_tail_tokens - kv::k_seal_block_tokens + 1);
            kernels::attn::GqaSealStepSlots seal{
                .format = state_->kv_fmt,
                .layers = state_->num_full,
                .slots_dev = state_->batch_sampler.slot_inputs_dev(),
                .slot_accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev(),
                .bucket_slots = capture_slots,
                .block_tables = state_->dev_block_tables,
                .max_pages_per_slot = state_->max_pages_per_slot,
                .k_page_stride_bytes = state_->kv_k_page_stride,
                .v_page_stride_bytes = state_->kv_v_page_stride,
                .aux_page_stride_bytes = state_->kv_aux_page_stride,
                .win_slot_stride_bytes = state_->win_slot_stride,
                .shape = gshape,
            };
            std::copy_n(state_->kv_k, state_->num_full, seal.k_cache);
            std::copy_n(state_->kv_v, state_->num_full, seal.v_cache);
            std::copy_n(state_->kv_aux, state_->num_full, seal.aux_cache);
            std::copy_n(state_->kv_k_win, state_->num_full, seal.k_win_base);
            std::copy_n(state_->kv_v_win, state_->num_full, seal.v_win_base);
            kernels::attn::gqa_seal_step_slots(seal, stream);

            kernels::attn::GqaSealCommitSlots commit{
                .layers = state_->num_full,
                .slots_dev = state_->batch_sampler.slot_inputs_dev(),
                .slot_accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev(),
                .slot_commits_dev =
                    use_batch_tree ? state_->batch_sampler.slot_tree_commits_dev() : nullptr,
                .bucket_slots = capture_slots,
                .sink_slot_stride_bytes = state_->sink_slot_stride,
                .win_slot_stride_bytes = state_->win_slot_stride,
                .shape = gshape,
            };
            std::copy_n(state_->seal_kv_stash.data(), state_->num_full, commit.seal_kv_stash);
            std::copy_n(state_->kv_k_sink, state_->num_full, commit.k_sink_base);
            std::copy_n(state_->kv_v_sink, state_->num_full, commit.v_sink_base);
            std::copy_n(state_->kv_k_win, state_->num_full, commit.k_win_base);
            std::copy_n(state_->kv_v_win, state_->num_full, commit.v_win_base);
            kernels::attn::gqa_seal_commit_slots(commit, stream);
        }
    }

    const float* const logits_for_logprobs =
        (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res = state_->batch_sampler.download_and_commit(
        effective_req, stream, logits_for_logprobs, model_.vocab_size);
    res.was_graph_capture = was_capture;
    if (record_dflash_taps) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_taps);
        res.tap_row_stride_elems = num_taps_ * model_.hidden;
    } else if (req.record_taps && state_->dev_y_final != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_y_final);
        res.tap_row_stride_elems = model_.hidden;
    }

    if (defer_swa) {
        state_->pending_swa.batch_active = true;
        state_->pending_swa.batch_bucket_slots = capture_slots;
        state_->pending_swa.batch_max_rows = exec_rows;
        for (int i = 0; i < capture_slots; ++i) {
            if (i < req.active_slots) {
                state_->pending_swa.batch_slots[static_cast<std::size_t>(i)] =
                    req.slots[static_cast<std::size_t>(i)];
                const int32_t acc =
                    i < static_cast<int>(res.slot_accepted_tokens.size())
                        ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                        : 0;
                state_->pending_swa.batch_accepted[static_cast<std::size_t>(i)] = acc;
                if (i < static_cast<int>(res.slot_tree_commits.size()) &&
                    res.slot_tree_commits[static_cast<std::size_t>(i)].count > 0) {
                    state_->pending_swa.batch_commits[static_cast<std::size_t>(i)] =
                        res.slot_tree_commits[static_cast<std::size_t>(i)];
                } else {
                    state_->pending_swa.batch_commits[static_cast<std::size_t>(i)] = {};
                }
            } else {
                state_->pending_swa.batch_slots[static_cast<std::size_t>(i)] = {};
                state_->pending_swa.batch_accepted[static_cast<std::size_t>(i)] = 0;
                state_->pending_swa.batch_commits[static_cast<std::size_t>(i)] = {};
            }
        }
    }

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= state_->max_slots) continue;
        const int32_t acc =
            i < static_cast<int>(res.slot_accepted_tokens.size())
                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                : 0;
        if (acc > 0) {
            state_->host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) state_->cur_pos = si.seq_tokens + acc;
        }
    }
    return res;
}

}  // namespace seppia::models::muse_glimmer
