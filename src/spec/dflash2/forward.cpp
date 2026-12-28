#include "spec/dflash2/internal.h"

#include "mem/admission.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "spec/suffix.h"
#include "spec/suffix_hybrid.h"
#include "nn/ctx.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::spec::dflash2 {

int DFlash2::resolved_tree_target_nodes() const noexcept {
    if (tree_target_nodes_ >= 4) {
        return std::clamp(static_cast<int>(tree_target_nodes_), 4,
                          seppia::kernels::k_max_tree_nodes);
    }
    const int fallback = (max_verify_nodes_ >= 4) ? max_verify_nodes_ : cfg_.block_size;
    return std::clamp(fallback, 4, seppia::kernels::k_max_tree_nodes);
}

int DFlash2::resolved_tree_evict_nodes(int target_nodes) const noexcept {
    if (tree_evict_nodes_ >= 4 && tree_evict_nodes_ < target_nodes) {
        return static_cast<int>(tree_evict_nodes_);
    }
    return 0;
}

draft::Proposal DFlash2::make_proposal(bool stochastic) const noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = params_dev_->draft_tokens;
    p.confidences_dev = (min_confidence_ > 0.0f) ? params_dev_->draft_confidences : nullptr;
    p.count_dev = &params_dev_->draft_count;
    p.max_tokens = max_tokens_;
    p.host_count = -1;
    if (tree_mode_ && supports_tree_mode() && params_dev_ != nullptr) {
        const int target_nodes = resolved_tree_target_nodes();
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_evict_dev = (resolved_tree_evict_nodes(target_nodes) >= 4)
                                    ? &params_dev_->tree_spec_evict
                                    : nullptr;
        p.tree_meta_dev = &params_dev_->tree_meta;
        p.host_count = target_nodes - 1;
    } else if (stochastic && params_dev_ != nullptr) {
        p.sparse_ids_dev = params_dev_->sparse_ids;
        p.sparse_probs_dev = params_dev_->sparse_probs;
        p.sparse_stride_elems = k_max_top_k;
        p.sparse_k_elems = cfg_.selector_top_k;
    }
    return p;
}

draft::Proposal DFlash2::proposal_buffers() const noexcept { return make_proposal(false); }


void DFlash2::observe_tokens(std::span<const int32_t> tokens) noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int key_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const int special_cut = exl3_strip_mode_
                                ? pinned_tail_begin_
                                : ((valid_vocab_ > 512) ? (valid_vocab_ - 512) : valid_vocab_);
    const int ring_mask =
        (exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots) - 1;
    for (int32_t raw_id : tokens) {
        const int32_t id = spec::sanitize_token_id(raw_id, cfg_.mask_token_id);
        if (id < 0 || id >= valid_vocab_) continue;
        const int32_t key = exl3_strip_mode_ ? (id >> 7) : id;
        if (key < 0 || key >= key_limit) continue;
        const bool is_special = (key >= special_cut);
        const int slot_bit_pos = win_pos_;
        if (!is_special) {
            win_pos_ = (win_pos_ + 1) & 31;
            if (obs_count_ < 32) ++obs_count_;
        }
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            bool covered = exl3_strip_mode_
                               ? ((key < st.prefix_strips) || (key >= pinned_tail_begin_))
                               : (key < st.hot_offset);
            if (!covered) {
                const uint8_t bit = static_cast<uint8_t>(1u << t);
                covered = (hot_mask_[static_cast<std::size_t>(key)] & bit) != 0u;
                if (!covered) {
                    const int cur = hot_cursor_[static_cast<std::size_t>(t)];
                    const int32_t evicted =
                        hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)];
                    if (evicted >= 0 && evicted < key_limit) {
                        hot_mask_[static_cast<std::size_t>(evicted)] &= static_cast<uint8_t>(~bit);
                    }
                    hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)] = key;
                    hot_mask_[static_cast<std::size_t>(key)] |= bit;
                    hot_cursor_[static_cast<std::size_t>(t)] = (cur + 1) & ring_mask;
                    ++hot_gen_[static_cast<std::size_t>(t)];
                }
            }
            if (!is_special) {
                const uint32_t slot_bit = uint32_t{1} << slot_bit_pos;
                if (covered) miss_mask_[static_cast<std::size_t>(t)] &= ~slot_bit;
                else miss_mask_[static_cast<std::size_t>(t)] |= slot_bit;
            }
        }
    }

    int chosen = 0;
    if (obs_count_ >= 16) {
        for (int t = 0; t < pruned_tiers; ++t) {
            const int misses = std::popcount(miss_mask_[static_cast<std::size_t>(t)]);
            if (misses * 16 > obs_count_) chosen = t + 1;
            else break;
        }
    }
    active_tier_ = chosen;
}

void DFlash2::sync_active_shortlist(Stream stream) {
    if (num_tiers_ <= 1) return;
    const int t = active_tier_;
    if (t >= num_tiers_ - 1) return;
    ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
    if (st.synced_gen == hot_gen_[static_cast<std::size_t>(t)]) return;
    auto wait_slot = [&](std::size_t slot_idx) {
        if (shortlist_h2d_inflight_[slot_idx] && shortlist_h2d_ev_[slot_idx]) {
            cuda::sync_stage(shortlist_h2d_ev_[slot_idx]);
            shortlist_h2d_inflight_[slot_idx] = false;
        }
    };
    auto record_slot = [&](std::size_t slot_idx) {
        if (!shortlist_h2d_ev_[slot_idx]) {
            shortlist_h2d_ev_[slot_idx] = cuda::Event::create(cudaEventDisableTiming);
        }
        try {
            shortlist_h2d_ev_[slot_idx].record(stream);
            shortlist_h2d_inflight_[slot_idx] = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            shortlist_h2d_inflight_[slot_idx] = false;
            throw;
        }
    };
    if (exl3_strip_mode_) {
        if (st.strip_map_dev == nullptr) return;
        const int pruned_tiers = num_tiers_ - 1;
        const std::size_t slot_idx =
            static_cast<std::size_t>(shortlist_pin_phase_ * pruned_tiers + t);
        shortlist_pin_phase_ ^= 1;
        wait_slot(slot_idx);
        auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                    slot_idx * k_exl3_shortlist_hot_strips;
        std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                    static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(
            st.strip_map_dev + st.hot_offset, pin,
            static_cast<std::size_t>(k_exl3_shortlist_hot_strips) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
        record_slot(slot_idx);
        st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
        return;
    }
    if (st.row_map_dev == nullptr) return;
    const std::size_t slot_idx = static_cast<std::size_t>(t);
    wait_slot(slot_idx);
    auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                slot_idx * k_shortlist_hot_slots;
    std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.row_map_dev + st.hot_offset, pin,
                               static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    record_slot(slot_idx);
    st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
}

void DFlash2::reset_staged_embed_anchors(Stream stream) {
    if (!embed_on_host_ || staged_embed_slot_count_ <= 0 || staged_embed_block_tokens_ <= 0) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                           static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
    auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    for (int prev_index = 1; prev_index < staged_embed_slot_count_; ++prev_index) {
        const int old_row = prev_index * staged_embed_block_tokens_;
        if (old_row < stage_rows) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(old_row) * row_bytes,
                                       mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
    staged_embed_slot_count_ = 0;
    staged_embed_block_tokens_ = 0;
}


void DFlash2::commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos,
                               Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const bool use_preproj = (taps_bf16_dev != nullptr && preprojected_taps_dev_ == taps_bf16_dev &&
                              rows > 0 && rows <= preprojected_rows_ && rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    const int preproj_idx_count = preprojected_row_index_count_;
    const auto preproj_indices = preprojected_row_indices_;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr, "dflash2::commit_taps: null taps");
    SEPPIA_CHECK(start_pos >= 0, "dflash2::commit_taps: negative start_pos");

    if (use_preproj) {
        if (preproj_idx_count == rows) {
            std::array<BatchCommitSegment, k_max_block_size> segs{};
            int seg_count = 0;
            int max_row_end = 0;
            for (int i = 0; i < rows; ) {
                const int row_start = static_cast<int>(preproj_indices[static_cast<std::size_t>(i)]);
                int run_len = 1;
                while (i + run_len < rows &&
                       static_cast<int>(preproj_indices[static_cast<std::size_t>(i + run_len)]) ==
                           row_start + run_len) {
                    ++run_len;
                }
                segs[static_cast<std::size_t>(seg_count++)] =
                    BatchCommitSegment{0, row_start, run_len, static_cast<int64_t>(start_pos + i)};
                max_row_end = std::max(max_row_end, row_start + run_len);
                i += run_len;
            }
            store_preprojected_commit_rings(
                std::span<const BatchCommitSegment>(segs.data(),
                                                    static_cast<std::size_t>(seg_count)),
                max_row_end, stream);
        } else {
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store(
                    kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), ly.k_ring,
                    ly.v_ring, rows, cfg_.num_kv_heads,
                    cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta, nullptr,
                    static_cast<int64_t>(start_pos),
                    layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
            }
        }
        length_ = start_pos + rows;
        return;
    }

    const std::size_t tap_stride =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    if (use_cuda_graphs_ && solo_graphs_armed_ && rows <= cfg_.block_size && rows <= ring_slots_) {
        CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, taps_bf16_dev,
                                   static_cast<std::size_t>(rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos), stream);
        launch_commit_graph(rows, stream);
        length_ = start_pos + rows;
        return;
    }

    int skip = 0;
    if (rows > ring_slots_) skip = rows - ring_slots_;
    const auto* base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);

    auto replay_small_graphed = [&](int off_start, int count) {
        for (int s = 0; s < count; s += cfg_.block_size) {
            const int n = std::min(cfg_.block_size, count - s);
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_,
                base + static_cast<std::size_t>(off_start + s) * tap_stride,
                static_cast<std::size_t>(n) * tap_stride * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
            kernels::set_commit_pos(params_dev_, static_cast<int64_t>(start_pos + off_start + s),
                                    stream);
            launch_commit_graph(n, stream);
        }
    };

    constexpr int k_small_graph_commit_max_rows = 64;
    for (int off = skip; off < rows; off += k_ctx_chunk_rows) {
        const int n = std::min(k_ctx_chunk_rows, rows - off);
        if (use_cuda_graphs_ && solo_graphs_armed_ && n <= k_small_graph_commit_max_rows) {
            replay_small_graphed(off, n);
            continue;
        }
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_commit(c, base + static_cast<std::size_t>(off) * tap_stride, n, nullptr,
                   static_cast<int64_t>(start_pos + off));
    }
    length_ = start_pos + rows;
}

void DFlash2::launch_draft(int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                           float temperature, uint64_t seed, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const float raw_temp = (temperature > 0.0f) ? temperature : 0.0f;
    if (embed_on_host_) {
        SEPPIA_CHECK(anchor_dev == nullptr, "dflash2: host embedding requires host anchor token");
        reset_staged_embed_anchors(stream);
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                 static_cast<std::size_t>(anchor_token) * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                                   stream));
    }
    const bool use_tree = tree_mode_ && supports_tree_mode();
    const int target_nodes = use_tree ? resolved_tree_target_nodes() : 0;
    const int evict_nodes = use_tree ? resolved_tree_evict_nodes(target_nodes) : 0;
    sync_active_shortlist(stream);
    const SuffixHint hint = suffix_hint_;
    suffix_hint_ = {};
    kernels::set_params(params_dev_, anchor_token, anchor_dev, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(token_pos), raw_temp, stream, sampling_top_k_,
                        sampling_top_p_, seed, use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                        tree_max_width_, hint, 0, cfg_.vocab_size, target_nodes, evict_nodes);
    if (use_tree) {
        const int max_nodes_tier = (target_nodes <= 16) ? 0 : 1;
        if (use_cuda_graphs_ && solo_graphs_armed_) {
            launch_tree_graph(max_nodes_tier, target_nodes, stream);
        } else {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
            run_draft_pass(c, active_tier_, true, 0, 0, target_nodes);
        }
    } else if (use_cuda_graphs_ && solo_graphs_armed_) {
        launch_draft_graph(stream);
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(c, active_tier_, false);
    }
}

void DFlash2::clear_caches() {
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        cuda::sync_download(batch_draft_done_);
        batch_pending_slots_ = 0;
    }
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    if (activity_armed_ && activity_done_) {
        cuda::sync_setup(activity_done_);
        activity_armed_ = false;
    }
    graphs_.clear(trim_stream_.get());
    graph_ready_ = false;
    tree_graph_ready_.fill(false);
}

void DFlash2::launch_commit_graph(int rows, Stream stream) {
    auto emit_eager = [&]() {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                                  {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_commit(c, commit_taps_stage_dev_, rows, &params_dev_->commit_start_pos, 0);
    };
    const DFlashGraphKey key{.kind = DFlashGraphKind::solo_commit, .rows = rows};
    const auto replay = models::capture_or_replay(graphs_, key, stream, emit_eager);
    if (replay.status == models::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "commit_fallback");
        emit_eager();
    }
}

void DFlash2::launch_draft_graph(Stream stream) {
    auto emit_eager = [&]() {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                                  {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(c, active_tier_, false);
    };
    const DFlashGraphKey key{.kind = DFlashGraphKind::solo_draft, .tier_idx = active_tier_};
    const auto replay = models::capture_or_replay(graphs_, key, stream, emit_eager);
    if (replay.status == models::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "draft_fallback");
        emit_eager();
    }
}

void DFlash2::launch_tree_graph(int max_nodes_tier, int target_nodes, Stream stream) {
    const int tier_idx = (max_nodes_tier > 0) ? 1 : 0;
    const int tier_nodes = (tier_idx == 0) ? 16 : seppia::kernels::k_max_tree_nodes;
    const DFlashGraphKey key{
        .kind = DFlashGraphKind::solo_tree, .tier_idx = active_tier_, .target_nodes = tier_nodes};
    const auto replay = models::capture_or_replay(graphs_, key, stream, [this, stream, tier_nodes]() {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                                  {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(c, active_tier_, true, 0, 0, tier_nodes);
    });
    if (replay.status == models::GraphReplay::fallback) {
        perf::state().note("dflash2_graph_recapture_eager",
                           replay.error ? replay.error : "tree_fallback");
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                                  {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(c, active_tier_, true, 0, 0, target_nodes);
    }
}

void DFlash2::rebuild_hot_mask() noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    std::fill(hot_mask_.begin(), hot_mask_.end(), uint8_t{0});
    for (int t = 0; t < pruned_tiers; ++t) {
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        const auto& ring = hot_ring_[static_cast<std::size_t>(t)];
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ring[static_cast<std::size_t>(s)];
            if (id >= 0 && id < id_limit) {
                hot_mask_[static_cast<std::size_t>(id)] |= bit;
            }
        }
        ++hot_gen_[static_cast<std::size_t>(t)];
    }
}

void DFlash2::reset(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    length_ = 0;
    suffix_hint_ = {};
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    has_checkpoint_ = false;
    obs_count_ = 0;
    win_pos_ = 0;
    miss_mask_.fill(0u);
    active_tier_ = 0;
    if (num_tiers_ > 1) {
        const int pruned_tiers = num_tiers_ - 1;
        const int hot_slots =
            exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            const int base = exl3_strip_mode_ ? st.prefix_strips : st.hot_offset;
            for (int s = 0; s < hot_slots; ++s) {
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = base + s;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
        }
        rebuild_hot_mask();
    }
    CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
}

void DFlash2::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (tokens.empty()) return;
    observe_tokens(tokens);
    if (taps_bf16_dev == nullptr) return;
    commit_taps_only(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

draft::Proposal DFlash2::propose(int32_t anchor_token, int token_pos, float temperature,
                                 uint64_t seed, Stream stream) {
    const int32_t safe_anchor = spec::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                 "dflash2::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "dflash2::propose: negative token_pos");
    const std::array<int32_t, 1> anchor_arr{safe_anchor};
    observe_tokens(anchor_arr);
    launch_draft(safe_anchor, nullptr, token_pos, temperature, seed, stream);
    return make_proposal(temperature > 0.0f);
}

draft::Proposal DFlash2::advance(std::span<const int32_t> verified_tokens,
                                 const int32_t* verified_tokens_dev,
                                 const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "dflash2::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "dflash2::advance: first_verified_pos must be >= 1");

    observe_tokens(verified_tokens);

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);

    if (verified_taps_bf16_dev == nullptr) {
        preprojected_taps_dev_ = nullptr;
        preprojected_rows_ = 0;
        preprojected_row_index_count_ = 0;
        length_ = next_pos;
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                         stream);
        } else {
            const int32_t safe_anchor =
                spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
        }
        return make_proposal(temperature > 0.0f);
    }

    const bool use_preproj = (preprojected_taps_dev_ == verified_taps_bf16_dev &&
                              commit_rows <= preprojected_rows_ && commit_rows <= ring_slots_ &&
                              ctx_kv_proj_dev_ != nullptr);
    if (use_preproj) {
        commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                         stream);
        } else {
            const int32_t safe_anchor =
                spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
        }
        return make_proposal(temperature > 0.0f);
    }
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;

    if (use_cuda_graphs_ && solo_graphs_armed_ && commit_rows <= cfg_.block_size &&
        commit_rows <= ring_slots_) {
        const bool use_tree = tree_mode_ && supports_tree_mode();
        const int target_nodes = use_tree ? resolved_tree_target_nodes() : 0;
        const int evict_nodes = use_tree ? resolved_tree_evict_nodes(target_nodes) : 0;
        const float raw_temp = (temperature > 0.0f) ? temperature : 0.0f;
        const SuffixHint hint = suffix_hint_;
        suffix_hint_ = {};
        const std::size_t tap_stride =
            static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
        CUDA_CHECK(cudaMemcpyAsync(commit_taps_stage_dev_, verified_taps_bf16_dev,
                                   static_cast<std::size_t>(commit_rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            kernels::set_advance_params(params_dev_, 0, verified_tokens_dev + (commit_rows - 1),
                                        cfg_.mask_token_id, cfg_.block_size,
                                        static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), raw_temp, stream,
                                        sampling_top_k_, sampling_top_p_, seed,
                                        use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                                        tree_max_width_, hint, 0, cfg_.vocab_size, target_nodes,
                                        evict_nodes);
        } else {
            const int32_t safe_anchor = spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            if (embed_on_host_) {
                reset_staged_embed_anchors(stream);
                const std::size_t row_bytes =
                    static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
                const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                         static_cast<std::size_t>(safe_anchor) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
            kernels::set_advance_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id,
                                        cfg_.block_size, static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), raw_temp, stream,
                                        sampling_top_k_, sampling_top_p_, seed,
                                        use_tree ? tree_temp_ : 0.0f, tree_depth_decay_,
                                        tree_max_width_, hint, 0, cfg_.vocab_size, target_nodes,
                                        evict_nodes);
        }
        sync_active_shortlist(stream);
        launch_commit_graph(commit_rows, stream);
        if (use_tree) {
            const int max_nodes_tier = (target_nodes <= 16) ? 0 : 1;
            launch_tree_graph(max_nodes_tier, target_nodes, stream);
        } else {
            launch_draft_graph(stream);
        }
        length_ = next_pos;
        return make_proposal(raw_temp > 0.0f);
    }

    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
    if (verified_tokens_dev != nullptr && !embed_on_host_) {
        launch_draft(0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                     stream);
    } else {
        const int32_t safe_anchor = spec::sanitize_token_id(verified_tokens.back(), cfg_.mask_token_id);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                     "dflash2::advance: anchor out of range");
        launch_draft(safe_anchor, nullptr, next_pos, temperature, seed, stream);
    }
    return make_proposal(temperature > 0.0f);
}

void DFlash2::finish_round(std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) {
    (void)accepted_tokens_dev;
    SEPPIA_CHECK(first_accepted_pos >= 1, "dflash2::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "dflash2::finish_round: null verified taps");
    if (!accepted_tokens.empty()) observe_tokens(accepted_tokens);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

draft::Proposal DFlash2::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const int count = std::min(static_cast<int>(tokens.size()), max_tokens_);
    kernels::override_draft_tokens(params_dev_, tokens.data(), count, stream);
    draft::Proposal p = make_proposal(false);
    p.tree_spec_dev = nullptr;
    p.tree_spec_evict_dev = nullptr;
    p.tree_meta_dev = nullptr;
    p.count_dev = nullptr;
    p.host_count = count;
    return p;
}

int DFlash2::cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset,
                                  float temperature, uint64_t seed, std::span<int32_t> out_tokens,
                                  std::span<float> out_confs, Stream stream) {
    if (params_dev_ == nullptr || cascade_io_pinned_.data() == nullptr || base_pos < 0 ||
        rope_offset <= 0 || out_tokens.empty() || out_confs.empty()) {
        return 0;
    }
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const int32_t safe_anchor = spec::sanitize_token_id(anchor_token, cfg_.mask_token_id);
    if (safe_anchor < 0 || safe_anchor >= cfg_.vocab_size) return 0;
    const float raw_temp = (temperature > 0.0f) ? temperature : 0.0f;
    if (embed_on_host_) {
        reset_staged_embed_anchors(stream);
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                 static_cast<std::size_t>(safe_anchor) * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                                   stream));
    }
    sync_active_shortlist(stream);
    kernels::set_params(params_dev_, safe_anchor, nullptr, cfg_.mask_token_id, cfg_.block_size,
                        static_cast<int64_t>(base_pos), raw_temp, stream, sampling_top_k_,
                        sampling_top_p_, seed, 0.0f, tree_depth_decay_, tree_max_width_, {},
                        static_cast<int64_t>(rope_offset));
    if (use_cuda_graphs_ && solo_graphs_armed_) {
        launch_draft_graph(stream);
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(c, active_tier_, false);
    }

    struct CascadeIoHost {
        int32_t count;
        int32_t tokens[k_max_block_size];
        float confs[k_max_block_size];
    };
    static_assert(sizeof(CascadeIoHost) <= 256);
    auto* host_io = reinterpret_cast<CascadeIoHost*>(cascade_io_pinned_.data());
    const int max_copy = std::min<int>({max_tokens_, k_max_block_size,
                                        static_cast<int>(out_tokens.size()),
                                        static_cast<int>(out_confs.size())});
    CUDA_CHECK(cudaMemcpyAsync(&host_io->count, &params_dev_->draft_count, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->tokens, params_dev_->draft_tokens,
                               static_cast<std::size_t>(max_copy) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_io->confs, params_dev_->draft_confidences,
                               static_cast<std::size_t>(max_copy) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    const int n = std::clamp(host_io->count, 0, max_copy);
    for (int i = 0; i < n; ++i) {
        out_tokens[static_cast<std::size_t>(i)] = host_io->tokens[i];
        out_confs[static_cast<std::size_t>(i)] = host_io->confs[i];
    }
    return n;
}

void DFlash2::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void DFlash2::set_tree_config(const draft::TreeConfig& cfg) noexcept {
    tree_mode_ = cfg.enabled && supports_tree_mode();
    tree_temp_ = cfg.temp;
    tree_depth_decay_ = cfg.depth_decay;
    tree_max_width_ = cfg.max_width;
    tree_target_nodes_ = cfg.target_nodes;
    tree_evict_nodes_ = cfg.evict_nodes;
}

void DFlash2::set_max_verify_nodes(int max_nodes) noexcept {
    max_verify_nodes_ = max_nodes > 0 ? max_nodes : 0;
    const int new_max = (max_verify_nodes_ > 0)
                            ? std::clamp(max_verify_nodes_ - 1, 1, base_max_tokens_)
                            : base_max_tokens_;
    if (new_max == max_tokens_) return;
    max_tokens_ = new_max;
    if (tree_mode_ && !supports_tree_mode()) tree_mode_ = false;
    if (activity_armed_ && activity_done_) {
        cuda::sync_setup(activity_done_);
        activity_armed_ = false;
    }
    graphs_.trim_where(
        [](const auto& entry) {
            return entry.key.kind == DFlashGraphKind::solo_draft ||
                   entry.key.kind == DFlashGraphKind::solo_tree ||
                   entry.key.kind == DFlashGraphKind::batch_draft;
        },
        trim_stream_.get());
    tree_graph_ready_.fill(false);
}

void DFlash2::set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept {
    suffix_hint_ = {};
    if (match_len <= 0 || tokens.empty()) return;
    const int n = std::min<int>(static_cast<int>(tokens.size()), k_max_suffix_hint_tokens);
    suffix_hint_.match_len = match_len;
    suffix_hint_.count = n;
    for (int i = 0; i < n; ++i) {
        int32_t tok = spec::sanitize_token_id(tokens[static_cast<std::size_t>(i)],
                                               cfg_.mask_token_id);
        if (tok >= cfg_.vocab_size) tok = cfg_.mask_token_id;
        suffix_hint_.tokens[i] = tok;
    }
}

void DFlash2::save_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    CUDA_CHECK(
        cudaMemcpyAsync(checkpoint_buf_, kv_ring_base_, kv_ring_bytes_, cudaMemcpyDeviceToDevice, stream));
    checkpoint_length_ = length_;
    ckpt_shortlist_ = {active_tier_, obs_count_, win_pos_, miss_mask_, hot_cursor_, hot_ring_};

    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int pruned_tiers = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    ckpt_ctx_meta_.clear();
    ckpt_ctx_meta_.reserve(static_cast<std::size_t>(7 + pruned_tiers * (2 + hot_slots)));
    ckpt_ctx_meta_.push_back(k_df2_meta_magic);
    ckpt_ctx_meta_.push_back(k_df2_meta_ver);
    ckpt_ctx_meta_.push_back(checkpoint_length_);
    ckpt_ctx_meta_.push_back(pruned_tiers);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.active_tier);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.obs_count);
    ckpt_ctx_meta_.push_back(ckpt_shortlist_.win_pos);
    for (int t = 0; t < pruned_tiers; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        ckpt_ctx_meta_.push_back(static_cast<int32_t>(ckpt_shortlist_.miss_mask[tu]));
        ckpt_ctx_meta_.push_back(ckpt_shortlist_.hot_cursor[tu]);
        const auto& ring = ckpt_shortlist_.hot_ring[tu];
        ckpt_ctx_meta_.insert(ckpt_ctx_meta_.end(), ring.begin(), ring.begin() + hot_slots);
    }
    has_checkpoint_ = true;
}

void DFlash2::restore_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    suffix_hint_ = {};
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    SEPPIA_CHECK(has_checkpoint_, "dflash2::restore_checkpoint: no saved checkpoint");
    CUDA_CHECK(
        cudaMemcpyAsync(kv_ring_base_, checkpoint_buf_, kv_ring_bytes_, cudaMemcpyDeviceToDevice, stream));
    length_ = checkpoint_length_;
    active_tier_ = ckpt_shortlist_.active_tier;
    obs_count_ = ckpt_shortlist_.obs_count;
    win_pos_ = ckpt_shortlist_.win_pos;
    miss_mask_ = ckpt_shortlist_.miss_mask;
    hot_cursor_ = ckpt_shortlist_.hot_cursor;
    hot_ring_ = ckpt_shortlist_.hot_ring;
    rebuild_hot_mask();
}

std::vector<ConstDeviceSpan> DFlash2::checkpoint_read_spans() const {
    return {ConstDeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}};
}

std::vector<DeviceSpan> DFlash2::checkpoint_write_spans() {
    return {DeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}};
}

std::span<const int32_t> DFlash2::context_tokens() const noexcept { return ckpt_ctx_meta_; }

bool DFlash2::parse_checkpoint_meta(std::span<const int32_t> ctx_tokens, int& out_length,
                                    ShortlistState& out_state) const noexcept {
    constexpr int32_t k_df2_meta_magic = 0x44463231;
    constexpr int32_t k_df2_meta_ver = 1;
    const int expected_pruned = num_tiers_ > 1 ? (num_tiers_ - 1) : 0;
    const int hot_slots = exl3_strip_mode_ ? k_exl3_shortlist_hot_strips : k_shortlist_hot_slots;
    const int id_limit = exl3_strip_mode_ ? total_strips_ : valid_vocab_;
    const std::size_t expected_size =
        static_cast<std::size_t>(7 + expected_pruned * (2 + hot_slots));
    if (ctx_tokens.size() != expected_size) return false;
    if (ctx_tokens[0] != k_df2_meta_magic || ctx_tokens[1] != k_df2_meta_ver) return false;
    const int ckpt_len = ctx_tokens[2];
    const int pruned = ctx_tokens[3];
    const int tier = ctx_tokens[4];
    const int obs = ctx_tokens[5];
    const int win = ctx_tokens[6];
    if (ckpt_len < 0 || pruned != expected_pruned) return false;
    if (tier < 0 || tier >= std::max(1, num_tiers_)) return false;
    if (obs < 0 || obs > 32 || win < 0 || win >= 32) return false;

    ShortlistState parsed{};
    parsed.active_tier = tier;
    parsed.obs_count = obs;
    parsed.win_pos = win;
    std::size_t off = 7;
    for (int t = 0; t < pruned; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        parsed.miss_mask[tu] = static_cast<uint32_t>(ctx_tokens[off++]);
        const int cur = ctx_tokens[off++];
        if (cur < 0 || cur >= hot_slots) return false;
        parsed.hot_cursor[tu] = cur;
        for (int s = 0; s < hot_slots; ++s) {
            const int32_t id = ctx_tokens[off++];
            if (id < -1 || id >= id_limit) return false;
            parsed.hot_ring[tu][static_cast<std::size_t>(s)] = id;
        }
    }
    out_length = ckpt_len;
    out_state = parsed;
    return true;
}

bool DFlash2::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    int dummy_len = 0;
    ShortlistState dummy_state{};
    return parse_checkpoint_meta(ctx_tokens, dummy_len, dummy_state);
}

bool DFlash2::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    int parsed_len = 0;
    ShortlistState parsed_state{};
    if (!parse_checkpoint_meta(ctx_tokens, parsed_len, parsed_state)) return false;
    checkpoint_length_ = parsed_len;
    ckpt_shortlist_ = parsed_state;
    ckpt_ctx_meta_.assign(ctx_tokens.begin(), ctx_tokens.end());
    has_checkpoint_ = true;
    return true;
}

std::unique_ptr<draft::Drafter> make_dflash2(const draft::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const draft::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream) {
    return std::make_unique<DFlash2>(settings, facts, use_cuda_graphs, model_path, shared_weights,
                                     max_ctx_tokens, stream);
}

std::unique_ptr<draft::Drafter> make_hybrid_dflash2(const draft::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const draft::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream) {
    auto inner = std::make_unique<DFlash2>(settings, facts, use_cuda_graphs, model_path,
                                           shared_weights, max_ctx_tokens, stream);
    const int32_t mask_id = inner->config().mask_token_id;
    const spec::HybridConfig cfg{
        .override_mode = spec::HybridOverride::tree_hint_or_wide,
        .min_t1_suffix_len = k_suffix_t1_min_len,
        .tree_vocab_size = inner->config().vocab_size,
    };
    return std::make_unique<spec::SuffixHybridDrafter>(
        std::move(inner), "DFlash2 + Suffix drafter", "seppia.draft.hybrid_dflash2.v1", cfg,
        settings, max_ctx_tokens, mask_id);
}

}  // namespace seppia::spec::dflash2
