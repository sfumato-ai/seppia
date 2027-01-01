#include "spec/dflash2/dflash2.h"
#include "spec/plan/timing.h"
#include "spec/suffix.h"

#include "core/check.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "mem/admission.h"
#include "nn/ctx.h"
#include "seppia/mem.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::spec::dflash2 {
namespace {

constexpr int k_suffix_t1_min_len = 8;

}  // namespace

void DFlash2::for_each_shortlist_tier(int tier_count, bool& warm_middle, Stream stream,
                                      FunctionRef<void(int)> fn) const {
    for (int t = 0; t < tier_count; ++t) {
        if (!is_boundary_shortlist_tier(t, tier_count)) continue;
        fn(t);
    }
    if (!warm_middle) return;
    for (int t = 0; t < tier_count; ++t) {
        if (is_boundary_shortlist_tier(t, tier_count)) continue;
        try {
            fn(t);
        } catch (const mem::Exhausted&) {
            cuda::trim_device_mem_pools(stream);
            perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
            warm_middle = false;
            break;
        }
    }
}

nn::Ctx DFlash2::scratch_ctx(Stream stream) const noexcept {
    return nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                         {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
}

void DFlash2::stage_host_anchor(int32_t anchor_token, Stream stream) {
    reset_staged_embed_anchors(stream);
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                             static_cast<std::size_t>(anchor_token) * row_bytes;
    CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, anchor_row, row_bytes, cudaMemcpyHostToDevice,
                               stream));
}

int DFlash2::last_tap_layer() const noexcept {
    int max_layer = -1;
    for (int l : cfg_.target_layer_ids) {
        if (l > max_layer) max_layer = l;
    }
    return max_layer;
}

bool DFlash2::supports_bg_context_proj(int rows) const noexcept {
    return ctx_kv_proj_dev_ != nullptr && rows > 0 && rows <= bg_ctx_proj_max_rows_;
}

int DFlash2::resolved_tree_target_nodes() const noexcept {
    if (tree_cut_.target_nodes >= 4) {
        return std::clamp(static_cast<int>(tree_cut_.target_nodes), 4,
                          seppia::kernels::k_max_tree_nodes);
    }
    const int fallback = (max_verify_nodes_ >= 4) ? max_verify_nodes_ : cfg_.block_size;
    return std::clamp(fallback, 4, seppia::kernels::k_max_tree_nodes);
}

int DFlash2::resolved_tree_evict_nodes(int target_nodes) const noexcept {
    if (tree_cut_.alt_nodes >= 4 && tree_cut_.alt_nodes < target_nodes) {
        return static_cast<int>(tree_cut_.alt_nodes);
    }
    return 0;
}

spec::Caps DFlash2::caps() const noexcept {
    return spec::Caps{
        .kind = spec::Kind::dflash2,
        .name = "DFlash2 drafter",
        .tap_layers = cfg_.target_layer_ids,
        .last_tap_layer = last_tap_layer(),
        .max_tokens = max_tokens_,
        .max_verify_nodes = max_verify_nodes_ > 0 ? max_verify_nodes_ : (max_tokens_ + 1),
        .bg_ctx_proj_max_rows = bg_ctx_proj_max_rows_,
        .placeholder_token_id = cfg_.mask_token_id,
        .vocab_size = cfg_.vocab_size,
        .fingerprint_hash = fingerprint_hash_,
        .workspace_bytes = arena_.bytes() + compact_q4_buf_.bytes(),
        .has_taps = true,
        .supports_tree = supports_tree_mode(),
        .supports_cascade = true,
        .supports_device_overlap = false,
        .supports_graft_suffix = false,
        .suffix_by_default = suffix_by_default_,
        .allow_stochastic_suffix = false,
        .supports_calibrated_chain = false,
        .min_stochastic_suffix_len = k_suffix_t1_min_len,
        .suffix_max_tokens = k_suffix_max_tokens,
        .max_suffix_hint_tokens = k_max_suffix_hint_tokens,
    };
}

void DFlash2::apply_draft_args(const spec::DraftArgs& args) noexcept {
    sampling_top_k_ = args.top_k;
    sampling_top_p_ = args.top_p;
    tree_mode_ = (args.tree_cut.target_nodes >= 4) && supports_tree_mode();
    tree_cut_ = args.tree_cut;
    if (!tree_mode_) {
        tree_cut_.target_nodes = 0;
        tree_cut_.alt_nodes = 0;
        tree_cut_.temperature = 0.0f;
    }
    suffix_hint_ = {};
    if (args.suffix_hint_len > 0 && !args.suffix_hint_tokens.empty()) {
        const int n =
            std::min<int>(static_cast<int>(args.suffix_hint_tokens.size()), k_max_suffix_hint_tokens);
        suffix_hint_.match_len = args.suffix_hint_len;
        suffix_hint_.count = n;
        for (int i = 0; i < n; ++i) {
            int32_t tok = spec::sanitize_token_id(
                args.suffix_hint_tokens[static_cast<std::size_t>(i)], cfg_.mask_token_id);
            if (tok >= cfg_.vocab_size) tok = cfg_.mask_token_id;
            suffix_hint_.tokens[i] = tok;
        }
    }
}

spec::Proposal DFlash2::make_proposal(bool stochastic, bool is_tree) const noexcept {
    spec::Proposal p{};
    p.mode = spec::Mode::greedy_only;
    p.tokens_dev = params_dev_->draft_tokens;
    p.confidences_dev = (min_confidence_ > 0.0f) ? params_dev_->draft_confidences : nullptr;
    p.count_dev = &params_dev_->draft_count;
    p.max_tokens = max_tokens_;
    p.host_count = -1;
    const bool is_tree64 = is_tree && supports_tree_mode() && resolved_tree_target_nodes() > 16;
    p.pass_stats.draft_ms = last_draft_ms_[is_tree64 ? 1u : 0u];
    if (is_tree && supports_tree_mode() && params_dev_ != nullptr) {
        const int target_nodes = resolved_tree_target_nodes();
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_evict_dev = (resolved_tree_evict_nodes(target_nodes) >= 4)
                                    ? &params_dev_->tree_spec_evict
                                    : nullptr;
        p.tree_stats_dev = &params_dev_->tree_stats;
        p.host_count = target_nodes - 1;
    } else if (stochastic && params_dev_ != nullptr) {
        p.sparse_ids_dev = params_dev_->sparse_ids;
        p.sparse_probs_dev = params_dev_->sparse_probs;
        p.sparse_stride_elems = k_max_top_k;
        p.sparse_k_elems = cfg_.selector_top_k;
    }
    return p;
}

spec::Proposal DFlash2::proposal_buffers() const noexcept {
    spec::Proposal p = make_proposal(false, false);
    if (supports_tree_mode() && params_dev_ != nullptr) {
        p.tree_spec_dev = &params_dev_->tree_spec;
        p.tree_spec_evict_dev = &params_dev_->tree_spec_evict;
        p.tree_stats_dev = &params_dev_->tree_stats;
    }
    return p;
}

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

void DFlash2::note_context_preprojected(const uint16_t* taps_dev, int rows,
                                        std::span<const int16_t> row_indices) noexcept {
    preprojected_taps_dev_ = taps_dev;
    preprojected_rows_ = (taps_dev != nullptr && rows > 0) ? rows : 0;
    preprojected_row_index_count_ = 0;
    if (preprojected_rows_ > 0 && !row_indices.empty() &&
        static_cast<int>(row_indices.size()) <= k_max_block_size) {
        const int n = static_cast<int>(row_indices.size());
        bool valid = true;
        for (int i = 0; i < n; ++i) {
            const int16_t r = row_indices[static_cast<std::size_t>(i)];
            if (r < 0 || r >= preprojected_rows_) {
                valid = false;
                break;
            }
            preprojected_row_indices_[static_cast<std::size_t>(i)] = r;
        }
        if (valid) preprojected_row_index_count_ = n;
    }
}

void DFlash2::harvest_draft_timing() {
    if (!draft_timing_armed_ || !draft_start_ev_ || !draft_end_ev_) return;
    if (!draft_end_ev_.is_ready()) return;
    float elapsed_ms = 0.0f;
    const cudaError_t err =
        cudaEventElapsedTime(&elapsed_ms, draft_start_ev_.get(), draft_end_ev_.get());
    draft_timing_armed_ = false;
    if (err == cudaSuccess && std::isfinite(elapsed_ms) && elapsed_ms > 0.0f) {
        last_draft_ms_[draft_timing_tree64_ ? 1u : 0u] = elapsed_ms;
    } else if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

void DFlash2::clear_caches() {
    draft_timing_armed_ = false;
    last_draft_ms_.fill(0.0f);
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
    harvest_draft_timing();
    draft_timing_armed_ = false;
    set_slot_length(0, 0);
    suffix_hint_ = {};
    clear_preprojected();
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

void DFlash2::save_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    CUDA_CHECK(cudaMemcpyAsync(checkpoint_buf_, kv_ring_base_, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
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
    clear_preprojected();
    SEPPIA_CHECK(has_checkpoint_, "dflash2::restore_checkpoint: no saved checkpoint");
    CUDA_CHECK(cudaMemcpyAsync(kv_ring_base_, checkpoint_buf_, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    set_slot_length(0, checkpoint_length_);
    active_tier_ = ckpt_shortlist_.active_tier;
    obs_count_ = ckpt_shortlist_.obs_count;
    win_pos_ = ckpt_shortlist_.win_pos;
    miss_mask_ = ckpt_shortlist_.miss_mask;
    hot_cursor_ = ckpt_shortlist_.hot_cursor;
    hot_ring_ = ckpt_shortlist_.hot_ring;
    rebuild_hot_mask();
}

spec::CheckpointSpans DFlash2::checkpoint_spans() {
    return spec::CheckpointSpans{
        .read = {ConstDeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}},
        .write = {DeviceSpan{checkpoint_buf_, kv_ring_bytes_, 0, 1}},
        .context_tokens = ckpt_ctx_meta_,
    };
}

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

std::byte* DFlash2::slot_ring_base(int32_t slot_id) const noexcept {
    if (slot_id == 0) return kv_ring_base_;
    return static_cast<std::byte*>(extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].data());
}

__nv_bfloat16* DFlash2::slot_layer_k_ring(int32_t slot_id, int layer) const noexcept {
    const auto lu = static_cast<std::size_t>(layer);
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + layer_ring_offsets_[lu].k);
}

__nv_bfloat16* DFlash2::slot_layer_v_ring(int32_t slot_id, int layer) const noexcept {
    const auto lu = static_cast<std::size_t>(layer);
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + layer_ring_offsets_[lu].v);
}

spec::SlotCaps DFlash2::slot_caps() const noexcept {
    spec::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_max_batch_draft_slots;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = kv_ring_bytes_;
    return caps;
}

void DFlash2::init_slots(int neural_slots, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    graphs_.trim_where(
        [](const auto& entry) {
            return entry.key.kind == DFlashGraphKind::batch_draft ||
                   entry.key.kind == DFlashGraphKind::batch_commit;
        },
        stream);
    extra_kv_rings_.clear();
    slot_count_ = std::clamp(neural_slots, 1, k_max_batch_draft_slots);
    slots_initialized_ = true;
    batch_pending_slots_ = 0;
    slot_lengths_.fill(0);
    slot_lengths_[0] = length_;
    reset_staged_embed_anchors(stream);

    if (slot_count_ > 1) {
        extra_kv_rings_.reserve(static_cast<std::size_t>(slot_count_ - 1));
        for (int slot_idx = 1; slot_idx < slot_count_; ++slot_idx) {
            cuda::DeviceBuffer ring_buf(kv_ring_bytes_);
            ring_buf.zero_async(stream);
            extra_kv_rings_.push_back(std::move(ring_buf));
        }
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const std::size_t stage_bytes = static_cast<std::size_t>(k_max_batch_draft_rows) * row_bytes;
        auto embed_pinned = cuda::try_pin(stage_bytes);
        if (!embed_pinned) {
            perf::state().note("unpinned_host",
                               "dflash2: batch embed stage fell back to pageable host RAM");
        }
        batch_embed_host_stage_ = embed_pinned ? std::move(*embed_pinned)
                                               : cuda::PinnedHost::unpinned(stage_bytes);
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        auto* host_stage = batch_embed_host_stage_.data();
        for (int row = 0; row < k_max_batch_draft_rows; ++row) {
            std::memcpy(host_stage + static_cast<std::size_t>(row) * row_bytes, mask_row,
                        row_bytes);
        }
    } else {
        batch_embed_host_stage_.reset();
    }
}

void DFlash2::reset_slot(int32_t slot_id, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    clear_preprojected();
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        batch_draft_done_.wait(stream);
    }
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
    set_slot_length(slot_id, 0);
}

void DFlash2::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    clear_preprojected();
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        batch_draft_done_.wait(stream);
    }
    const int clamped_prefix = std::max(0, prefix_tokens);
    const int prev_length = slot_length(slot_id);
    if (ring_prefix_overwritten(prev_length, clamped_prefix, min_layer_ring_slots())) {
        if (slot_id == 0) {
            CUDA_CHECK(cudaMemsetAsync(kv_ring_base_, 0, kv_ring_bytes_, stream));
        } else {
            extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
        }
        set_slot_length(slot_id, 0);
        return;
    }
    set_slot_length(slot_id, clamped_prefix);
}

}  // namespace seppia::spec::dflash2
