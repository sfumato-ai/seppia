#include "spec/dflash2/dflash2.h"
#include "spec/gate.h"
#include "spec/round.h"

#include "mem/admission.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/perf.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace seppia::spec::dflash2 {
namespace {

constexpr int pick_commit_proj_bucket(int rows, int max_rows) noexcept {
    constexpr std::array<int, 11> k_buckets = {4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128};
    for (int b : k_buckets) {
        if (rows <= b && b <= max_rows) return b;
    }
    return max_rows;
}

}  // namespace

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

void DFlash2::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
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

void DFlash2::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                         std::size_t vram_floor_bytes) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (!use_cuda_graphs_ || slot_counts.empty()) return;
    graphs_.prepare(vram_floor_bytes, [&] {
        if (!slots_initialized_) {
            init_slots(slot_count_, 0, stream);
        }
        kernels::prewarm_topk_attributes();
        sync_active_shortlist(stream);

        auto clear = [&] {
            for (int i = 0; i < slot_count_; ++i) reset_slot(i, stream);
            CUDA_CHECK(cudaMemsetAsync(params_dev_, 0, sizeof(DeviceParams), stream));
            CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
            cuda::sync_setup(stream);
        };
        try {
            ensure_graph(stream, vram_floor_bytes);
            if (cfg_.num_layers <= k_max_batch_layers) {
                prepare_draft_buckets(slot_counts, verify_row_cap, stream, vram_floor_bytes);
                if (ctx_kv_proj_dev_ && commit_taps_stage_dev_) {
                    prepare_commit_buckets(verify_row_cap, stream);
                }
            }
        } catch (...) {
            clear();
            throw;
        }
        clear();
    });
}

void DFlash2::prepare_draft_buckets(std::span<const int> slot_counts, int verify_row_cap,
                                    Stream stream, std::size_t vram_floor_bytes) {
    struct DraftWarmItem {
        int active_slot_count = 0;
        int target_nodes = 0;
        int block_tokens = 0;
        int tree_tier = 0;
        bool is_tree = false;
    };

    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    const int tier_count = std::max(1, num_tiers_);
    std::vector<DraftWarmItem> items;
    items.reserve(slot_counts.size() * 5u);
    int boundary_needed = 0;
    int middle_needed = 0;

    for (int count : slot_counts) {
        if (count < 1 || count > slot_count_) continue;
        const int active_slot_count = bucket_batch_slots(count, slot_count_);
        const int slot_row_cap = effective_draft_row_cap(active_slot_count, verify_row_cap);
        const int lin_block = batch_block_size(active_slot_count, slot_row_cap, cfg_.block_size);
        const int tree_block =
            supports_tree_mode()
                ? spec::batch_tree_nodes(active_slot_count, slot_row_cap, cfg_.block_size - 1)
                : 0;
        std::array<std::pair<int, bool>, 5> configs{};
        int config_count = 0;
        configs[static_cast<std::size_t>(config_count++)] = {lin_block, false};
        if (tree_block >= 4) {
            const spec::CanonicalBatchTreeWidths canon =
                spec::canonical_batch_tree_widths(active_slot_count, slot_row_cap, tree_block);
            for (int i = 0; i < canon.count; ++i) {
                configs[static_cast<std::size_t>(config_count++)] = {
                    canon.widths[static_cast<std::size_t>(i)], true};
            }
        }
        for (int ci = 0; ci < config_count; ++ci) {
            const auto [target_nodes, is_tree] = configs[static_cast<std::size_t>(ci)];
            const int block_tokens = is_tree ? std::min(cfg_.block_size, target_nodes) : target_nodes;
            const int tree_tier = is_tree ? (target_nodes <= 16 ? 16 : 64) : 0;
            if (block_tokens < 2 || active_slot_count * block_tokens > k_max_batch_draft_rows) {
                continue;
            }
            const bool duplicate = std::ranges::any_of(items, [&](const DraftWarmItem& prev) {
                return prev.active_slot_count == active_slot_count &&
                       prev.block_tokens == block_tokens && prev.is_tree == is_tree &&
                       prev.tree_tier == tree_tier;
            });
            if (duplicate) continue;
            items.push_back({active_slot_count, target_nodes, block_tokens, tree_tier, is_tree});
            for (int tier = 0; tier < tier_count; ++tier) {
                if (graphs_.prepared(DFlashGraphKey{.kind = DFlashGraphKind::batch_draft,
                                                    .num_slots = active_slot_count,
                                                    .block_size = block_tokens,
                                                    .tier_idx = tier,
                                                    .target_nodes = tree_tier,
                                                    .flag = is_tree})) {
                    continue;
                }
                if (is_boundary_shortlist_tier(tier, tier_count)) ++boundary_needed;
                else ++middle_needed;
            }
        }
    }

    const int remaining_slots = std::max(
        0, static_cast<int>(k_max_dflash_graphs) - static_cast<int>(graphs_.entries.size()));
    const int slots_for_middle = std::max(0, remaining_slots - boundary_needed);
    const std::size_t avail_above_floor_bytes =
        cuda::try_available_vram_above_floor(-1, vram_floor_bytes).value_or(0);
    bool warm_middle = should_warm_middle_shortlist_tiers(
        tier_count, avail_above_floor_bytes, middle_needed, slots_for_middle);
    if (middle_needed > 0 && !warm_middle) {
        perf::state().note("dflash2_middle_tier_warmup_skipped",
                           "tight VRAM headroom; warming boundary shortlist tiers only");
    }

    for (const DraftWarmItem& item : items) {
        bool need_any_tier = false;
        for (int tier = 0; tier < tier_count; ++tier) {
            if (!is_boundary_shortlist_tier(tier, tier_count) && !warm_middle) continue;
            if (!graphs_.prepared(DFlashGraphKey{.kind = DFlashGraphKind::batch_draft,
                                                 .num_slots = item.active_slot_count,
                                                 .block_size = item.block_tokens,
                                                 .tier_idx = tier,
                                                 .target_nodes = item.tree_tier,
                                                 .flag = item.is_tree})) {
                need_any_tier = true;
                break;
            }
        }
        if (!need_any_tier) continue;

        if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
            cuda::sync_stage(batch_draft_h2d_done_);
            batch_draft_h2d_inflight_ = false;
        }
        BatchDeviceInputs& host_in = host_params->in;
        host_in = {};
        host_in.num_slots = item.active_slot_count;
        host_in.block_size = item.block_tokens;
        host_in.tree_target_nodes = item.is_tree ? item.target_nodes : 0;
        for (int batch_idx = 0; batch_idx < item.active_slot_count; ++batch_idx) {
            host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
            host_in.prefix_lens[batch_idx] = 0;
            host_in.temperatures[batch_idx] = 0.0f;
            host_in.rng_seeds[batch_idx] = 0;
            host_in.rng_counters[batch_idx] = 0;
            host_in.has_gumbel[batch_idx] = 0;
            for (int pos = 0; pos < item.block_tokens; ++pos) {
                host_in.block_ids[batch_idx * item.block_tokens + pos] = cfg_.mask_token_id;
            }
            for (int layer = 0; layer < cfg_.num_layers; ++layer) {
                host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(batch_idx, layer);
                host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(batch_idx, layer);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                                   cudaMemcpyHostToDevice, stream));
        if (batch_draft_h2d_done_) {
            try {
                batch_draft_h2d_done_.record(stream);
                batch_draft_h2d_inflight_ = true;
            } catch (...) {
                cuda::drain_teardown(stream);
                batch_draft_h2d_inflight_ = false;
                throw;
            }
        }

        auto prepare_tier = [&](int tier) {
            const DFlashGraphKey key{.kind = DFlashGraphKind::batch_draft,
                                     .num_slots = item.active_slot_count,
                                     .block_size = item.block_tokens,
                                     .tier_idx = tier,
                                     .target_nodes = item.tree_tier,
                                     .flag = item.is_tree};
            if (graphs_.prepared(key)) return;
            auto run_pass = [&]() {
                nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {},
                                            {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
                run_draft_pass(ctx, tier, item.is_tree, item.active_slot_count, item.block_tokens,
                               item.tree_tier);
            };
            run_pass();
            cuda::sync_setup(stream);
            batch_draft_h2d_inflight_ = false;
            (void)cuda::prepare_graph(graphs_, key, stream, run_pass);
        };

        for (int tier = 0; tier < tier_count; ++tier) {
            if (!is_boundary_shortlist_tier(tier, tier_count)) continue;
            prepare_tier(tier);
        }
        if (warm_middle) {
            for (int tier = 0; tier < tier_count; ++tier) {
                if (is_boundary_shortlist_tier(tier, tier_count)) continue;
                try {
                    prepare_tier(tier);
                } catch (const mem::Exhausted&) {
                    cuda::trim_device_mem_pools(stream);
                    perf::state().note("dflash2_middle_tier_warmup_skipped", "vram_pressure");
                    warm_middle = false;
                    break;
                }
            }
        }
    }
}

void DFlash2::prepare_commit_buckets(int verify_row_cap, Stream stream) {
    const int stage_rows = std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows);
    const int rows = verify_row_cap > 0 ? std::min(stage_rows, verify_row_cap) : stage_rows;
    if (rows <= 0) return;
    const int stride = cfg_.num_taps() * cfg_.hidden_size;
    CUDA_CHECK(cudaMemsetAsync(commit_taps_stage_dev_, 0,
                               static_cast<std::size_t>(stage_rows) * stride * sizeof(uint16_t),
                               stream));
    const auto* taps = reinterpret_cast<const uint16_t*>(commit_taps_stage_dev_);
    const std::vector<int32_t> tokens(rows, cfg_.mask_token_id);
    std::array<spec::ObserveSlot, k_max_batch_draft_slots> slots{};
    for (int first = 1; first <= rows;) {
        const int bucket = pick_commit_proj_bucket(first, stage_rows);
        const int n = std::min(rows, bucket);
        first = bucket + 1;
        const int count = std::min(slot_count_, n);
        const bool direct = count == 1 && n <= cfg_.block_size && n <= ring_slots_;
        const DFlashGraphKey projected{
            .kind = DFlashGraphKind::batch_commit, .rows = bucket, .flag = false};
        const DFlashGraphKey fused{
            .kind = DFlashGraphKind::batch_commit, .rows = bucket, .flag = true};
        const bool project = supports_bg_context_proj(n) && !graphs_.prepared(projected);
        const bool fuse = !direct && !graphs_.prepared(fused);
        if (!project && !fuse) continue;

        int offset = 0;
        for (int i = 0; i < count; ++i) {
            const int accepted = n / count + (i < n % count);
            slots[i] = {i, 1, offset, accepted};
            offset += accepted;
        }
        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_commit_proj(ctx, commit_taps_stage_dev_, bucket);
        cuda::sync_setup(stream);
        const auto commit = [&] {
            observe_slots(std::span(slots).first(count), std::span(tokens).first(n), taps,
                          stride, stream);
        };
        if (project) {
            note_context_preprojected(taps, n);
            commit();
        }
        if (fuse) commit();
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

void DFlash2::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                           const uint16_t* taps_bf16_dev, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) return;
    const int total_rows = static_cast<int>(tokens.size());
    if (preprojected_taps_dev_ == taps_bf16_dev && preprojected_rows_ >= total_rows &&
        ctx_kv_proj_dev_ != nullptr) {
        const std::array<spec::ObserveSlot, 1> obs{
            spec::ObserveSlot{slot_id, start_token_pos + 1, 0, total_rows}};
        observe_slots(obs, tokens, taps_bf16_dev, cfg_.num_taps() * cfg_.hidden_size, stream);
        return;
    }
    if (slot_id == 0) {
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
        return;
    }
    observe_tokens(tokens);
    const int skip_rows = total_rows > ring_slots_ ? (total_rows - ring_slots_) : 0;
    const std::size_t tap_stride_elems =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    const auto* taps_base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    for (int row_offset = skip_rows; row_offset < total_rows; row_offset += k_ctx_chunk_rows) {
        const int chunk_rows = std::min(k_ctx_chunk_rows, total_rows - row_offset);
        const BatchCommitSegment segment{
            slot_id, 0, chunk_rows, static_cast<int64_t>(start_token_pos + row_offset)};
        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_commit(ctx, taps_base + static_cast<std::size_t>(row_offset) * tap_stride_elems,
                   chunk_rows, &segment, 1);
    }
    set_slot_length(slot_id, start_token_pos + total_rows);
}

void DFlash2::upload_commit_rings(std::span<const BatchCommitSegment> segments, int layer_begin,
                                  int layer_count, Stream stream) {
    SEPPIA_CHECK(batch_params_dev_ != nullptr && batch_io_pinned_.data() != nullptr,
                 "dflash2::upload_commit_rings: missing batch ring staging");
    SEPPIA_CHECK(layer_begin >= 0 && layer_count > 0 && layer_count <= k_max_batch_layers &&
                     layer_begin + layer_count <= cfg_.num_layers,
                 "dflash2::upload_commit_rings: layer range out of bounds");
    SEPPIA_CHECK(!segments.empty() && static_cast<int>(segments.size()) <= k_max_batch_draft_slots,
                 "dflash2::upload_commit_rings: segment count out of bounds");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    SEPPIA_CHECK(cap_status == cudaStreamCaptureStatusNone,
                 "dflash2::upload_commit_rings: cannot upload BatchCommitRings during capture");
    if (batch_commit_h2d_inflight_ && batch_commit_h2d_done_) {
        cuda::sync_stage(batch_commit_h2d_done_);
        batch_commit_h2d_inflight_ = false;
    }
    auto* const host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    const int seg_count = static_cast<int>(segments.size());
    for (int offset = 0; offset < layer_count; ++offset) {
        const int layer = layer_begin + offset;
        BatchCommitRings& rings = host_params->commit_rings[offset];
        rings.segment_count = seg_count;
        for (int i = 0; i < seg_count; ++i) {
            rings.segments[i] = segments[static_cast<std::size_t>(i)];
            rings.k_rings[i] = slot_layer_k_ring(rings.segments[i].slot_id, layer);
            rings.v_rings[i] = slot_layer_v_ring(rings.segments[i].slot_id, layer);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(batch_params_dev_->commit_rings, host_params->commit_rings,
                               static_cast<std::size_t>(layer_count) * sizeof(BatchCommitRings),
                               cudaMemcpyHostToDevice, stream));
    if (batch_commit_h2d_done_) {
        try {
            batch_commit_h2d_done_.record(stream);
            batch_commit_h2d_inflight_ = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            throw;
        }
    }
}

void DFlash2::store_preprojected_commit_rings(std::span<const BatchCommitSegment> segments,
                                              int max_row_end, Stream stream) {
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if ((l % k_max_batch_layers) == 0) {
            upload_commit_rings(segments, l, std::min(k_max_batch_layers, cfg_.num_layers - l),
                                stream);
        }
        const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
        const __nv_bfloat16* kv =
            ctx_kv_proj_dev_ +
            static_cast<std::size_t>(l) *
                static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
        BatchCommitRings* rings_dev = &batch_params_dev_->commit_rings[l % k_max_batch_layers];
        kernels::fused_kv_norm_rope_store_dev(
            kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight), rings_dev, max_row_end,
            cfg_.num_kv_heads, cfg_.head_dim,
            cfg_.rms_norm_eps, cfg_.rope_theta, layer_ring_slots_[static_cast<std::size_t>(l)],
            stream, cfg_.uses_rope(l));
    }
}

void DFlash2::observe_slots(std::span<const spec::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                            Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const uint16_t* const preproj_taps = preprojected_taps_dev_;
    const int preproj_rows = preprojected_rows_;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (slots.empty() || taps_bf16_dev == nullptr || tap_row_stride_elems <= 0) return;

    const int tap_cols = cfg_.num_taps() * cfg_.hidden_size;
    std::array<BatchCommitSegment, k_max_batch_draft_slots> segments{};
    std::array<BatchCommitSegment, k_max_batch_draft_slots> sparse_segments{};
    std::array<int, k_max_batch_draft_slots> source_row_offsets{};
    std::array<uint8_t, k_max_batch_draft_slots> seg_has_tree{};
    std::array<std::array<int8_t, seppia::kernels::k_max_tree_nodes>, k_max_batch_draft_slots>
        seg_tree_paths{};
    int segment_count = 0;
    int total_rows = 0;
    int max_row_end = 0;
    bool is_contiguous = (tap_row_stride_elems == tap_cols);
    bool overflow = false;

    for (const spec::ObserveSlot& slot : slots) {
        if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) continue;
        const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
        const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
        if (row_offset + token_count > accepted_token_ids.size()) continue;
        if (segment_count >= k_max_batch_draft_slots) {
            overflow = true;
            break;
        }
        if (slot.offset_rows != total_rows) is_contiguous = false;
        const int64_t commit_start = static_cast<int64_t>(std::max(0, slot.start_pos - 1));
        const auto seg_u = static_cast<std::size_t>(segment_count);
        segments[seg_u] =
            BatchCommitSegment{slot.slot_id, total_rows, slot.accepted_tokens, commit_start};
        sparse_segments[seg_u] =
            BatchCommitSegment{slot.slot_id, slot.offset_rows, slot.accepted_tokens, commit_start};
        source_row_offsets[seg_u] = slot.offset_rows;
        int slot_max_end = slot.offset_rows + slot.accepted_tokens;
        if (slot.has_tree_path && slot.accepted_tokens <= seppia::kernels::k_max_tree_nodes) {
            bool non_contig = false;
            for (int j = 0; j < slot.accepted_tokens; ++j) {
                const int8_t p = slot.tree_path[static_cast<std::size_t>(j)];
                sparse_segments[seg_u].tree_path[j] = p;
                seg_tree_paths[seg_u][static_cast<std::size_t>(j)] = p;
                if (static_cast<int>(p) != j) non_contig = true;
                slot_max_end = std::max(slot_max_end, slot.offset_rows + static_cast<int>(p) + 1);
            }
            if (non_contig) {
                sparse_segments[seg_u].has_tree_path = 1u;
                seg_has_tree[seg_u] = 1u;
                is_contiguous = false;
            }
        }
        total_rows += slot.accepted_tokens;
        max_row_end = std::max(max_row_end, slot_max_end);
        ++segment_count;
    }
    if (segment_count == 0 || total_rows == 0) return;

    auto run_graphed_commit_store =
        [&](const std::array<BatchCommitSegment, k_max_batch_draft_slots>& segs, int rows,
            bool include_proj) -> bool {
        if (!use_cuda_graphs_ || batch_params_dev_ == nullptr ||
            batch_io_pinned_.data() == nullptr || cfg_.num_layers > k_max_batch_layers ||
            ctx_kv_proj_dev_ == nullptr || rows > ctx_kv_proj_max_rows_ ||
            rows > k_max_batch_draft_rows) {
            return false;
        }
        upload_commit_rings(
            std::span<const BatchCommitSegment>(segs.data(), static_cast<std::size_t>(segment_count)),
            0, cfg_.num_layers, stream);
        const int row_bucket = pick_commit_proj_bucket(
            rows, std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows));
        auto emit_commit = [&]() {
            if (include_proj) {
                nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
                run_commit_proj(ctx, commit_taps_stage_dev_, row_bucket);
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = w_.layers[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store_dev(
                    kv, reinterpret_cast<const __nv_bfloat16*>(ly.k_norm.weight),
                    &batch_params_dev_->commit_rings[l], row_bucket,
                    cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta,
                    layer_ring_slots_[static_cast<std::size_t>(l)], stream, cfg_.uses_rope(l));
            }
        };
        const DFlashGraphKey key{
            .kind = DFlashGraphKind::batch_commit, .rows = row_bucket, .flag = include_proj};
        const auto replay = cuda::capture_or_replay(graphs_, key, stream, emit_commit);
        if (replay.status == cuda::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_commit_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            emit_commit();
        }
        return true;
    };

    if (!overflow && preproj_taps == taps_bf16_dev && preproj_rows >= max_row_end &&
        max_row_end > 0 && ctx_kv_proj_dev_ != nullptr) {
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = sparse_segments[static_cast<std::size_t>(seg_idx)];
            observe_tokens(accepted_token_ids.subspan(
                static_cast<std::size_t>(segment.row_offset),
                static_cast<std::size_t>(segment.row_count)));
            set_slot_length(segment.slot_id, static_cast<int>(segment.start_pos) + segment.row_count);
        }
        if (run_graphed_commit_store(sparse_segments, max_row_end, false)) return;
        store_preprojected_commit_rings(
            std::span<const BatchCommitSegment>(sparse_segments.data(),
                                                static_cast<std::size_t>(segment_count)),
            max_row_end, stream);
        return;
    }

    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    const bool can_pack =
        !overflow && total_rows <= k_ctx_chunk_rows &&
        (is_contiguous || (total_rows <= stage_rows && commit_taps_stage_dev_ != nullptr));
    if (!can_pack) {
        for (const spec::ObserveSlot& slot : slots) {
            if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) {
                continue;
            }
            const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
            const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
            if (row_offset + token_count > accepted_token_ids.size()) continue;
            const uint16_t* slot_taps =
                taps_bf16_dev + static_cast<int64_t>(slot.offset_rows) * tap_row_stride_elems;
            observe_slot(slot.slot_id, std::max(0, slot.start_pos - 1),
                         accepted_token_ids.subspan(row_offset, token_count), slot_taps, stream);
        }
        return;
    }

    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        observe_tokens(accepted_token_ids.subspan(
            static_cast<std::size_t>(source_row_offsets[static_cast<std::size_t>(seg_idx)]),
            static_cast<std::size_t>(segment.row_count)));
    }

    const __nv_bfloat16* commit_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (!is_contiguous) {
        const auto* src_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(tap_cols) * sizeof(__nv_bfloat16);
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const auto seg_u = static_cast<std::size_t>(seg_idx);
            const BatchCommitSegment& segment = segments[seg_u];
            const int src_row = source_row_offsets[seg_u];
            __nv_bfloat16* dst_ptr = commit_taps_stage_dev_ +
                                     static_cast<std::size_t>(segment.row_offset) *
                                         static_cast<std::size_t>(tap_cols);
            if (seg_has_tree[seg_u] != 0u) {
                for (int j = 0; j < segment.row_count; ++j) {
                    const int s_row =
                        src_row + static_cast<int>(seg_tree_paths[seg_u][static_cast<std::size_t>(j)]);
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst_ptr + static_cast<std::size_t>(j) * static_cast<std::size_t>(tap_cols),
                        src_taps + static_cast<std::size_t>(s_row) *
                                       static_cast<std::size_t>(tap_row_stride_elems),
                        row_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            } else if (tap_row_stride_elems == tap_cols) {
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_ptr,
                    src_taps + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(tap_cols),
                    static_cast<std::size_t>(segment.row_count) * row_bytes,
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    dst_ptr, row_bytes,
                    src_taps + static_cast<std::size_t>(src_row) *
                                   static_cast<std::size_t>(tap_row_stride_elems),
                    static_cast<std::size_t>(tap_row_stride_elems) * sizeof(__nv_bfloat16),
                    row_bytes, static_cast<std::size_t>(segment.row_count),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        commit_ptr = commit_taps_stage_dev_;
    }

    if (segment_count == 1 && segments[0].slot_id == 0 && total_rows <= cfg_.block_size &&
        total_rows <= ring_slots_ && use_cuda_graphs_ && solo_graphs_armed_) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        kernels::set_commit_pos(params_dev_, segments[0].start_pos, stream);
        launch_commit_graph(total_rows, stream);
        set_slot_length(0, static_cast<int>(segments[0].start_pos) + total_rows);
        return;
    }

    if (use_cuda_graphs_ && ctx_kv_proj_dev_ != nullptr && commit_taps_stage_dev_ != nullptr &&
        total_rows <= ctx_kv_proj_max_rows_ && total_rows <= k_max_batch_draft_rows) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (!run_graphed_commit_store(segments, total_rows, true)) {
            nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
            run_commit(ctx, commit_taps_stage_dev_, total_rows, segments.data(), segment_count);
        }
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
            set_slot_length(segment.slot_id, static_cast<int>(segment.start_pos) + segment.row_count);
        }
        return;
    }

    nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
    run_commit(ctx, commit_ptr, total_rows, segments.data(), segment_count);
    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        set_slot_length(segment.slot_id, static_cast<int>(segment.start_pos) + segment.row_count);
    }
}

spec::BatchProposeHandle DFlash2::propose_slots_begin(spec::Source source,
                                                       std::span<const spec::ProposeSlot> slots,
                                                       int verify_row_cap, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        cuda::sync_download(batch_draft_done_);
    }
    batch_pending_slots_ = 0;
    if (source != spec::Source::neural || slots.empty() || cfg_.num_layers > k_max_batch_layers) {
        return {};
    }
    if (!slots_initialized_) {
        init_slots(slot_count_, 0, stream);
    }

    std::array<int, k_max_batch_draft_slots> valid_indices{};
    int active_slot_count = 0;
    for (std::size_t i = 0; i < slots.size() && active_slot_count < k_max_batch_draft_slots; ++i) {
        const spec::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        valid_indices[static_cast<std::size_t>(active_slot_count++)] = static_cast<int>(i);
    }
    if (active_slot_count == 0) return {};

    std::sort(valid_indices.begin(), valid_indices.begin() + active_slot_count,
              [&](int lhs, int rhs) {
                  return slots[static_cast<std::size_t>(lhs)].slot_id <
                         slots[static_cast<std::size_t>(rhs)].slot_id;
              });

    const int exec_slots = bucket_batch_slots(active_slot_count, slot_count_);
    const int slot_row_cap = effective_draft_row_cap(exec_slots, verify_row_cap);
    bool want_tree = supports_tree_mode() && exec_slots <= seppia::kernels::k_max_batch_tree_slots;
    int target_nodes = std::min(seppia::kernels::k_max_tree_nodes, slot_row_cap / exec_slots);
    for (int batch_idx = 0; want_tree && batch_idx < active_slot_count; ++batch_idx) {
        const spec::ProposeSlot& req =
            slots[static_cast<std::size_t>(valid_indices[static_cast<std::size_t>(batch_idx)])];
        if (!req.want_tree) {
            want_tree = false;
            break;
        }
        target_nodes = std::min(target_nodes, req.max_draft_tokens + 1);
    }
    if (want_tree) {
        const int tree_cap = spec::batch_tree_nodes(exec_slots, slot_row_cap, cfg_.block_size - 1);
        const int snapped =
            spec::canonical_batch_tree_widths(exec_slots, slot_row_cap, tree_cap)
                .floor_width(target_nodes);
        if (snapped < 4 || exec_slots * snapped > k_max_batch_draft_rows) {
            want_tree = false;
        } else {
            target_nodes = snapped;
        }
    }
    const int block_tokens = want_tree
                                 ? std::min(cfg_.block_size, target_nodes)
                                 : batch_block_size(exec_slots, slot_row_cap, cfg_.block_size);
    const int tree_nodes = want_tree ? target_nodes : 0;
    const int tree_tier = want_tree ? (tree_nodes <= 16 ? 16 : 64) : 0;
    if (batch_draft_h2d_inflight_ && batch_draft_h2d_done_) {
        cuda::sync_stage(batch_draft_h2d_done_);
        batch_draft_h2d_inflight_ = false;
    }
    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    BatchDeviceInputs& host_in = host_params->in;
    host_in.num_slots = exec_slots;
    host_in.block_size = block_tokens;
    host_in.tree_target_nodes = tree_nodes;

    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int request_idx = valid_indices[static_cast<std::size_t>(batch_idx)];
        const spec::ProposeSlot& req = slots[static_cast<std::size_t>(request_idx)];
        const int32_t safe_anchor = spec::sanitize_token_id(req.anchor_token_id, cfg_.mask_token_id);
        const std::array<int32_t, 1> anchor_token_arr{safe_anchor};
        observe_tokens(anchor_token_arr);

        host_in.anchor_tokens[batch_idx] = safe_anchor;
        host_in.prefix_lens[batch_idx] = static_cast<int64_t>(req.token_pos);
        const bool use_gumbel = req.has_gumbel_coupling && (req.temperature > 0.0f);
        host_in.temperatures[batch_idx] = (req.temperature > 0.0f) ? req.temperature : 0.0f;
        host_in.rng_seeds[batch_idx] = req.rng_seed;
        host_in.rng_counters[batch_idx] = req.rng_counter;
        host_in.has_gumbel[batch_idx] = use_gumbel ? uint8_t{1} : uint8_t{0};
        host_in.block_ids[batch_idx * block_tokens] = safe_anchor;
        for (int pos = 1; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(req.slot_id, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(req.slot_id, layer);
        }
        batch_request_indices_[static_cast<std::size_t>(batch_idx)] = request_idx;
        batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)] =
            std::min({req.max_draft_tokens, max_tokens_, block_tokens - 1});
    }
    for (int batch_idx = active_slot_count; batch_idx < exec_slots; ++batch_idx) {
        host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
        host_in.prefix_lens[batch_idx] = 0;
        host_in.temperatures[batch_idx] = 0.0f;
        host_in.rng_seeds[batch_idx] = 0;
        host_in.rng_counters[batch_idx] = 0;
        host_in.has_gumbel[batch_idx] = 0;
        for (int pos = 0; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(0, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(0, layer);
        }
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* embed_base = static_cast<const std::byte*>(shared_.embed.data);
        const auto* mask_row = embed_base + static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        const int total_rows = exec_slots * block_tokens;
        auto* host_stage = batch_embed_host_stage_.data();
        if (host_stage != nullptr && total_rows <= k_max_batch_draft_rows) {
            const bool need_mask_fill = (staged_embed_block_tokens_ != block_tokens ||
                                         staged_embed_slot_count_ < exec_slots);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const int row_base = batch_idx * block_tokens;
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                std::memcpy(host_stage + static_cast<std::size_t>(row_base) * row_bytes, anchor_row,
                            row_bytes);
                if (need_mask_fill) {
                    for (int pos = 1; pos < block_tokens; ++pos) {
                        std::memcpy(host_stage + static_cast<std::size_t>(row_base + pos) * row_bytes,
                                    mask_row, row_bytes);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, host_stage,
                                       static_cast<std::size_t>(total_rows) * row_bytes,
                                       cudaMemcpyHostToDevice, stream));
        } else {
            if (staged_embed_block_tokens_ != block_tokens) reset_staged_embed_anchors(stream);
            auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_base + static_cast<std::size_t>(batch_idx * block_tokens) * row_bytes,
                    anchor_row, row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        staged_embed_block_tokens_ = block_tokens;
        staged_embed_slot_count_ = exec_slots;
    }

    sync_active_shortlist(stream);
    CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                               cudaMemcpyHostToDevice, stream));
    if (batch_draft_h2d_done_) {
        batch_draft_h2d_done_.record(stream);
        batch_draft_h2d_inflight_ = true;
    }

    auto run_pass = [&]() {
        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream, {}, {shared_.q8_workspace_dev, shared_.q8_workspace_bytes});
        run_draft_pass(ctx, active_tier_, want_tree, exec_slots, block_tokens, tree_tier);
    };
    if (use_cuda_graphs_) {
        kernels::prewarm_topk_attributes();
        const DFlashGraphKey key{.kind = DFlashGraphKind::batch_draft,
                                 .num_slots = exec_slots,
                                 .block_size = block_tokens,
                                 .tier_idx = active_tier_,
                                 .target_nodes = tree_tier,
                                 .flag = want_tree};
        const auto replay = cuda::capture_or_replay(graphs_, key, stream, run_pass);
        if (replay.status == cuda::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            run_pass();
        }
    } else {
        run_pass();
    }

    CUDA_CHECK(cudaMemcpyAsync(&host_params->out, &batch_params_dev_->out,
                               sizeof(BatchDeviceOutputs), cudaMemcpyDeviceToHost, stream));
    batch_draft_done_.record(stream);
    batch_pending_slots_ = active_slot_count;
    spec::BatchProposeHandle handle{};
    handle.slot_count = active_slot_count;
    handle.max_draft_tokens = want_tree ? (tree_nodes - 1) : (block_tokens - 1);
    handle.pending = true;
    handle.has_slot_trees = want_tree;
    handle.tree_nodes = tree_nodes;
    handle.draft_tokens_dev = batch_params_dev_->out.draft_tokens;
    handle.slot_trees_dev = want_tree ? batch_params_dev_->out.slot_trees : nullptr;
    handle.draft_stride_tokens = k_max_block_size;
    handle.request_to_batch_idx.fill(-1);
    handle.draft_counts.fill(0);
    handle.has_slot_draft_counts = true;
    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int req_idx = batch_request_indices_[static_cast<std::size_t>(batch_idx)];
        if (batch_idx < spec::k_max_handle_slots) {
            handle.draft_counts[static_cast<std::size_t>(batch_idx)] =
                static_cast<int8_t>(std::min(handle.max_draft_tokens,
                                             batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)]));
        }
        if (req_idx >= 0 && req_idx < spec::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(batch_idx);
        }
    }
    return handle;
}

void DFlash2::consume_pending_device_draft(const spec::BatchProposeHandle& handle, Stream stream) {
    (void)stream;
    if (!handle.pending) return;
    batch_pending_slots_ = 0;
}

void DFlash2::propose_slots_end(const spec::BatchProposeHandle& handle,
                                std::span<int32_t> out_tokens, std::span<float> out_confs,
                                std::span<int32_t> out_counts, int slot_stride_tokens,
                                Stream stream) {
    (void)stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || batch_pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    cuda::sync_download(batch_draft_done_);
    const BatchDeviceOutputs& host_out =
        reinterpret_cast<const BatchDeviceParams*>(batch_io_pinned_.data())->out;
    for (int batch_idx = 0; batch_idx < batch_pending_slots_; ++batch_idx) {
        const auto request_idx =
            static_cast<std::size_t>(batch_request_indices_[static_cast<std::size_t>(batch_idx)]);
        if (request_idx >= out_counts.size()) continue;
        const int copy_tokens = std::clamp(
            host_out.draft_counts[batch_idx], 0,
            std::min(batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)],
                     slot_stride_tokens));
        if (copy_tokens <= 0) continue;
        const std::size_t dst_offset = request_idx * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* draft_tokens = host_out.draft_tokens + batch_idx * k_max_block_size;
        const float* draft_confs = host_out.draft_confidences + batch_idx * k_max_block_size;
        for (int tok_idx = 0; tok_idx < copy_tokens; ++tok_idx) {
            const std::size_t dst_idx = dst_offset + static_cast<std::size_t>(tok_idx);
            if (dst_idx < out_tokens.size()) out_tokens[dst_idx] = draft_tokens[tok_idx];
            if (dst_idx < out_confs.size()) out_confs[dst_idx] = draft_confs[tok_idx];
        }
        out_counts[request_idx] = copy_tokens;
    }
    batch_pending_slots_ = 0;
}

}  // namespace seppia::spec::dflash2
