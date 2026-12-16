#include "models/common/dflash2.h"
#include "models/common/spec_helpers.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>

namespace seppia::dflash2 {

namespace {

constexpr float k_batch_draft_temp_scale = 0.80f;

}

std::byte* DFlash2::slot_ring_base(int32_t slot_id) const noexcept {
    if (slot_id == 0) return kv_ring_base_;
    return static_cast<std::byte*>(extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].data());
}

__nv_bfloat16* DFlash2::slot_layer_k_ring(int32_t slot_id, int layer) const noexcept {
    const std::size_t layer_kv_bytes =
        kv_ring_bytes_ / (2u * static_cast<std::size_t>(std::max(1, cfg_.num_layers)));
    const std::size_t off = static_cast<std::size_t>(layer) * 2u * layer_kv_bytes;
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + off);
}

__nv_bfloat16* DFlash2::slot_layer_v_ring(int32_t slot_id, int layer) const noexcept {
    const std::size_t layer_kv_bytes =
        kv_ring_bytes_ / (2u * static_cast<std::size_t>(std::max(1, cfg_.num_layers)));
    const std::size_t off = static_cast<std::size_t>(layer) * 2u * layer_kv_bytes + layer_kv_bytes;
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + off);
}

draft::SlotCaps DFlash2::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_max_batch_draft_slots;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = kv_ring_bytes_;
    return caps;
}

void DFlash2::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    last_stream_ = stream;
    batch_draft_graphs_.clear(stream);
    extra_kv_rings_.clear();
    const int target = std::clamp(neural_slots, 1, k_max_batch_draft_slots);
    slot_count_ = target;
    slots_initialized_ = true;
    slot_lengths_.assign(static_cast<std::size_t>(slot_count_), 0);
    batch_pending_slots_ = 0;
    batch_pending_block_size_ = 0;
    batch_embed_last_blk_ = 0;
    batch_embed_last_count_ = 0;

    if (slot_count_ > 1) {
        extra_kv_rings_.reserve(static_cast<std::size_t>(slot_count_ - 1));
        for (int s = 1; s < slot_count_; ++s) {
            cuda::DeviceBuffer buf(kv_ring_bytes_);
            buf.zero_async(stream);
            extra_kv_rings_.push_back(std::move(buf));
        }
    }

    auto pin_in = cuda::try_pin(sizeof(BatchDeviceInputs));
    if (!pin_in) {
        perf::state().note("unpinned_host", "dflash2: batch input buffer fell back to pageable");
    }
    batch_in_pinned_ =
        pin_in ? std::move(*pin_in) : cuda::PinnedHost::unpinned(sizeof(BatchDeviceInputs));

    auto pin_out = cuda::try_pin(sizeof(BatchDeviceOutputs));
    if (!pin_out) {
        perf::state().note("unpinned_host", "dflash2: batch output buffer fell back to pageable");
    }
    batch_out_pinned_ =
        pin_out ? std::move(*pin_out) : cuda::PinnedHost::unpinned(sizeof(BatchDeviceOutputs));

    if (!batch_draft_done_) batch_draft_done_ = cuda::Event::create();

    const std::size_t tap_row_bytes =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size) *
        sizeof(__nv_bfloat16);
    batch_commit_taps_buf_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(k_max_batch_draft_rows) * tap_row_bytes);

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        batch_embed_stage_buf_ =
            cuda::DeviceBuffer(static_cast<std::size_t>(k_max_batch_draft_rows) * row_bytes);
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        auto* dst_base = static_cast<std::byte*>(batch_embed_stage_buf_.data());
        for (int r = 0; r < k_max_batch_draft_rows; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(r) * row_bytes, mask_row,
                                       row_bytes, cudaMemcpyHostToDevice, stream));
        }
    }
}

void DFlash2::reset_slot(int32_t slot_id, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (slot_id == 0) {
        reset(stream);
        if (!slot_lengths_.empty()) slot_lengths_[0] = 0;
        return;
    }
    extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
    if (slot_id < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(slot_id)] = 0;
    }
}

void DFlash2::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_) return;
    const int clamped = std::max(0, prefix_tokens);
    if (slot_id == 0) length_ = clamped;
    if (slot_id < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(slot_id)] = clamped;
    }
}

void DFlash2::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                           const uint16_t* taps_bf16_dev, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) return;
    if (slot_id == 0) {
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
        if (!slot_lengths_.empty()) slot_lengths_[0] = length_;
        return;
    }
    observe_tokens(tokens);
    const int rows = static_cast<int>(tokens.size());
    int skip = 0;
    if (rows > ring_slots_) skip = rows - ring_slots_;
    const std::size_t tap_stride =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    const auto* base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    for (int off = skip; off < rows; off += k_ctx_chunk_rows) {
        const int n = std::min(k_ctx_chunk_rows, rows - off);
        const BatchCommitSeg seg{slot_id, 0, n, static_cast<int64_t>(start_token_pos + off)};
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit_segs(c, base + static_cast<std::size_t>(off) * tap_stride, n, &seg, 1);
    }
    if (slot_id < static_cast<int>(slot_lengths_.size())) {
        slot_lengths_[static_cast<std::size_t>(slot_id)] = start_token_pos + rows;
    }
}

void DFlash2::observe_slots(std::span<const draft::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                            Stream stream) {
    last_stream_ = stream;
    if (slots.empty() || taps_bf16_dev == nullptr || tap_row_stride_elems <= 0) return;

    const int tap_cols = cfg_.num_taps() * cfg_.hidden_size;
    std::array<BatchCommitSeg, k_max_batch_draft_slots> segs{};
    std::array<int, k_max_batch_draft_slots> src_row_offs{};
    int num_segs = 0;
    int total_rows = 0;
    bool contiguous = (tap_row_stride_elems == tap_cols);
    bool overflow = false;

    for (const auto& s : slots) {
        if (s.slot_id < 0 || s.slot_id >= slot_count_ || s.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(s.offset_rows);
        const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        observe_tokens(accepted_token_ids.subspan(off, cnt));
        if (num_segs >= k_max_batch_draft_slots) {
            overflow = true;
            break;
        }
        if (s.offset_rows != total_rows) contiguous = false;
        segs[static_cast<std::size_t>(num_segs)] =
            BatchCommitSeg{s.slot_id, total_rows, s.accepted_tokens,
                           static_cast<int64_t>(std::max(0, s.start_pos - 1))};
        src_row_offs[static_cast<std::size_t>(num_segs)] = s.offset_rows;
        total_rows += s.accepted_tokens;
        ++num_segs;
    }

    if (num_segs == 0 || total_rows == 0) return;

    const bool can_pack =
        !overflow && total_rows <= k_ctx_chunk_rows &&
        (contiguous || (total_rows <= k_max_batch_draft_rows && batch_commit_taps_buf_.data() != nullptr));
    if (!can_pack) {
        for (const auto& s : slots) {
            if (s.slot_id < 0 || s.slot_id >= slot_count_ || s.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(s.offset_rows);
            const auto cnt = static_cast<std::size_t>(s.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            const uint16_t* ptr =
                taps_bf16_dev + static_cast<int64_t>(s.offset_rows) * tap_row_stride_elems;
            observe_slot(s.slot_id, std::max(0, s.start_pos - 1),
                         accepted_token_ids.subspan(off, cnt), ptr, stream);
        }
        return;
    }

    const __nv_bfloat16* commit_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (!contiguous) {
        auto* dst = static_cast<__nv_bfloat16*>(batch_commit_taps_buf_.data());
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(tap_cols) * sizeof(__nv_bfloat16);
        for (int i = 0; i < num_segs; ++i) {
            const BatchCommitSeg& seg = segs[static_cast<std::size_t>(i)];
            const int src_row = src_row_offs[static_cast<std::size_t>(i)];
            if (tap_row_stride_elems == tap_cols) {
                CUDA_CHECK(cudaMemcpyAsync(
                    dst + static_cast<std::size_t>(seg.row_offset) * static_cast<std::size_t>(tap_cols),
                    src + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(tap_cols),
                    static_cast<std::size_t>(seg.row_count) * row_bytes, cudaMemcpyDeviceToDevice,
                    stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    dst + static_cast<std::size_t>(seg.row_offset) * static_cast<std::size_t>(tap_cols),
                    row_bytes,
                    src + static_cast<std::size_t>(src_row) *
                              static_cast<std::size_t>(tap_row_stride_elems),
                    static_cast<std::size_t>(tap_row_stride_elems) * sizeof(__nv_bfloat16),
                    row_bytes, static_cast<std::size_t>(seg.row_count), cudaMemcpyDeviceToDevice,
                    stream));
            }
        }
        commit_ptr = dst;
    }

    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
    run_commit_segs(c, commit_ptr, total_rows, segs.data(), num_segs);
    for (int i = 0; i < num_segs; ++i) {
        const BatchCommitSeg& seg = segs[static_cast<std::size_t>(i)];
        const int end_len = static_cast<int>(seg.start_pos) + seg.row_count;
        if (seg.slot_id == 0) length_ = end_len;
        if (seg.slot_id < static_cast<int>(slot_lengths_.size())) {
            slot_lengths_[static_cast<std::size_t>(seg.slot_id)] = end_len;
        }
    }
}

draft::BatchProposeHandle DFlash2::propose_slots_begin(draft::Source source,
                                                       std::span<const draft::ProposeSlot> slots,
                                                       int verify_row_cap, Stream stream) {
    last_stream_ = stream;
    batch_pending_slots_ = 0;
    batch_pending_block_size_ = 0;
    if (source != draft::Source::neural || slots.empty() || cfg_.num_layers > k_max_batch_layers) {
        return {};
    }

    if (batch_in_pinned_.data() == nullptr || batch_out_pinned_.data() == nullptr ||
        !batch_draft_done_) {
        init_slots(slot_count_, 0, stream);
    }

    std::array<int, k_max_batch_draft_slots> valid_idx{};
    int count = 0;
    for (std::size_t i = 0; i < slots.size() && count < k_max_batch_draft_slots; ++i) {
        const auto& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        valid_idx[static_cast<std::size_t>(count++)] = static_cast<int>(i);
    }
    if (count == 0) return {};

    std::sort(valid_idx.begin(), valid_idx.begin() + count, [&](int a, int b) {
        return slots[static_cast<std::size_t>(a)].slot_id <
               slots[static_cast<std::size_t>(b)].slot_id;
    });

    const int blk = batch_block_size(count, verify_row_cap, cfg_.block_size);
    auto* host_in = reinterpret_cast<BatchDeviceInputs*>(batch_in_pinned_.data());
    host_in->num_slots = count;
    host_in->block_size = blk;

    for (int bi = 0; bi < count; ++bi) {
        const int orig = valid_idx[static_cast<std::size_t>(bi)];
        const auto& req = slots[static_cast<std::size_t>(orig)];
        const int32_t safe_anchor = draft::sanitize_token_id(req.anchor_token_id, cfg_.mask_token_id);
        const std::array<int32_t, 1> anchor_arr{safe_anchor};
        observe_tokens(anchor_arr);

        host_in->anchor_tokens[bi] = safe_anchor;
        host_in->prefix_lens[bi] = static_cast<int64_t>(req.token_pos);
        const bool use_gumbel = req.has_gumbel_coupling && (req.temperature > 0.0f);
        const float draft_temp =
            use_gumbel ? req.temperature
                       : (req.temperature > 0.0f ? (req.temperature * k_batch_draft_temp_scale) : 0.0f);
        host_in->temperatures[bi] = draft_temp;
        host_in->rng_seeds[bi] = req.rng_seed;
        host_in->rng_counters[bi] = req.rng_counter;
        host_in->has_gumbel[bi] = use_gumbel ? uint8_t{1} : uint8_t{0};
        host_in->block_ids[bi * blk] = safe_anchor;
        for (int j = 1; j < blk; ++j) host_in->block_ids[bi * blk + j] = cfg_.mask_token_id;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            host_in->k_rings[l][bi] = slot_layer_k_ring(req.slot_id, l);
            host_in->v_rings[l][bi] = slot_layer_v_ring(req.slot_id, l);
        }
        batch_orig_idx_[static_cast<std::size_t>(bi)] = orig;
        batch_max_take_[static_cast<std::size_t>(bi)] =
            std::min({req.max_draft_tokens, max_tokens_, blk - 1});
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        auto* dst_base = static_cast<std::byte*>(batch_embed_stage_buf_.data());
        const auto* embed_base = static_cast<const std::byte*>(shared_.embed.data);
        if (batch_embed_last_blk_ > 0 && batch_embed_last_blk_ != blk) {
            const std::byte* mask_row =
                embed_base + static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
            for (int pi = 0; pi < batch_embed_last_count_; ++pi) {
                const int old_row = pi * batch_embed_last_blk_;
                if (old_row < k_max_batch_draft_rows) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst_base + static_cast<std::size_t>(old_row) * row_bytes, mask_row,
                        row_bytes, cudaMemcpyHostToDevice, stream));
                }
            }
        }
        for (int bi = 0; bi < count; ++bi) {
            const std::byte* anchor_row =
                embed_base + static_cast<std::size_t>(host_in->anchor_tokens[bi]) * row_bytes;
            CUDA_CHECK(cudaMemcpyAsync(
                dst_base + static_cast<std::size_t>(bi * blk) * row_bytes, anchor_row, row_bytes,
                cudaMemcpyHostToDevice, stream));
        }
        batch_embed_last_blk_ = blk;
        batch_embed_last_count_ = count;
    }

    sync_active_shortlist(stream);
    CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, host_in, sizeof(BatchDeviceInputs),
                               cudaMemcpyHostToDevice, stream));

    if (use_cuda_graphs_) {
        const BatchGraphKey key{count, blk, active_tier_};
        if (!batch_draft_graphs_.contains(key)) {
            nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_batch_draft_pass(warm, count, blk, active_tier_);
            cuda::sync_setup(stream);
        }
        const auto res = model::capture_or_replay(
            batch_draft_graphs_, key, stream, [this, stream, count, blk]() {
                nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                run_batch_draft_pass(c, count, blk, active_tier_);
            });
        if (res.status == model::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_graph_fallback",
                               res.error ? res.error : "capture_fallback");
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_batch_draft_pass(c, count, blk, active_tier_);
        }
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_batch_draft_pass(c, count, blk, active_tier_);
    }

    CUDA_CHECK(cudaMemcpyAsync(batch_out_pinned_.data(), &batch_params_dev_->out,
                               sizeof(BatchDeviceOutputs), cudaMemcpyDeviceToHost, stream));
    batch_draft_done_.record(stream);
    batch_pending_slots_ = count;
    batch_pending_block_size_ = blk;
    return draft::BatchProposeHandle{count, blk - 1, true};
}

void DFlash2::propose_slots_end(const draft::BatchProposeHandle& handle,
                                std::span<int32_t> out_tokens, std::span<float> out_confs,
                                std::span<int32_t> out_counts, int slot_stride_tokens,
                                Stream stream) {
    (void)stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || batch_pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    cuda::sync_download(batch_draft_done_);
    const auto* host_out = reinterpret_cast<const BatchDeviceOutputs*>(batch_out_pinned_.data());
    for (int bi = 0; bi < batch_pending_slots_; ++bi) {
        const auto orig = static_cast<std::size_t>(batch_orig_idx_[static_cast<std::size_t>(bi)]);
        if (orig >= out_counts.size()) continue;
        const int raw_count = host_out->draft_counts[bi];
        const int take =
            std::clamp(raw_count, 0, std::min(batch_max_take_[static_cast<std::size_t>(bi)],
                                              slot_stride_tokens));
        if (take <= 0) continue;
        const std::size_t dst_off = orig * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* toks = host_out->draft_tokens + bi * k_max_block_size;
        const float* confs = host_out->draft_confidences + bi * k_max_block_size;
        for (int j = 0; j < take; ++j) {
            if (dst_off + static_cast<std::size_t>(j) < out_tokens.size()) {
                out_tokens[dst_off + static_cast<std::size_t>(j)] = toks[j];
            }
            if (dst_off + static_cast<std::size_t>(j) < out_confs.size()) {
                out_confs[dst_off + static_cast<std::size_t>(j)] = confs[j];
            }
        }
        out_counts[orig] = take;
    }
    batch_pending_slots_ = 0;
    batch_pending_block_size_ = 0;
}

}
