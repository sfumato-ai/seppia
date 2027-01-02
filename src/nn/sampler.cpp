#include "nn/sampler.h"

#include "core/os.h"
#include "core/perf.h"
#include "core/scope.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/logprob.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <numeric>

namespace seppia::nn {
namespace {

constexpr std::size_t k_align = 256;

struct BumpCalc {
    std::size_t bytes = 0;

    std::size_t add(std::size_t n, std::size_t align = k_align) noexcept {
        bytes = math::align_up(bytes, align);
        const std::size_t off = bytes;
        bytes += n;
        return off;
    }
};

}  // namespace

bool fill_constrained_bitmasks(TokenConstraint* constraint, std::span<const int32_t> draft_tokens,
                               uint32_t* host_dst, int words, int stride_words) {
    if (constraint == nullptr) return false;
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    SEPPIA_CHECK(rows <= kernels::k_max_spec_verify_rows,
                 "fill_constrained_bitmasks: rows exceed k_max_spec_verify_rows");
    const int mark = constraint->checkpoint();
    const core::ScopeExit rollback{[constraint, mark] { constraint->rollback_to(mark); }};
    bool any_masked = false;
    std::bitset<kernels::k_max_spec_verify_rows> unmasked_bits{};
    for (int r = 0; r < rows; ++r) {
        uint32_t* row_dst = host_dst + static_cast<std::size_t>(r) * stride_words;
        if (constraint->is_active() && constraint->fill_bitmask(row_dst, words)) {
            any_masked = true;
        } else {
            unmasked_bits.set(static_cast<std::size_t>(r));
        }
        if (r < static_cast<int>(draft_tokens.size())) {
            constraint->accept(draft_tokens[static_cast<std::size_t>(r)]);
        }
    }
    if (!any_masked) return false;
    for (int r = 0; r < rows; ++r) {
        if (unmasked_bits.test(static_cast<std::size_t>(r))) {
            std::memset(host_dst + static_cast<std::size_t>(r) * stride_words, 0xFF,
                        static_cast<std::size_t>(words) * sizeof(uint32_t));
        }
    }
    return true;
}

const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                  float* dst_logits_dev, int vocab, int64_t logits_stride_elems,
                                  TokenConstraint* constraint, Stream stream) {
    if (constraint == nullptr || !constraint->is_active()) return logits_dev;
    if (!constraint->fill_bitmask(bm.host_words, bm.words)) return logits_dev;
    if (logits_dev != dst_logits_dev) {
        CUDA_CHECK(cudaMemcpyAsync(dst_logits_dev, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words,
                               static_cast<std::size_t>(bm.words) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(dst_logits_dev, bm.dev_words, 1, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
    return dst_logits_dev;
}

void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                         int64_t logits_stride_elems, std::span<const int32_t> draft_tokens,
                         TokenConstraint* constraint, Stream stream) {
    if (!fill_constrained_bitmasks(constraint, draft_tokens, bm.host_words, bm.words,
                                   bm.stride_words)) {
        return;
    }
    const int rows = static_cast<int>(draft_tokens.size()) + 1;
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(bm.stride_words) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words, bytes, cudaMemcpyHostToDevice, stream));
    kernels::head::apply_bitmask(logits_dev, bm.dev_words, rows, vocab, logits_stride_elems,
                                 bm.stride_words, stream);
}

SlotSampler::~SlotSampler() noexcept {
    if (stage_h2d_inflight_ && stage_h2d_ev_) {
        cuda::drain_teardown(stage_h2d_ev_);
        stage_h2d_inflight_ = false;
    }
    if (bias_h2d_inflight_ && bias_h2d_ev_) {
        cuda::drain_teardown(bias_h2d_ev_);
        bias_h2d_inflight_ = false;
    }
}

std::size_t SlotSampler::per_slot_state_bytes(int vocab_size) noexcept {
    return sampler_per_slot_state_bytes(vocab_size);
}

std::size_t SlotSampler::per_verify_row_bytes(int vocab_size) noexcept {
    return sampler_per_verify_row_bytes(vocab_size);
}

void SlotSampler::init(int vocab_size, int max_slots, int max_rows, Stream stream,
                   float default_softcap, int pruned_max_m, int pruned_max_k) {
    SEPPIA_CHECK(vocab_size > 0 && max_slots >= 1 && max_slots <= k_max_active_slots &&
                     max_rows >= max_slots && max_rows <= k_max_spec_verify_rows,
                 "models::SlotSampler::init: invalid dimensions");
    SEPPIA_CHECK(stream != nullptr, "models::SlotSampler::init: explicit stream required");
    vocab_size_ = vocab_size;
    max_slots_ = max_slots;
    max_rows_ = max_rows;
    default_softcap_ = default_softcap;
    pruned_max_m_ = pruned_max_m;
    pruned_max_k_ = pruned_max_k;
    bitmask_words_ = (vocab_size_ + 31) / 32;
    bitmask_stride_words_ = math::align_up(bitmask_words_, 64);

    BumpCalc dev{};
    const std::size_t off_in = dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotInput));
    const std::size_t off_samp =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotSampling));
    const std::size_t off_mods =
        dev.add(static_cast<std::size_t>(k_max_active_slots) *
                sizeof(kernels::head::SlotModifierArgs));
    const std::size_t off_draft =
        dev.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t off_out =
        dev.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t off_acc =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t));
    const std::size_t off_err =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotError));
    const std::size_t off_tree_commits =
        dev.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit));
    const std::size_t off_bm = dev.add(static_cast<std::size_t>(max_slots_) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t));
    const std::size_t off_counts =
        dev.add(static_cast<std::size_t>(max_slots_) * static_cast<std::size_t>(vocab_size_) *
                sizeof(uint32_t));
    const std::size_t off_ptok =
        dev.add(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t));
    const std::size_t off_bids =
        dev.add(static_cast<std::size_t>(max_slots_) * k_max_logit_bias * sizeof(int32_t));
    const std::size_t off_bvals =
        dev.add(static_cast<std::size_t>(max_slots_) * k_max_logit_bias * sizeof(float));
    const std::size_t off_single = dev.add(static_cast<std::size_t>(vocab_size_) * sizeof(float));

    dev_arena_.resize(dev.bytes, stream);
    auto* dbase = static_cast<std::byte*>(dev_arena_.data());
    dev_slot_inputs_ = reinterpret_cast<SlotInput*>(dbase + off_in);
    dev_slot_sampling_ = reinterpret_cast<SlotSampling*>(dbase + off_samp);
    dev_slot_modifiers_ = reinterpret_cast<kernels::head::SlotModifierArgs*>(dbase + off_mods);
    dev_draft_token_ids_ = reinterpret_cast<int32_t*>(dbase + off_draft);
    dev_sampled_tokens_ = reinterpret_cast<int32_t*>(dbase + off_out);
    dev_slot_accepted_tokens_ = reinterpret_cast<int32_t*>(dbase + off_acc);
    dev_slot_errors_ = reinterpret_cast<SlotError*>(dbase + off_err);
    dev_slot_tree_commits_ =
        reinterpret_cast<kernels::SlotTreeCommit*>(dbase + off_tree_commits);
    dev_bitmasks_ = reinterpret_cast<uint32_t*>(dbase + off_bm);
    dev_penalty_counts_ = reinterpret_cast<uint32_t*>(dbase + off_counts);
    dev_penalty_tokens_ = reinterpret_cast<int32_t*>(dbase + off_ptok);
    dev_bias_ids_ = reinterpret_cast<int32_t*>(dbase + off_bids);
    dev_bias_vals_ = reinterpret_cast<float*>(dbase + off_bvals);
    dev_single_logits_scratch_ = reinterpret_cast<float*>(dbase + off_single);
    CUDA_CHECK(cudaMemsetAsync(dev_slot_modifiers_, 0,
                               static_cast<std::size_t>(k_max_active_slots) *
                                   sizeof(kernels::head::SlotModifierArgs),
                               stream));
    CUDA_CHECK(cudaMemsetAsync(dbase + off_out, 0, off_bm - off_out, stream));
    dev_modifiers_dirty_slots_ = 0;
    resize_head_workspace(max_rows_, stream);

    BumpCalc host{};
    const std::size_t hoff_in =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotInput));
    const std::size_t hoff_samp =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotSampling));
    const std::size_t hoff_mods =
        host.add(static_cast<std::size_t>(k_max_active_slots) *
                 sizeof(kernels::head::SlotModifierArgs));
    const std::size_t hoff_draft =
        host.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t hoff_out =
        host.add(static_cast<std::size_t>(k_max_spec_verify_rows) * sizeof(int32_t));
    const std::size_t hoff_acc =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t));
    const std::size_t hoff_err =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(SlotError));
    const std::size_t hoff_tree_commits =
        host.add(static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit));
    const std::size_t hoff_bm = host.add(static_cast<std::size_t>(max_slots_) *
                                         static_cast<std::size_t>(bitmask_stride_words_) *
                                         sizeof(uint32_t));
    const std::size_t hoff_ptok =
        host.add(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t));
    const std::size_t hoff_bids = host.add(static_cast<std::size_t>(max_slots_) *
                                           k_max_logit_bias * sizeof(int32_t));
    const std::size_t hoff_bvals = host.add(static_cast<std::size_t>(max_slots_) *
                                            k_max_logit_bias * sizeof(float));

    if (stage_h2d_inflight_ && stage_h2d_ev_) {
        cuda::drain_teardown(stage_h2d_ev_);
        stage_h2d_inflight_ = false;
    }
    if (bias_h2d_inflight_ && bias_h2d_ev_) {
        cuda::drain_teardown(bias_h2d_ev_);
        bias_h2d_inflight_ = false;
    }
    host_pinned_ = cuda::PinnedHost{};
    host_pageable_.clear();
    if (!stage_h2d_ev_) stage_h2d_ev_ = cuda::Event::create(cudaEventDisableTiming);
    if (!bias_h2d_ev_) bias_h2d_ev_ = cuda::Event::create(cudaEventDisableTiming);
    auto pinned = cuda::try_pin(host.bytes, 0, nullptr,
                                "slot_meta_pageable");
    if (pinned.has_value()) {
        host_pinned_ = std::move(*pinned);
        host_base_ = static_cast<std::byte*>(host_pinned_.data());
    } else {
        perf::state().note_engine("slot_meta_pageable",
                                  "pinned staging budget exhausted; using pageable host buffer");
        host_pageable_.resize(host.bytes);
        host_base_ = host_pageable_.data();
    }

    host_slot_inputs_ = reinterpret_cast<SlotInput*>(host_base_ + hoff_in);
    host_slot_sampling_ = reinterpret_cast<SlotSampling*>(host_base_ + hoff_samp);
    host_slot_modifiers_ =
        reinterpret_cast<kernels::head::SlotModifierArgs*>(host_base_ + hoff_mods);
    host_draft_token_ids_ = reinterpret_cast<int32_t*>(host_base_ + hoff_draft);
    host_sampled_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_out);
    host_slot_accepted_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_acc);
    host_slot_errors_ = reinterpret_cast<SlotError*>(host_base_ + hoff_err);
    host_slot_tree_commits_ =
        reinterpret_cast<kernels::SlotTreeCommit*>(host_base_ + hoff_tree_commits);
    host_bitmasks_ = reinterpret_cast<uint32_t*>(host_base_ + hoff_bm);
    host_penalty_tokens_ = reinterpret_cast<int32_t*>(host_base_ + hoff_ptok);
    host_bias_ids_ = reinterpret_cast<int32_t*>(host_base_ + hoff_bids);
    host_bias_vals_ = reinterpret_cast<float*>(host_base_ + hoff_bvals);
    std::fill_n(host_slot_modifiers_, k_max_active_slots, kernels::head::SlotModifierArgs{});

    slot_penalties_.assign(static_cast<std::size_t>(max_slots_), SlotPenalty{});
    host_logprobs_.clear();
    logprob_row_pinned_ = cuda::PinnedHost{};
    host_logprob_row_.clear();
}

void SlotSampler::resize_head_workspace(int max_rows, Stream stream) {
    const auto head_wb = kernels::head::workspace_bytes(max_rows);
    BumpCalc hws{};
    const std::size_t off_hws = hws.add(head_wb.scratch_bytes);
    const std::size_t off_hzero = hws.add(head_wb.counter_bytes);
    head_ws_arena_.resize(hws.bytes, stream);
    auto* const hbase = static_cast<std::byte*>(head_ws_arena_.data());
    head_ws_.scratch = hbase + off_hws;
    head_ws_.scratch_bytes = head_wb.scratch_bytes;
    head_ws_.counters = reinterpret_cast<uint32_t*>(hbase + off_hzero);
    head_ws_.counter_bytes = head_wb.counter_bytes;
    if (head_wb.counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(head_ws_.counters, 0, head_wb.counter_bytes, stream));
    }
}

void SlotSampler::grow_spec_rows(int vocab_size, int want_slots, int want_rows, Stream stream,
                             float default_softcap, int pruned_max_k) {
    if (!is_initialized() || vocab_size_ != vocab_size) {
        const int clamped_pruned_m =
            std::min(want_rows, kernels::head::pruned::k_max_batch_rows);
        init(vocab_size, want_slots, want_rows, stream, default_softcap, clamped_pruned_m,
             pruned_max_k);
        return;
    }

    const int target_slots = std::max(max_slots_, want_slots);
    const int target_rows = std::max(max_rows_, want_rows);
    if (target_slots == max_slots_) {
        SEPPIA_CHECK(target_rows <= k_max_spec_verify_rows,
                     "models::SlotSampler::grow_spec_rows: target_rows out of range");
        resize_head_workspace(target_rows, stream);
        max_rows_ = target_rows;
        return;
    }

    const int old_slots = max_slots_;
    const float old_softcap = default_softcap_;
    const int old_pruned_m = pruned_max_m_;
    const int old_pruned_k = pruned_max_k_;
    std::vector<SlotPenalty> old_penalties = std::move(slot_penalties_);
    cuda::Arena old_dev_arena = std::move(dev_arena_);
    const uint32_t* const old_counts = dev_penalty_counts_;
    const int32_t* const old_bias_ids = dev_bias_ids_;
    const float* const old_bias_vals = dev_bias_vals_;

    init(vocab_size, target_slots, target_rows, stream, old_softcap, old_pruned_m, old_pruned_k);

    bool copied = false;
    for (int slot_id = 0; slot_id < old_slots; ++slot_id) {
        const auto idx = static_cast<std::size_t>(slot_id);
        const auto& src = old_penalties[idx];
        if (!src.active) continue;
        slot_penalties_[idx] = src;
        if (src.has_penalties && old_counts != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                slot_counts_dev(slot_id),
                old_counts + idx * static_cast<std::size_t>(vocab_size_),
                static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t),
                cudaMemcpyDeviceToDevice, stream));
            copied = true;
        }
        if (src.num_biases > 0 && old_bias_ids != nullptr && old_bias_vals != nullptr) {
            const std::size_t off = idx * k_max_logit_bias;
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_ids_ + off, old_bias_ids + off,
                                       static_cast<std::size_t>(src.num_biases) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_vals_ + off, old_bias_vals + off,
                                       static_cast<std::size_t>(src.num_biases) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            copied = true;
        }
    }
    if (copied) cuda::sync_setup(stream);
}

void SlotSampler::reset_slot(int slot_id, Stream stream) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    const bool had_penalties = sp.has_penalties;
    sp = SlotPenalty{};
    if (had_penalties && dev_penalty_counts_ != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(slot_counts_dev(slot_id), 0,
                                   static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t),
                                   stream));
    }
}

void SlotSampler::copy_slot(int dst_slot, int src_slot, Stream stream) {
    if (dst_slot < 0 || dst_slot >= max_slots_ || src_slot < 0 || src_slot >= max_slots_ ||
        dst_slot == src_slot) {
        return;
    }
    slot_penalties_[static_cast<std::size_t>(dst_slot)] =
        slot_penalties_[static_cast<std::size_t>(src_slot)];
    const auto& dst = slot_penalties_[static_cast<std::size_t>(dst_slot)];
    if (dst.has_penalties) {
        CUDA_CHECK(cudaMemcpyAsync(slot_counts_dev(dst_slot), slot_counts_dev(src_slot),
                                   static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (dst.num_biases > 0) {
        const std::size_t off_d = static_cast<std::size_t>(dst_slot) * k_max_logit_bias;
        const std::size_t off_s = static_cast<std::size_t>(src_slot) * k_max_logit_bias;
        CUDA_CHECK(cudaMemcpyAsync(dev_bias_ids_ + off_d, dev_bias_ids_ + off_s,
                                   static_cast<std::size_t>(dst.num_biases) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev_bias_vals_ + off_d, dev_bias_vals_ + off_s,
                                   static_cast<std::size_t>(dst.num_biases) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void SlotSampler::set_slot_modifiers(int slot_id, const Sampling& sampling,
                                 std::span<const int32_t> history_ids, Stream stream) {
    if (!is_initialized()) return;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "models::SlotSampler::set_slot_modifiers: slot_id out of range");
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    sp = SlotPenalty{};
    sp.params = kernels::head::PenaltyParams{sampling.presence_penalty, sampling.frequency_penalty,
                                             sampling.repeat_penalty};
    sp.has_penalties = sampling.has_penalties();
    sp.repeat_last_n = sampling.repeat_last_n;

    if (!sampling.logit_bias.empty()) {
        const std::size_t off = static_cast<std::size_t>(slot_id) * k_max_logit_bias;
        if (bias_h2d_inflight_ && bias_h2d_ev_) {
            cuda::sync_stage(bias_h2d_ev_);
            bias_h2d_inflight_ = false;
        }
        int32_t* const slot_host_ids = host_bias_ids_ + off;
        float* const slot_host_vals = host_bias_vals_ + off;
        for (const auto& [id, bias] : sampling.logit_bias) {
            if (sp.num_biases >= k_max_logit_bias) break;
            if (id < 0 || id >= vocab_size_ || bias == 0.0f || !std::isfinite(bias)) continue;
            slot_host_ids[sp.num_biases] = id;
            slot_host_vals[sp.num_biases] = bias;
            ++sp.num_biases;
        }
        if (sp.num_biases > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_ids_ + off, slot_host_ids,
                                       static_cast<std::size_t>(sp.num_biases) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dev_bias_vals_ + off, slot_host_vals,
                                       static_cast<std::size_t>(sp.num_biases) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            try {
                bias_h2d_ev_.record(stream);
                bias_h2d_inflight_ = true;
            } catch (...) {
                cuda::drain_teardown(stream);
                bias_h2d_inflight_ = false;
                throw;
            }
        }
    }

    sp.active = sp.has_penalties || sp.num_biases > 0;
    if (!sp.has_penalties) return;

    CUDA_CHECK(cudaMemsetAsync(slot_counts_dev(slot_id), 0,
                               static_cast<std::size_t>(vocab_size_) * sizeof(uint32_t), stream));
    if (sp.repeat_last_n > 0) {
        sp.ring.reserve(static_cast<std::size_t>(sp.repeat_last_n));
    }
    if (!history_ids.empty()) {
        std::span<const int32_t> seed_span = history_ids;
        if (sp.repeat_last_n > 0 && static_cast<int>(seed_span.size()) > sp.repeat_last_n) {
            seed_span = seed_span.subspan(seed_span.size() - static_cast<std::size_t>(sp.repeat_last_n));
        }
        if (sp.repeat_last_n > 0) {
            sp.ring.assign(seed_span.begin(), seed_span.end());
            sp.ring_head = 0;
        }
        std::size_t off = 0;
        while (off < seed_span.size()) {
            const std::size_t chunk = std::min<std::size_t>(
                seed_span.size() - off, static_cast<std::size_t>(k_penalty_chunk_tokens));
            std::memcpy(host_penalty_tokens_, seed_span.data() + off, chunk * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(dev_penalty_tokens_, host_penalty_tokens_,
                                       chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_,
                                               static_cast<int>(chunk), 1, vocab_size_, stream);
            off += chunk;
            cuda::sync_download(stream);
            stage_h2d_inflight_ = false;
            bias_h2d_inflight_ = false;
        }
    }
}

bool SlotSampler::slot_has_modifiers(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    return slot_penalties_[static_cast<std::size_t>(slot_id)].active;
}

bool SlotSampler::slot_uses_modifiers(const BatchRequest& req, int slot_idx) const noexcept {
    if (slot_idx < 0 || slot_idx >= req.active_slots) return false;
    const SlotSampling& sampling = req.sampling[static_cast<std::size_t>(slot_idx)];
    const int slot_id = req.slots[static_cast<std::size_t>(slot_idx)].slot_id;
    return sampling.has_modifiers || slot_has_modifiers(slot_id);
}

SamplerGraphKey SlotSampler::pick_graph_key(const BatchRequest& req, bool has_pruned,
                                        bool has_s8tc_q6k) const noexcept {
    SamplerGraphKey key{};
    bool can_fast_head = (req.active_slots > 0);
    int max_top_k = 0;
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotSampling& sampling = req.sampling[static_cast<std::size_t>(slot_idx)];
        const bool has_slot_modifiers = slot_uses_modifiers(req, slot_idx);
        const bool slot_wants_lp = wants_logprobs(sampling);
        key.has_bitmask = key.has_bitmask || sampling.has_bitmask;
        key.has_modifiers = key.has_modifiers || has_slot_modifiers;
        key.has_logprobs = key.has_logprobs || slot_wants_lp;
        key.has_gumbel =
            key.has_gumbel || sampling.has_gumbel_coupling || (sampling.params.temperature > 0.0f);
        if (sampling.has_bitmask || has_slot_modifiers || slot_wants_lp) {
            can_fast_head = false;
            continue;
        }
        const bool is_greedy = (sampling.params.temperature <= 0.0f || sampling.params.top_k == 1);
        const int requested_top_k = is_greedy ? 1 : sampling.params.top_k;
        if (requested_top_k <= 0 || requested_top_k > pruned_max_k_) {
            can_fast_head = false;
        } else if (requested_top_k > max_top_k) {
            max_top_k = requested_top_k;
        }
    }

    if (can_fast_head && max_top_k > 0 && !key.has_bitmask && !key.has_modifiers &&
        !key.has_logprobs) {
        const int total_rows =
            req.verify_bucket_rows > 0 ? req.verify_bucket_rows : req.bucket_slots;
        nn::HeadSampleQuery query{};
        query.m = total_rows;
        query.top_k = max_top_k;
        query.pruned_max_m = pruned_max_m_;
        query.pruned_max_k = pruned_max_k_;
        query.has_pruned = has_pruned;
        query.has_s8tc_q6k = has_s8tc_q6k;
        key.head_path = nn::pick_head_path(query);
        key.pruned_top_k = static_cast<uint16_t>(
            key.head_path == nn::HeadSamplePath::dense_logits ? 0 : max_top_k);
    } else {
        key.head_path = nn::HeadSamplePath::dense_logits;
        key.pruned_top_k = 0;
    }
    return key;
}

void SlotSampler::stage_request(const BatchRequest& req, Stream stream) {
    SEPPIA_CHECK(req.bucket_slots >= 1 && req.bucket_slots <= k_max_active_slots &&
                     req.active_slots >= 0 && req.active_slots <= req.bucket_slots,
                 "models::SlotSampler::stage_request: invalid slot counts");
    if (stage_h2d_inflight_ && stage_h2d_ev_) {
        cuda::sync_stage(stage_h2d_ev_);
        stage_h2d_inflight_ = false;
    }
    const int bucket_slots = req.bucket_slots;
    bool any_modifiers = false;
    for (int slot_idx = 0; slot_idx < bucket_slots; ++slot_idx) {
        host_slot_modifiers_[slot_idx] = kernels::head::SlotModifierArgs{};
        if (slot_idx < req.active_slots) {
            host_slot_inputs_[slot_idx] = req.slots[static_cast<std::size_t>(slot_idx)];
            host_slot_sampling_[slot_idx] = req.sampling[static_cast<std::size_t>(slot_idx)];
            if (host_slot_sampling_[slot_idx].params.softcap <= 0.0f && default_softcap_ > 0.0f) {
                host_slot_sampling_[slot_idx].params.softcap = default_softcap_;
            }
            const int slot_id = host_slot_inputs_[slot_idx].slot_id;
            if (slot_uses_modifiers(req, slot_idx)) any_modifiers = true;
            if (slot_id >= 0 && slot_id < max_slots_) {
                const auto& penalty = slot_penalties_[static_cast<std::size_t>(slot_id)];
                if (penalty.active) {
                    auto& mod_desc = host_slot_modifiers_[slot_idx];
                    mod_desc.has_penalties = penalty.has_penalties;
                    mod_desc.penalties = penalty.params;
                    mod_desc.counts_dev = penalty.has_penalties ? slot_counts_dev(slot_id) : nullptr;
                    mod_desc.num_biases = penalty.num_biases;
                    if (penalty.num_biases > 0) {
                        const std::size_t bias_offset =
                            static_cast<std::size_t>(slot_id) * k_max_logit_bias;
                        mod_desc.bias_ids_dev = dev_bias_ids_ + bias_offset;
                        mod_desc.bias_vals_dev = dev_bias_vals_ + bias_offset;
                    }
                }
            }
        } else {
            host_slot_inputs_[slot_idx] = SlotInput{};
            host_slot_sampling_[slot_idx] = SlotSampling{};
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_inputs_, host_slot_inputs_,
                               static_cast<std::size_t>(bucket_slots) * sizeof(SlotInput),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_sampling_, host_slot_sampling_,
                               static_cast<std::size_t>(bucket_slots) * sizeof(SlotSampling),
                               cudaMemcpyHostToDevice, stream));
    if (any_modifiers) {
        CUDA_CHECK(cudaMemcpyAsync(
            dev_slot_modifiers_, host_slot_modifiers_,
            static_cast<std::size_t>(bucket_slots) * sizeof(kernels::head::SlotModifierArgs),
            cudaMemcpyHostToDevice, stream));
        dev_modifiers_dirty_slots_ = std::max(dev_modifiers_dirty_slots_, bucket_slots);
    } else if (dev_modifiers_dirty_slots_ > 0) {
        for (int slot_idx = bucket_slots; slot_idx < dev_modifiers_dirty_slots_; ++slot_idx) {
            host_slot_modifiers_[slot_idx] = kernels::head::SlotModifierArgs{};
        }
        CUDA_CHECK(cudaMemcpyAsync(
            dev_slot_modifiers_, host_slot_modifiers_,
            static_cast<std::size_t>(dev_modifiers_dirty_slots_) *
                sizeof(kernels::head::SlotModifierArgs),
            cudaMemcpyHostToDevice, stream));
        dev_modifiers_dirty_slots_ = 0;
    }

    if (!req.draft_token_ids.empty()) {
        const std::size_t draft_count = std::min<std::size_t>(
            req.draft_token_ids.size(), static_cast<std::size_t>(k_max_spec_verify_rows));
        std::memcpy(host_draft_token_ids_, req.draft_token_ids.data(),
                    draft_count * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_draft_token_ids_, host_draft_token_ids_,
                                   draft_count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    if (req.bitmasks_host != nullptr && req.bitmask_stride_words > 0 && req.active_slots > 0) {
        const int copy_words = std::min(req.bitmask_stride_words, bitmask_stride_words_);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const uint32_t* src =
                req.bitmasks_host + static_cast<std::size_t>(slot_idx) * req.bitmask_stride_words;
            uint32_t* dst =
                host_bitmasks_ + static_cast<std::size_t>(slot_idx) * bitmask_stride_words_;
            std::memcpy(dst, src, static_cast<std::size_t>(copy_words) * sizeof(uint32_t));
        }
        const std::size_t copy_bytes = static_cast<std::size_t>(req.active_slots) *
                                       static_cast<std::size_t>(bitmask_stride_words_) *
                                       sizeof(uint32_t);
        CUDA_CHECK(cudaMemcpyAsync(dev_bitmasks_, host_bitmasks_, copy_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }
    if (stage_h2d_ev_) {
        try {
            stage_h2d_ev_.record(stream);
            stage_h2d_inflight_ = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            stage_h2d_inflight_ = false;
            throw;
        }
    }
}

void SlotSampler::stage_prefill_slot(int32_t slot_id, int start_pos, int token_count, Stream stream) {
    SEPPIA_CHECK(is_initialized(), "models::SlotSampler::stage_prefill_slot: not initialized");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_ && token_count >= 1 &&
                     token_count <= max_rows_,
                 "models::SlotSampler::stage_prefill_slot: invalid slot or token_count");
    if (stage_h2d_inflight_ && stage_h2d_ev_) {
        cuda::sync_stage(stage_h2d_ev_);
        stage_h2d_inflight_ = false;
    }
    host_slot_inputs_[0] = SlotInput{
        .slot_id = slot_id,
        .token_id = 0,
        .seq_tokens = start_pos,
        .new_page_id = -1,
        .new_logical_page = -1,
        .draft_tokens = token_count - 1,
        .offset_rows = 0,
    };
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_inputs_, host_slot_inputs_, sizeof(SlotInput),
                               cudaMemcpyHostToDevice, stream));
    host_slot_accepted_tokens_[0] = token_count;
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_accepted_tokens_, host_slot_accepted_tokens_,
                               sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (stage_h2d_ev_) {
        try {
            stage_h2d_ev_.record(stream);
            stage_h2d_inflight_ = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            stage_h2d_inflight_ = false;
            throw;
        }
    }
}

void SlotSampler::emit_apply_and_sample(float* logits_dev, int64_t logits_stride_elems,
                                    const BatchRequest& req, Stream stream, bool has_modifiers,
                                    const kernels::TreeSpec* slot_trees_dev) {
    if (has_modifiers) {
        kernels::head::apply_slot_modifiers_slots(logits_dev, req.bucket_slots, vocab_size_,
                                                  logits_stride_elems, dev_slot_inputs_,
                                                  dev_slot_modifiers_, dev_draft_token_ids_,
                                                  stream);
    }
    const uint32_t* bitmasks_dev =
        (dev_bitmasks_ != nullptr && bitmask_stride_words_ > 0) ? dev_bitmasks_ : nullptr;
    if (req.is_spec_verify()) {
        kernels::head::verify_coupled(logits_dev, req.bucket_slots, req.verify_bucket_rows,
                                      vocab_size_, logits_stride_elems, dev_slot_inputs_,
                                      dev_slot_sampling_, dev_draft_token_ids_, bitmasks_dev,
                                      bitmask_stride_words_, dev_sampled_tokens_,
                                      dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream,
                                      slot_trees_dev,
                                      slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
    } else {
        kernels::head::sample_slots(logits_dev, req.bucket_slots, vocab_size_, logits_stride_elems,
                                    dev_slot_inputs_, dev_slot_sampling_, bitmasks_dev,
                                    bitmask_stride_words_, dev_sampled_tokens_,
                                    dev_slot_accepted_tokens_, dev_slot_errors_, head_ws_, stream);
    }
}

void SlotSampler::emit_sample_argmax(const int32_t* argmax_dev, const BatchRequest& req, Stream stream,
                                 const kernels::TreeSpec* slot_trees_dev) {
    kernels::head::verify_coupled_argmax_slots(
        argmax_dev, req.bucket_slots, vocab_size_, dev_slot_inputs_, dev_slot_sampling_,
        dev_draft_token_ids_, dev_sampled_tokens_, dev_slot_accepted_tokens_, dev_slot_errors_,
        stream, slot_trees_dev, slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
}

void SlotSampler::emit_sample_topk(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                               const BatchRequest& req, Stream stream,
                               const kernels::TreeSpec* slot_trees_dev) {
    kernels::head::verify_coupled_topk_slots(
        topk_ids_dev, topk_vals_dev, top_k, req.bucket_slots, vocab_size_, dev_slot_inputs_,
        dev_slot_sampling_, dev_draft_token_ids_, dev_sampled_tokens_, dev_slot_accepted_tokens_,
        dev_slot_errors_, stream, slot_trees_dev,
        slot_trees_dev != nullptr ? dev_slot_tree_commits_ : nullptr);
}

SlotSample SlotSampler::sample_row(const SampleRowArgs& args) {
    const int limit_slots = args.max_slots > 0 ? args.max_slots : max_slots_;
    SEPPIA_CHECK(args.slot_id >= 0 && args.slot_id < limit_slots,
                 "nn::SlotSampler::sample_row: slot_id out of range");
    const int64_t stride = args.logits_stride_elems > 0 ? args.logits_stride_elems
                                                        : static_cast<int64_t>(vocab_size_);
    SEPPIA_CHECK(stride > 0, "nn::SlotSampler::sample_row: invalid logits stride");
    const float* logits_ptr = nullptr;
    if (args.row_idx >= 0) {
        const float* const base =
            args.logits_dev != nullptr ? args.logits_dev : args.fallback_logits_dev;
        SEPPIA_CHECK(base != nullptr, "nn::SlotSampler::sample_row: null logits pointer");
        logits_ptr =
            base + static_cast<std::size_t>(args.row_idx) * static_cast<std::size_t>(stride);
    } else {
        logits_ptr =
            (args.logits_dev != nullptr && args.slot_id < args.batch_rows)
                ? (args.logits_dev +
                   static_cast<std::size_t>(args.slot_id) * static_cast<std::size_t>(stride))
                : args.fallback_logits_dev;
        SEPPIA_CHECK(logits_ptr != nullptr, "nn::SlotSampler::sample_row: null logits pointer");
    }
    return sample_single_logits(args.slot_id, logits_ptr, stride, args.sampling, args.bitmask_host,
                                args.bitmask_stride_words, args.stream);
}

void SlotSampler::commit_slot_tokens(int slot_id, std::span<const int32_t> tokens, Stream stream) {
    if (slot_id < 0 || slot_id >= max_slots_ || tokens.empty()) return;
    auto& sp = slot_penalties_[static_cast<std::size_t>(slot_id)];
    if (!sp.has_penalties) return;
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n * 2 <= k_penalty_chunk_tokens, "models::SlotSampler::commit_slot_tokens: too large");
    std::memcpy(host_penalty_tokens_, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
    int evicted = 0;
    if (sp.repeat_last_n > 0) {
        const auto cap = static_cast<std::size_t>(sp.repeat_last_n);
        for (int32_t tok : tokens) {
            if (sp.ring.size() < cap) {
                sp.ring.push_back(tok);
            } else {
                host_penalty_tokens_[n + evicted] = sp.ring[sp.ring_head];
                ++evicted;
                sp.ring[sp.ring_head] = tok;
                sp.ring_head = (sp.ring_head + 1) % cap;
            }
        }
    }
    const int total = n + evicted;
    CUDA_CHECK(cudaMemcpyAsync(dev_penalty_tokens_, host_penalty_tokens_,
                               static_cast<std::size_t>(total) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_, n, 1,
                                       vocab_size_, stream);
    if (evicted > 0) {
        kernels::head::update_token_counts(slot_counts_dev(slot_id), dev_penalty_tokens_ + n,
                                           evicted, -1, vocab_size_, stream);
    }
    cuda::sync_download(stream);
    stage_h2d_inflight_ = false;
    bias_h2d_inflight_ = false;
}

BatchOut SlotSampler::download_and_commit(const BatchRequest& req, Stream stream,
                                         const float* logits_dev, int64_t logits_stride_elems) {
    const int out_rows = std::max(req.total_rows, req.active_slots);
    if (out_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host_sampled_tokens_, dev_sampled_tokens_,
                                   static_cast<std::size_t>(out_rows) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (req.active_slots > 0) {
        CUDA_CHECK(cudaMemcpyAsync(host_slot_accepted_tokens_, dev_slot_accepted_tokens_,
                                   static_cast<std::size_t>(req.active_slots) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host_slot_errors_, dev_slot_errors_,
                                   static_cast<std::size_t>(req.active_slots) * sizeof(SlotError),
                                   cudaMemcpyDeviceToHost, stream));
        if (req.has_batch_trees()) {
            CUDA_CHECK(cudaMemcpyAsync(
                host_slot_tree_commits_, dev_slot_tree_commits_,
                static_cast<std::size_t>(req.active_slots) * sizeof(kernels::SlotTreeCommit),
                cudaMemcpyDeviceToHost, stream));
        }
    }
    cuda::sync_download(stream);
    stage_h2d_inflight_ = false;
    bias_h2d_inflight_ = false;

    bool any_logprobs = false;
    for (int b = 0; b < req.active_slots; ++b) {
        if (wants_logprobs(req.sampling[static_cast<std::size_t>(b)])) {
            any_logprobs = true;
            break;
        }
    }
    host_logprobs_.clear();
    if (any_logprobs && logits_dev != nullptr && logits_stride_elems >= vocab_size_) {
        host_logprobs_.resize(static_cast<std::size_t>(req.active_slots));
        const std::size_t row_bytes = static_cast<std::size_t>(vocab_size_) * sizeof(float);
        float* lp_row_dst = nullptr;
        if (logprob_row_pinned_.bytes() >= row_bytes) {
            lp_row_dst = reinterpret_cast<float*>(logprob_row_pinned_.data());
        } else if (host_logprob_row_.empty()) {
            auto pinned = cuda::try_pin(row_bytes, 0, nullptr,
                                        "logprob_row_pageable");
            if (pinned.has_value()) {
                logprob_row_pinned_ = std::move(*pinned);
                lp_row_dst = reinterpret_cast<float*>(logprob_row_pinned_.data());
            } else {
                perf::state().note_engine("logprob_row_pageable",
                                          "pinned staging budget exhausted; using pageable logprob buffer");
                host_logprob_row_.resize(static_cast<std::size_t>(vocab_size_));
                lp_row_dst = host_logprob_row_.data();
            }
        } else {
            host_logprob_row_.resize(static_cast<std::size_t>(vocab_size_));
            lp_row_dst = host_logprob_row_.data();
        }
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& s = req.sampling[static_cast<std::size_t>(b)];
            const int top_k = std::max(0, s.logprobs_top_k);
            const auto& slot = req.slots[static_cast<std::size_t>(b)];
            if (!wants_logprobs(s) || slot.slot_id < 0 || host_slot_errors_[b] != SlotError::none ||
                host_slot_accepted_tokens_[b] <= 0) {
                continue;
            }
            const int32_t tok = host_sampled_tokens_[slot.offset_rows];
            const float* row_dev =
                logits_dev + static_cast<int64_t>(slot.offset_rows) * logits_stride_elems;
            CUDA_CHECK(cudaMemcpyAsync(lp_row_dst, row_dev, row_bytes, cudaMemcpyDeviceToHost,
                                       stream));
            cuda::sync_download(stream);
            host_logprobs_[static_cast<std::size_t>(b)] = compute_token_logprob(
                lp_row_dst, vocab_size_, std::span<const int32_t>(&tok, 1), top_k);
        }
    }

    for (int b = 0; b < req.active_slots; ++b) {
        const auto& slot = req.slots[static_cast<std::size_t>(b)];
        if (slot.slot_id < 0 || host_slot_errors_[b] != SlotError::none) continue;
        const int acc = host_slot_accepted_tokens_[b];
        if (acc <= 0) continue;
        commit_slot_tokens(
            slot.slot_id,
            std::span<const int32_t>(host_sampled_tokens_ + slot.offset_rows,
                                     static_cast<std::size_t>(acc)),
            stream);
    }

    BatchOut res{};
    res.sampled_tokens =
        std::span<const int32_t>(host_sampled_tokens_, static_cast<std::size_t>(out_rows));
    res.slot_accepted_tokens = std::span<const int32_t>(
        host_slot_accepted_tokens_, static_cast<std::size_t>(req.active_slots));
    res.slot_errors = std::span<const SlotError>(
        host_slot_errors_, static_cast<std::size_t>(req.active_slots));
    if (req.has_batch_trees() && req.active_slots > 0) {
        res.slot_tree_commits = std::span<const kernels::SlotTreeCommit>(
            host_slot_tree_commits_, static_cast<std::size_t>(req.active_slots));
    }
    if (!host_logprobs_.empty()) {
        res.logprobs = std::span<const TokenLogprob>(host_logprobs_);
    }
    res.logits_dev = logits_dev;
    res.logits_row_stride_elems = logits_stride_elems;
    return res;
}

SlotSample SlotSampler::sample_single_logits(int slot_id, const float* logits_dev,
                                               int64_t logits_stride_elems,
                                               const SlotSampling& sampling,
                                               const uint32_t* bitmask_host,
                                               int bitmask_stride_words, Stream stream) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_ && logits_dev != nullptr,
                 "models::SlotSampler::sample_single_logits: invalid arguments");
    (void)logits_stride_elems;
    CUDA_CHECK(cudaMemcpyAsync(dev_single_logits_scratch_, logits_dev,
                               static_cast<std::size_t>(vocab_size_) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    SlotInput si{};
    si.slot_id = slot_id;
    si.offset_rows = 0;
    SlotSampling ss = sampling;
    if (ss.params.softcap <= 0.0f && default_softcap_ > 0.0f) {
        ss.params.softcap = default_softcap_;
    }

    BatchRequest req{};
    req.bucket_slots = 1;
    req.active_slots = 1;
    req.total_rows = 1;
    req.slots = std::span<const SlotInput>(&si, 1);
    req.sampling = std::span<const SlotSampling>(&ss, 1);
    req.bitmasks_host = bitmask_host;
    req.bitmask_stride_words = bitmask_stride_words;
    stage_request(req, stream);
    emit_apply_and_sample(dev_single_logits_scratch_, vocab_size_, req, stream,
                          sampling.has_modifiers && slot_has_modifiers(slot_id));
    const BatchOut br =
        download_and_commit(req, stream, dev_single_logits_scratch_, vocab_size_);

    SlotSample out{};
    out.error = br.slot_errors.empty() ? SlotError::none : br.slot_errors[0];
    out.token_id =
        (out.error == SlotError::none && !br.sampled_tokens.empty()) ? br.sampled_tokens[0] : -1;
    if (out.error == SlotError::none && wants_logprobs(sampling) && !br.logprobs.empty()) {
        out.logprob = br.logprobs[0];
    }
    return out;
}

int32_t SlotSampler::sample_solo_single(const float* logits_dev, int64_t logits_stride_elems,
                                        const kernels::head::SamplingParams& sampling,
                                        kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                                        bool has_modifiers, Stream stream) {
    std::vector<uint32_t> mask_words;
    const uint32_t* mask_ptr = nullptr;
    int stride_words = 0;
    if (constraint != nullptr && constraint->is_active()) {
        stride_words = bitmask_stride_words_;
        mask_words.assign(static_cast<std::size_t>(stride_words), 0u);
        if (fill_constrained_bitmasks(constraint, {}, mask_words.data(), bitmask_words_,
                                      stride_words)) {
            mask_ptr = mask_words.data();
        }
    }
    SlotSampling slot_sampling{};
    slot_sampling.params = sampling;
    slot_sampling.rng_seed = rng.seed;
    slot_sampling.rng_counter = rng.counter;
    slot_sampling.has_bitmask = (mask_ptr != nullptr);
    slot_sampling.has_modifiers = has_modifiers;
    slot_sampling.has_gumbel_coupling = (sampling.temperature > 0.0f);
    const int64_t stride = logits_stride_elems > 0 ? logits_stride_elems
                                                   : static_cast<int64_t>(vocab_size_);
    const SlotSample sample =
        sample_single_logits(0, logits_dev, stride, slot_sampling, mask_ptr, stride_words, stream);
    if (sampling.temperature > 0.0f) rng.counter += 1ULL;
    if (sample.error != SlotError::none) throw std::runtime_error("invalid_logits");
    return sample.token_id;
}

SlotSampler::SoloVerifyOut SlotSampler::verify_solo(const SoloVerifyArgs& args) {
    SEPPIA_CHECK(is_initialized(), "nn::SlotSampler::verify_solo: not initialized");
    SEPPIA_CHECK(args.logits_dev != nullptr && args.stream != nullptr,
                 "nn::SlotSampler::verify_solo: null logits or stream");
    SEPPIA_CHECK(args.rows >= 1 && args.rows <= k_max_spec_verify_rows && args.rows <= max_rows_,
                 "nn::SlotSampler::verify_solo: rows out of range");
    const int64_t stride = args.logits_stride_elems > 0 ? args.logits_stride_elems
                                                        : static_cast<int64_t>(vocab_size_);
    SEPPIA_CHECK(stride >= vocab_size_,
                 "nn::SlotSampler::verify_solo: logits_stride_elems smaller than vocab_size");

    const int rows = args.rows;
    const int k_draft = rows - 1;
    SEPPIA_CHECK(rows == 1 || args.tokens.size() >= static_cast<std::size_t>(rows),
                 "nn::SlotSampler::verify_solo: tokens span smaller than rows");
    const int32_t anchor = args.tokens.empty() ? 0 : args.tokens[0];
    const std::span<const int32_t> draft_span =
        k_draft > 0 ? args.tokens.subspan(1, static_cast<std::size_t>(k_draft))
                    : std::span<const int32_t>{};

    std::vector<uint32_t> single_mask_words;
    const uint32_t* single_mask_ptr = nullptr;
    int single_mask_stride = 0;
    if (args.constraint != nullptr && args.constraint->is_active()) {
        if (args.bitmask.host_words != nullptr && args.bitmask.dev_words != nullptr &&
            args.bitmask.words > 0) {
            apply_batch_bitmask(args.bitmask, args.logits_dev, vocab_size_, stride, draft_span,
                                args.constraint, args.stream);
        } else {
            SEPPIA_CHECK(rows == 1,
                         "nn::SlotSampler::verify_solo: multi-row constraint requires BitmaskBuf");
            single_mask_stride = bitmask_stride_words_;
            single_mask_words.assign(static_cast<std::size_t>(single_mask_stride), 0u);
            if (fill_constrained_bitmasks(args.constraint, {}, single_mask_words.data(),
                                          bitmask_words_, single_mask_stride)) {
                single_mask_ptr = single_mask_words.data();
            }
        }
    }

    SlotInput slot_in{};
    slot_in.slot_id = 0;
    slot_in.token_id = anchor;
    slot_in.seq_tokens = args.pos;
    slot_in.draft_tokens = static_cast<int>(draft_span.size());
    slot_in.offset_rows = 0;

    SlotSampling slot_sampling{};
    slot_sampling.params = args.sampling;
    slot_sampling.rng_seed = args.rng.seed;
    slot_sampling.rng_counter = args.rng.counter;
    slot_sampling.has_bitmask = (single_mask_ptr != nullptr);
    slot_sampling.has_modifiers = args.has_modifiers;
    slot_sampling.has_gumbel_coupling = (args.sampling.temperature > 0.0f);

    BatchRequest breq{};
    breq.bucket_slots = 1;
    breq.active_slots = 1;
    breq.total_rows = rows;
    breq.verify_bucket_rows = !draft_span.empty() ? rows : 0;
    breq.slots = std::span<const SlotInput>(&slot_in, 1);
    breq.sampling = std::span<const SlotSampling>(&slot_sampling, 1);
    breq.draft_token_ids = draft_span;
    breq.bitmasks_host = single_mask_ptr;
    breq.bitmask_stride_words = single_mask_stride;

    stage_request(breq, args.stream);
    emit_apply_and_sample(args.logits_dev, stride, breq, args.stream, args.has_modifiers);

    CUDA_CHECK(cudaMemcpyAsync(host_sampled_tokens_, dev_sampled_tokens_,
                               static_cast<std::size_t>(rows) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, args.stream));
    CUDA_CHECK(cudaMemcpyAsync(host_slot_accepted_tokens_, dev_slot_accepted_tokens_,
                               sizeof(int32_t), cudaMemcpyDeviceToHost, args.stream));
    CUDA_CHECK(cudaMemcpyAsync(host_slot_errors_, dev_slot_errors_, sizeof(SlotError),
                               cudaMemcpyDeviceToHost, args.stream));
    cuda::sync_download(args.stream);
    stage_h2d_inflight_ = false;
    bias_h2d_inflight_ = false;

    if (host_slot_errors_[0] != SlotError::none) {
        throw std::runtime_error("invalid_logits");
    }

    const int emitted_count = std::clamp(host_slot_accepted_tokens_[0], 1, rows);
    SoloVerifyOut out{};
    out.emitted_count = emitted_count;
    out.accepted = emitted_count - 1;
    for (int i = 0; i < rows; ++i) {
        out.emitted[static_cast<std::size_t>(i)] = host_sampled_tokens_[i];
    }
    out.next_token = out.emitted[static_cast<std::size_t>(out.accepted)];
    out.rng_counter_after =
        args.rng.counter +
        (args.sampling.temperature > 0.0f ? static_cast<uint64_t>(emitted_count) : 0ULL);
    return out;
}

}  // namespace seppia::nn
