#include "spec/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "cuda/probe.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/topk_lm_head.h"
#include "nn/head.h"
#include "spec/gate.h"
#include "spec/suffix.h"
#include "weights/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace seppia::spec {
namespace {

template <class Fn>
void run_in_spill_window(moe::Spill* spill_moe, Stream stream, Fn&& body) {
    if (spill_moe == nullptr) {
        body();
        return;
    }
    const core::ScopeExit settle([spill_moe]() noexcept {
        try {
            spill_moe->settle_accepted(0);
        } catch (...) {
        }
    });
    moe::SpillWindow win(spill_moe, stream);
    body();
    win.commit(0);
}

constexpr std::size_t k_solo_align_bytes = 256;

}  // namespace

MtpDrafter::MtpDrafter(std::unique_ptr<MtpBackend> backend, int max_ctx_tokens, Stream stream)
    : backend_(std::move(backend)),
      max_ctx_tokens_(std::max(16, max_ctx_tokens)),
      init_stream_(stream) {
    SEPPIA_CHECK(backend_ != nullptr, "spec::MtpDrafter: null MtpBackend");
    backend_->bind_drafter(this);
    const MtpConfig& c = cfg();
    SEPPIA_CHECK(c.hidden_row_elems > 0, "spec::MtpDrafter: hidden_row_elems must be > 0");
    ckpt_row_bytes_ = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);

    Bump db = Bump::measure();
    const std::size_t off_stage = weights::bump_offset(db, sizeof(MtpSoloStage), k_solo_align_bytes);
    const std::size_t off_tok = weights::bump_offset(
        db, static_cast<std::size_t>(k_mtp_max_batch_observe_rows) * sizeof(int32_t),
        k_solo_align_bytes);
    const std::size_t off_step_out = weights::bump_offset(db, sizeof(MtpStepOut), k_solo_align_bytes);
    const std::size_t off_ckpt = weights::bump_offset(db, ckpt_row_bytes_, k_solo_align_bytes);
    const std::size_t dev_bytes = db.used_bytes(k_solo_align_bytes);
    solo_dev_arena_.resize(dev_bytes, stream);

    std::byte* const dbase = static_cast<std::byte*>(solo_dev_arena_.data());
    dev_solo_stage_ = reinterpret_cast<MtpSoloStage*>(dbase + off_stage);
    dev_tok_in_ = reinterpret_cast<int32_t*>(dbase + off_tok);
    dev_step_out_ = reinterpret_cast<MtpStepOut*>(dbase + off_step_out);
    dev_ckpt_h_ = reinterpret_cast<uint16_t*>(dbase + off_ckpt);
    CUDA_CHECK(cudaMemsetAsync(dev_step_out_, 0, sizeof(MtpStepOut),
                               static_cast<cudaStream_t>(stream)));

    Bump hb = Bump::measure();
    const std::size_t hoff_stage = weights::bump_offset(hb, sizeof(MtpSoloStage), k_solo_align_bytes);
    const std::size_t hoff_tok = weights::bump_offset(
        hb, static_cast<std::size_t>(k_mtp_max_batch_observe_rows) * sizeof(int32_t),
        k_solo_align_bytes);
    const std::size_t hoff_step = weights::bump_offset(hb, sizeof(int32_t), k_solo_align_bytes);
    const std::size_t hoff_step_out =
        weights::bump_offset(hb, sizeof(MtpStepOut), k_solo_align_bytes);
    const std::size_t host_bytes = hb.used_bytes(k_solo_align_bytes);

    auto pin = cuda::try_pin(host_bytes, os::host_pin_headroom_bytes(), nullptr, "unpinned_host");
    if (!pin.has_value()) {
        perf::state().note("unpinned_host",
                           "spec::MtpDrafter solo staging fell back to pageable memory");
    }
    solo_host_pinned_ =
        pin.has_value() ? std::move(*pin) : cuda::PinnedHost::unpinned(host_bytes);
    std::memset(solo_host_pinned_.data(), 0, host_bytes);
    std::byte* const hbase = solo_host_pinned_.data();
    host_solo_stage_ = reinterpret_cast<MtpSoloStage*>(hbase + hoff_stage);
    host_tok_stage_ = reinterpret_cast<int32_t*>(hbase + hoff_tok);
    host_step_tok_ = reinterpret_cast<int32_t*>(hbase + hoff_step);
    host_step_out_ = reinterpret_cast<MtpStepOut*>(hbase + hoff_step_out);
    tok_stage_done_ = cuda::Event::create();

    batch_staging_.init(stream);
    init_pool(max_ctx_tokens_, 1, stream);
}

MtpDrafter::~MtpDrafter() noexcept {
    if (tok_stage_in_flight_ && tok_stage_done_) cuda::drain_teardown(tok_stage_done_);
    tok_stage_in_flight_ = false;
    batch_staging_.drain_teardown();
    draft_graphs_.clear(init_stream_);
}

nn::Ctx MtpDrafter::scratch_ctx(Stream s) const noexcept {
    const MtpBuffers& b = buf();
    return nn::Ctx::over(b.scratch_base, b.scratch_bytes, s, {},
                         {b.q8_workspace, b.q8_workspace_bytes});
}

std::string_view MtpDrafter::display_name() const noexcept {
    return cfg().display_name.empty() ? std::string_view("MTP drafter") : cfg().display_name;
}

bool MtpDrafter::has_taps() const noexcept { return cfg().has_taps; }

std::span<const int> MtpDrafter::requested_tap_layers() const noexcept {
    return cfg().requested_tap_layers;
}

int MtpDrafter::max_tokens() const noexcept {
    return std::clamp(cfg().max_steps, 1, k_mtp_staging_max_steps);
}

std::size_t MtpDrafter::workspace_bytes() const noexcept {
    return slot_pool_.pool_bytes() + batch_staging_.workspace_bytes() +
           solo_dev_arena_.capacity_bytes() + buf().extra_workspace_bytes;
}

uint64_t MtpDrafter::fingerprint_hash() const noexcept { return cfg().fingerprint_hash; }

spec::Proposal MtpDrafter::proposal_buffers() const noexcept {
    return make_greedy_proposal(buf().dev_draft_tokens, max_tokens());
}

void MtpDrafter::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

int32_t MtpDrafter::maybe_sanitize(int32_t tok, const MtpConfig& c) const noexcept {
    return c.sanitize_placeholder_id >= 0 ? sanitize_token_id(tok, c.sanitize_placeholder_id) : tok;
}

int64_t MtpDrafter::rope_delta_for(int32_t slot_id) const noexcept {
    const auto deltas = buf().slot_rope_deltas;
    if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= deltas.size()) return 0;
    return deltas[static_cast<std::size_t>(slot_id)];
}

void MtpDrafter::wait_tok_stage() {
    if (tok_stage_in_flight_ && tok_stage_done_) {
        cuda::sync_stage(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
}

void MtpDrafter::init_pool(int ctx_tokens, int target_slots, Stream stream) {
    batch_staging_.drain_in_flight();
    draft_graphs_.clear(stream);
    const std::size_t live_usable = cuda::available_vram_above_floor(-1, buf().vram_floor_bytes);
    const std::size_t usable =
        live_usable + (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    const int eff_slots = std::clamp(target_slots, 1, k_mtp_max_neural_slots);
    const MtpSlotPoolSpec spec =
        backend_->configure_pool(std::max(16, ctx_tokens), usable, eff_slots, nullptr);
    slot_pool_.init(spec, eff_slots, usable, stream);
    max_ctx_tokens_ = spec.slot0_ctx_tokens;
    (void)backend_->configure_pool(max_ctx_tokens_, usable, eff_slots, &slot_pool_);
}

spec::SlotCaps MtpDrafter::slot_caps() const noexcept {
    if (slots_initialized_ && slot_pool_.initialized()) return slot_pool_.slot_caps();
    const std::size_t usable =
        cuda::available_vram_above_floor(-1, buf().vram_floor_bytes) +
        (slot_pool_.initialized() ? slot_pool_.pool_bytes() : std::size_t{0});
    int planned = 1;
    return plan_mtp_slot_caps(
        backend_->configure_pool(std::max(16, max_ctx_tokens_), usable, k_mtp_max_neural_slots,
                                 nullptr),
        k_mtp_max_neural_slots, usable, planned);
}

void MtpDrafter::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    const int target = std::clamp(neural_slots, 1, k_mtp_max_neural_slots);
    slots_initialized_ = true;
    init_pool(max_ctx_tokens_, target, stream);
    has_checkpoint_ = false;
}

void MtpDrafter::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                            std::size_t vram_floor_bytes) {
    (void)verify_row_cap;
    const MtpConfig& c = cfg();
    if (!c.graphs_enabled || c.embed_on_host || slot_counts.empty()) return;
    if (!slot_pool_.initialized()) {
        init_slots(std::max(1, slot_pool_.slot_count()), 0, stream);
    }

    constexpr std::array<int, 3> k_base_buckets{2, 4, 8};
    const int steps = max_tokens();
    const MtpGraphPlan gp = backend_->plan_graph(steps, false, steps);
    const auto warm_body = [&] {
        batch_staging_.warm_batch_graphs(
            draft_graphs_, slot_counts, k_base_buckets, slot_pool_, steps, vram_floor_bytes, stream,
            [&](int exec_slots) {
                return MtpGraphKey{MtpGraphMode::batch_propose, 0, steps, gp.draft_vocab, nullptr,
                                   exec_slots, false, static_cast<uint16_t>(gp.flags & 0xFFFFu),
                                   gp.extra_bucket};
            },
            [&](int exec_slots) {
                nn::Ctx ctx = scratch_ctx(stream);
                emit_batch_propose(ctx, exec_slots, steps, gp.draft_vocab, false, gp.flags);
            });
    };
    run_in_spill_window(buf().spill_moe, stream, warm_body);
}

void MtpDrafter::reset(Stream stream) {
    batch_staging_.drain_in_flight();
    wait_tok_stage();
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    has_checkpoint_ = false;
    ckpt_h_pos_ = -1;
    ckpt_pos_base_ = 0;
    ckpt_ctx_meta_.clear();
    if (slot_pool_.initialized()) {
        slot_pool_.reset_slot(0, stream);
        if (cfg().zero_kv_on_reset) slot_pool_.zero_slot_kv(0, stream);
    }
    backend_->on_reset(stream);
}

void MtpDrafter::clear_caches() {
    batch_staging_.drain_in_flight();
    draft_graphs_.clear(init_stream_);
    backend_->on_clear_caches();
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    slot_pool_.reset_slot(slot_id, stream);
    if (cfg().zero_kv_on_reset) slot_pool_.zero_slot_kv(slot_id, stream);
}

void MtpDrafter::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count()) return;
    batch_staging_.drain_in_flight();
    if (slot_id == 0 && prefix_tokens <= 0) {
        reset(stream);
        return;
    }
    const uint16_t* prev_h = nullptr;
    const MtpBuffers& b = buf();
    if (prefix_tokens > 0 && b.prev_chunk_last_h != nullptr &&
        static_cast<std::size_t>(slot_id) < b.prev_chunk_last_pos.size() &&
        b.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] == prefix_tokens - 1) {
        prev_h = b.prev_chunk_last_h + static_cast<std::size_t>(slot_id) *
                                           static_cast<std::size_t>(b.cfg.hidden_row_elems);
    }
    if (prev_h == nullptr && prefix_tokens > 0) {
        const auto& sl = slot_pool_.slot(slot_id);
        if (sl.pending_h_pos == prefix_tokens - 1) prev_h = sl.pending_h_bf16;
    }
    slot_pool_.retain_slot_prefix(slot_id, prefix_tokens, prev_h, stream);
}

void MtpDrafter::run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                   const uint16_t* h_rows_dev, int abs_pos0, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || h_rows_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const MtpConfig& c = cfg();
    MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int chunk_cap = std::clamp(c.kv_chunk_tokens, 1, k_mtp_max_batch_observe_rows);
    const int64_t rope_delta = rope_delta_for(slot_id);
    auto s = static_cast<cudaStream_t>(stream);

    for (int off = 0; off < n; off += chunk_cap) {
        const int cur = std::min(chunk_cap, n - off);
        const int cur_abs = abs_pos0 + off;
        const int cell0 = sv.window.cell_of(cur_abs);
        if (cell0 < 0 || cell0 + cur > sv.window.max_ctx) continue;

        wait_tok_stage();
        for (int i = 0; i < cur; ++i) {
            host_tok_stage_[i] = maybe_sanitize(tokens[static_cast<std::size_t>(off + i)], c);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(cur) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;

        const auto* h_src = reinterpret_cast<const nn::TapScalar*>(
            h_rows_dev +
            static_cast<std::size_t>(off) * static_cast<std::size_t>(c.hidden_row_elems));
        nn::Ctx ctx = scratch_ctx(stream);
        backend_->emit_kv_only(
            ctx, MtpKvArgs{
                     .slot_id = slot_id,
                     .tokens = cur,
                     .bucket_slots = 1,
                     .tok_dev = dev_tok_in_,
                     .host_tokens = std::span<const int32_t>(host_tok_stage_,
                                                             static_cast<std::size_t>(cur)),
                     .h_in = {h_src, cur, c.hidden_row_elems},
                     .cell0 = cell0,
                     .rope_pos0 = static_cast<int>(cur_abs + rope_delta),
                     .pos_dev = nullptr,
                     .slots_dev = nullptr,
                     .rope_off_dev = nullptr,
                 });
    }
}

void MtpDrafter::note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                  const uint16_t* taps_bf16_dev, int start_token_pos,
                                  Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    backend_->observe_tokens(tokens);

    const MtpConfig& c = cfg();
    MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int skip = sv.window.reanchor_for_prompt(start_token_pos, n);
    if (skip == 0 && start_token_pos > 0 && sv.pending_h_pos == start_token_pos - 1 &&
        sv.window.contains(start_token_pos - 1)) {
        const int32_t t0 = tokens[0];
        run_kv_pairs_slot(slot_id, std::span<const int32_t>(&t0, 1), sv.pending_h_bf16,
                          start_token_pos - 1, stream);
    }

    const int pair_start = skip;
    const int pair_count = n - 1 - pair_start;
    if (pair_count > 0) {
        const int abs_pos0 = start_token_pos + pair_start;
        const int take = std::min(pair_count, sv.window.remaining_from(abs_pos0));
        if (take > 0) {
            const uint16_t* const h_src =
                taps_bf16_dev + static_cast<std::size_t>(pair_start) *
                                    static_cast<std::size_t>(c.hidden_row_elems);
            run_kv_pairs_slot(slot_id,
                              tokens.subspan(static_cast<std::size_t>(pair_start + 1),
                                             static_cast<std::size_t>(take)),
                              h_src, abs_pos0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);
    const uint16_t* const last_h =
        taps_bf16_dev +
        static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(c.hidden_row_elems);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, last_h, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = start_token_pos + n - 1;
}

void MtpDrafter::finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                                   const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                   Stream stream) {
    if (verified_taps_bf16_dev == nullptr || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const MtpConfig& c = cfg();
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    MtpSlotView& sv = slot_pool_.slot(slot_id);

    if (keep_acc > 0) {
        backend_->observe_tokens(accepted_tokens);
        const int take = std::min(keep_acc, sv.window.remaining_from(cell0));
        if (take > 0) {
            run_kv_pairs_slot(slot_id, accepted_tokens.subspan(0, static_cast<std::size_t>(take)),
                              verified_taps_bf16_dev, cell0, stream);
        }
    }

    const std::size_t row_bytes = static_cast<std::size_t>(c.hidden_row_elems) * sizeof(uint16_t);
    const uint16_t* const last_h =
        verified_taps_bf16_dev +
        static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(c.hidden_row_elems);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, last_h, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = cell0 + keep_acc;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    finish_round_slot(0, accepted_tokens, verified_taps_bf16_dev, first_accepted_pos, stream);
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (!slot_pool_.initialized() || slot_id < 0 || slot_id >= slot_pool_.slot_count() ||
        tokens.empty()) {
        return;
    }
    if (cfg().has_taps && taps_bf16_dev == nullptr) return;
    note_prompt_slot(slot_id, tokens, taps_bf16_dev, start_token_pos, stream);
}

void MtpDrafter::observe_slots(std::span<const spec::ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
    if (slots.empty() || taps_bf16_dev == nullptr || !slot_pool_.initialized()) return;
    const MtpConfig& c = cfg();
    const int n_slots = slot_pool_.slot_count();
    const auto plan = batch_staging_.analyze_observe_slots(
        slots, accepted_token_ids, slot_pool_, tap_row_stride_elems, c.hidden_row_elems,
        !c.embed_on_host && buf().can_batch_observe);
    if (plan.valid_slots == 0) return;

    if (plan.can_batch) {
        batch_staging_.drain_in_flight();
        for (const auto& sl : slots) {
            if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
            const auto off = static_cast<std::size_t>(sl.offset_rows);
            const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
            if (off + cnt <= accepted_token_ids.size()) {
                backend_->observe_tokens(accepted_token_ids.subspan(off, cnt));
            }
        }
        const auto deltas = buf().slot_rope_deltas;
        if (plan.total_rows == 0) {
            (void)batch_staging_.stage_observe_batch(
                slots, accepted_token_ids, taps_bf16_dev, c.hidden_row_elems, slot_pool_, deltas,
                c.sanitize_placeholder_id, nullptr, nullptr, stream);
            return;
        }
        wait_tok_stage();
        nn::Ctx ctx = scratch_ctx(stream);
        auto sc = ctx.scope();
        auto h_in = ctx.alloc<nn::TapScalar>(plan.total_rows, c.hidden_row_elems);
        const int active_kv_slots = batch_staging_.stage_observe_batch(
            slots, accepted_token_ids, taps_bf16_dev, c.hidden_row_elems, slot_pool_, deltas,
            c.sanitize_placeholder_id, h_in.data, host_tok_stage_, stream);
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                   static_cast<std::size_t>(plan.total_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;

        backend_->emit_kv_only(
            ctx, MtpKvArgs{
                     .slot_id = 0,
                     .tokens = plan.total_rows,
                     .bucket_slots = active_kv_slots,
                     .tok_dev = dev_tok_in_,
                     .host_tokens = {},
                     .h_in = {h_in.data, plan.total_rows, c.hidden_row_elems},
                     .cell0 = 0,
                     .rope_pos0 = 0,
                     .pos_dev = nullptr,
                     .slots_dev = batch_staging_.device_params()->in.step_slots[0],
                     .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                 });
        return;
    }

    if (plan.valid_slots >= 2) {
        perf::state().note("mtp_batch_observe_fallback",
                           "spec::MtpDrafter: observe_slots fell back to per-slot KV commit");
    }
    for (const auto& sl : slots) {
        if (sl.slot_id < 0 || sl.slot_id >= n_slots || sl.accepted_tokens <= 0) continue;
        const auto off = static_cast<std::size_t>(sl.offset_rows);
        const auto cnt = static_cast<std::size_t>(sl.accepted_tokens);
        if (off + cnt > accepted_token_ids.size()) continue;
        const int keep_acc = sl.accepted_tokens - 1;
        const uint16_t* const taps_ptr =
            (tap_row_stride_elems > 0)
                ? (taps_bf16_dev + static_cast<int64_t>(sl.offset_rows) * tap_row_stride_elems)
                : nullptr;
        finish_round_slot(sl.slot_id,
                          accepted_token_ids.subspan(off, static_cast<std::size_t>(keep_acc)),
                          taps_ptr, sl.start_pos, stream);
    }
}

void MtpDrafter::emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab,
                                    bool stochastic, uint64_t graph_flags) {
    const MtpConfig& cfg_val = cfg();
    auto sc = c.scope();
    auto first_h = c.alloc<nn::TapScalar>(exec_slots, cfg_val.hidden_row_elems);
    batch_staging_.gather_slot_hidden(slot_pool_, exec_slots, cfg_val.hidden_row_elems,
                                      first_h.data, c.stream);
    nn::TapScalar* const h_cur = buf().dev_h_cur;
    for (int j = 0; j < steps; ++j) {
        const int32_t* const tok_ptr = batch_staging_.prepare_step_tokens(exec_slots, j, c.stream);
        const nn::Tensor<const nn::TapScalar> h_in =
            (j == 0) ? nn::Tensor<const nn::TapScalar>(first_h)
                     : nn::Tensor<const nn::TapScalar>{h_cur, exec_slots, cfg_val.hidden_row_elems};
        backend_->emit_step(
            c, MtpStepArgs{
                   .exec_slots = exec_slots,
                   .step_idx = j,
                   .tok_dev = tok_ptr,
                   .host_embed_dev = nullptr,
                   .h_in = h_in,
                   .solo_pos_dev = nullptr,
                   .slots_dev = batch_staging_.device_params()->in.step_slots[j],
                   .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                   .draft_vocab = draft_vocab,
                   .stochastic = stochastic,
                   .graph_flags = graph_flags,
               });
    }
}

spec::BatchProposeHandle MtpDrafter::propose_slots_begin(spec::Source source,
                                                          std::span<const spec::ProposeSlot> slots,
                                                          int verify_row_cap, Stream stream) {
    (void)verify_row_cap;
    batch_staging_.drain_in_flight();
    if (source != spec::Source::neural || slots.empty() || !slot_pool_.initialized() ||
        slot_pool_.kv_k_slab() == nullptr) {
        return {};
    }

    const MtpConfig& c = cfg();
    if (slots.size() > static_cast<std::size_t>(k_mtp_max_batch_slots)) {
        const std::string msg =
            std::string(c.family_tag.empty() ? "mtp" : c.family_tag) +
            ": propose_slots_begin exceeded " + std::to_string(k_mtp_max_batch_slots) +
            " slots; truncating";
        perf::state().note("mtp_batch_slot_chunk_fallback", msg.c_str());
    }

    const auto batch = batch_staging_.filter_slots(slots, slot_pool_, max_tokens());
    if (batch.active_count == 0 || batch.max_effective_steps <= 0) return {};

    for (int bi = 0; bi < batch.active_count; ++bi) {
        const int req_idx = batch.request_indices[static_cast<std::size_t>(bi)];
        const int32_t tok = slots[static_cast<std::size_t>(req_idx)].anchor_token_id;
        backend_->observe_tokens(std::span<const int32_t>(&tok, 1));
    }
    const int max_end_cell = batch_staging_.stage_propose_inputs(
        slots, batch, slot_pool_, buf().slot_rope_deltas, c.sanitize_placeholder_id, stream);

    const MtpGraphPlan gp =
        backend_->plan_graph(batch.max_effective_steps, batch.has_stochastic, max_end_cell);

    const auto batch_body = [&] {
        if (c.embed_on_host) {
            nn::TapScalar* const emb_stage = buf().dev_embed_stage;
            SEPPIA_CHECK(emb_stage != nullptr,
                         "spec::MtpDrafter: embed_on_host requires dev_embed_stage");
            perf::state().note("mtp_batch_embed_host",
                               "spec::MtpDrafter: embed_on_host using batched host-staged embeddings");
            const MtpBatchDeviceInputs& hin = batch_staging_.host_params()->in;
            std::array<int32_t, k_mtp_max_batch_slots> step_toks{};
            for (int bi = 0; bi < batch.exec_slots; ++bi) {
                step_toks[static_cast<std::size_t>(bi)] = hin.anchor_tokens[bi];
            }

            nn::Ctx ctx = scratch_ctx(stream);
            auto sc = ctx.scope();
            auto first_h = ctx.alloc<nn::TapScalar>(batch.exec_slots, c.hidden_row_elems);
            batch_staging_.gather_slot_hidden(slot_pool_, batch.exec_slots, c.hidden_row_elems,
                                              first_h.data, stream);
            nn::TapScalar* const h_cur = buf().dev_h_cur;
            for (int j = 0; j < batch.max_effective_steps; ++j) {
                backend_->stage_host_embed(
                    ctx,
                    std::span<const int32_t>(step_toks.data(),
                                             static_cast<std::size_t>(batch.exec_slots)),
                    emb_stage);
                const nn::Tensor<const nn::TapScalar> h_in =
                    (j == 0) ? nn::Tensor<const nn::TapScalar>(first_h)
                             : nn::Tensor<const nn::TapScalar>{h_cur, batch.exec_slots,
                                                               c.hidden_row_elems};
                backend_->emit_step(
                    ctx, MtpStepArgs{
                             .exec_slots = batch.exec_slots,
                             .step_idx = j,
                             .tok_dev = nullptr,
                             .host_embed_dev = emb_stage,
                             .h_in = h_in,
                             .solo_pos_dev = nullptr,
                             .slots_dev = batch_staging_.device_params()->in.step_slots[j],
                             .rope_off_dev = batch_staging_.device_params()->in.slot_rope_pos_offset,
                             .draft_vocab = gp.draft_vocab,
                             .stochastic = batch.has_stochastic,
                             .graph_flags = gp.flags,
                         });
                if (j + 1 < batch.max_effective_steps) {
                    wait_tok_stage();
                    batch_staging_.download_step_tokens(batch.exec_slots, j, host_tok_stage_, stream);
                    for (int bi = 0; bi < batch.exec_slots; ++bi) {
                        step_toks[static_cast<std::size_t>(bi)] =
                            maybe_sanitize(host_tok_stage_[bi], c);
                    }
                }
            }
        } else {
            auto run_pass = [&]() {
                nn::Ctx ctx = scratch_ctx(stream);
                emit_batch_propose(ctx, batch.exec_slots, batch.max_effective_steps, gp.draft_vocab,
                                   batch.has_stochastic, gp.flags);
            };
            if (c.graphs_enabled) {
                const MtpGraphKey key{MtpGraphMode::batch_propose,
                                      0,
                                      batch.max_effective_steps,
                                      gp.draft_vocab,
                                      nullptr,
                                      batch.exec_slots,
                                      batch.has_stochastic,
                                      static_cast<uint16_t>(gp.flags & 0xFFFFu),
                                      gp.extra_bucket};
                cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                     "mtp_batch_graph_fallback",
                                     "spec::MtpDrafter: batch graph capture failed", run_pass);
            } else {
                run_pass();
            }
        }
    };
    run_in_spill_window(buf().spill_moe, stream, batch_body);
    return batch_staging_.launch_d2h_and_build_handle(batch, stream);
}

void MtpDrafter::consume_pending_device_draft(const spec::BatchProposeHandle& handle, Stream) {
    batch_staging_.consume_device_draft(handle);
}

void MtpDrafter::propose_slots_end(const spec::BatchProposeHandle& handle,
                                   std::span<int32_t> out_tokens, std::span<float> out_confs,
                                   std::span<int32_t> out_counts, int slot_stride_tokens, Stream) {
    batch_staging_.finish_outputs(handle, out_tokens, out_confs, out_counts, slot_stride_tokens,
                                  cfg().default_confidence);
}

void MtpDrafter::propose_slots(spec::Source source, std::span<const spec::ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
    const MtpConfig& c = cfg();
    const std::string chunk_msg =
        std::string(c.family_tag.empty() ? "mtp" : c.family_tag) + ": batch slots exceeded " +
        std::to_string(k_mtp_max_batch_slots) + "; chunking";
    MtpBatchStaging::dispatch_propose_slots(
        source, slots, out_tokens, out_confs, out_counts, slot_stride_tokens, chunk_msg.c_str(),
        [&](std::span<const spec::ProposeSlot> chunk) {
            return propose_slots_begin(source, chunk, 0, stream);
        },
        [&](const spec::BatchProposeHandle& h, std::span<int32_t> tok, std::span<float> conf,
            std::span<int32_t> cnt) {
            propose_slots_end(h, tok, conf, cnt, slot_stride_tokens, stream);
        });
}

void MtpDrafter::stage_solo_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens,
                                   int kv_pos0, int chain_pos0, int steps, float temperature,
                                   uint64_t seed, Stream stream) {
    wait_tok_stage();
    const MtpConfig& c = cfg();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int64_t delta = rope_delta_for(0);
    host_solo_stage_->anchor_tok = maybe_sanitize(anchor_token, c);
    const int kv_n =
        std::min<int>(static_cast<int>(kv_tokens.size()), k_mtp_max_batch_observe_rows);
    for (int i = 0; i < kv_n; ++i) {
        host_solo_stage_->kv_toks[i] = maybe_sanitize(kv_tokens[static_cast<std::size_t>(i)], c);
    }
    host_solo_stage_->kv_pos[0] = static_cast<int64_t>(sv.window.cell_of(kv_pos0));
    host_solo_stage_->kv_pos[1] = static_cast<int64_t>(kv_pos0) + delta;
    const int eff_steps = std::clamp(steps, 1, k_mtp_staging_max_steps);
    for (int j = 0; j < eff_steps; ++j) {
        host_solo_stage_->step_pos[j * 2] = static_cast<int64_t>(sv.window.cell_of(chain_pos0 + j));
        host_solo_stage_->step_pos[j * 2 + 1] = static_cast<int64_t>(chain_pos0 + j) + delta;
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_solo_stage_, host_solo_stage_, sizeof(MtpSoloStage),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    tok_stage_done_.record(stream);
    tok_stage_in_flight_ = true;
    backend_->stage_solo_sampling(temperature, seed, eff_steps, sampling_top_k_, sampling_top_p_,
                                  stream);
}

void MtpDrafter::emit_chain(nn::Ctx& c, int start_step, int end_step,
                            nn::Tensor<const nn::TapScalar> first_h, int draft_vocab,
                            bool stochastic, uint64_t graph_flags) {
    const MtpBuffers& b = buf();
    int32_t* const draft_toks = b.dev_draft_tokens;
    nn::TapScalar* const h_cur = b.dev_h_cur;
    for (int j = start_step; j < end_step; ++j) {
        const int32_t* const tok_ptr =
            (j == 0) ? &dev_solo_stage_->anchor_tok : (draft_toks + (j - 1));
        const int64_t* const pos_ptr = dev_solo_stage_->step_pos + static_cast<std::size_t>(j) * 2;
        const nn::Tensor<const nn::TapScalar> h_in =
            (j == start_step) ? first_h
                              : nn::Tensor<const nn::TapScalar>{h_cur, 1, b.cfg.hidden_row_elems};
        backend_->emit_step(c, MtpStepArgs{
                                   .exec_slots = 1,
                                   .step_idx = j,
                                   .tok_dev = tok_ptr,
                                   .host_embed_dev = nullptr,
                                   .h_in = h_in,
                                   .solo_pos_dev = pos_ptr,
                                   .slots_dev = nullptr,
                                   .rope_off_dev = nullptr,
                                   .draft_vocab = draft_vocab,
                                   .stochastic = stochastic,
                                   .graph_flags = graph_flags,
                               });
    }
}

spec::Proposal MtpDrafter::make_proposal(int count, bool stochastic,
                                           int draft_vocab) const noexcept {
    const MtpBuffers& b = buf();
    spec::Proposal p = make_greedy_proposal(b.dev_draft_tokens, count);
    if (stochastic && count > 0) {
        if (b.dev_sparse_ids != nullptr && b.dev_sparse_probs != nullptr &&
            b.sparse_stride_elems > 0) {
            p.sparse_ids_dev = b.dev_sparse_ids;
            p.sparse_probs_dev = b.dev_sparse_probs;
            p.sparse_stride_elems = b.sparse_stride_elems;
            p.sparse_k_elems =
                std::min(b.sparse_stride_elems, draft_vocab > 0 ? draft_vocab : b.cfg.vocab_size);
        } else if (b.dev_logits != nullptr) {
            p.mode = spec::Mode::distribution;
            p.logits_dev = b.dev_logits;
            p.logits_stride_elems = draft_vocab > 0 ? draft_vocab : b.cfg.vocab_size;
        }
    }
    return p;
}

spec::Proposal MtpDrafter::run_chain(int32_t anchor_token, int abs_pos0,
                                      nn::Tensor<const nn::TapScalar> first_h, float temperature,
                                      uint64_t seed, Stream stream) {
    const MtpConfig& c = cfg();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int rem = sv.window.remaining_from(abs_pos0);
    if (rem <= 0) return make_proposal(0, false, c.vocab_size);
    const int steps = std::min(max_tokens(), rem);
    if (steps <= 0) return make_proposal(0, false, c.vocab_size);

    const bool stochastic = temperature > 0.0f;
    const MtpGraphPlan gp =
        backend_->plan_graph(steps, stochastic, sv.window.cell_of(abs_pos0) + steps);

    stage_solo_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
    const MtpBuffers& b = buf();

    const auto chain_body = [&] {
        if (!c.embed_on_host) {
            nn::Ctx ctx = scratch_ctx(stream);
            emit_chain(ctx, 0, steps, first_h, gp.draft_vocab, stochastic, gp.flags);
            return;
        }

        SEPPIA_CHECK(b.dev_embed_stage != nullptr,
                     "spec::MtpDrafter::run_chain: embed_on_host requires dev_embed_stage");
        int32_t cur_tok = maybe_sanitize(anchor_token, c);
        auto s = static_cast<cudaStream_t>(stream);
        for (int j = 0; j < steps; ++j) {
            nn::Ctx ctx = scratch_ctx(stream);
            backend_->stage_host_embed(ctx, std::span<const int32_t>(&cur_tok, 1),
                                       b.dev_embed_stage);
            const int64_t* const pos_ptr =
                dev_solo_stage_->step_pos + static_cast<std::size_t>(j) * 2;
            const nn::Tensor<const nn::TapScalar> h_in =
                (j == 0) ? first_h
                         : nn::Tensor<const nn::TapScalar>{b.dev_h_cur, 1, c.hidden_row_elems};
            backend_->emit_step(ctx, MtpStepArgs{
                                         .exec_slots = 1,
                                         .step_idx = j,
                                         .tok_dev = nullptr,
                                         .host_embed_dev = b.dev_embed_stage,
                                         .h_in = h_in,
                                         .solo_pos_dev = pos_ptr,
                                         .slots_dev = nullptr,
                                         .rope_off_dev = nullptr,
                                         .draft_vocab = gp.draft_vocab,
                                         .stochastic = stochastic,
                                         .graph_flags = gp.flags,
                                     });
            if (j + 1 < steps && b.dev_draft_tokens != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, b.dev_draft_tokens + j, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(stream);
                cur_tok = maybe_sanitize(*host_step_tok_, c);
            }
        }
    };
    run_in_spill_window(buf().spill_moe, stream, chain_body);
    return make_proposal(steps, stochastic, gp.draft_vocab);
}

bool MtpDrafter::should_run_calibrated_chain(bool stochastic, int steps) const noexcept {
    const MtpConfig& c = cfg();
    if (stochastic || c.embed_on_host || !c.enable_calibrated_chain || steps <= 1 ||
        !buf().has_pruned_head) {
        return false;
    }
    const bool explicit_min_conf = c.min_confidence_explicit && c.min_confidence > 0.0f;
    const bool calibrated =
        !explicit_min_conf && !c.max_tokens_explicit && chain_cost_model_ != nullptr;
    return explicit_min_conf || calibrated;
}

spec::Proposal MtpDrafter::run_calibrated_chain(int32_t anchor_token, int abs_pos0,
                                                nn::Tensor<const nn::TapScalar> first_h,
                                                int steps, Stream stream) {
    const MtpConfig& c = cfg();
    const MtpBuffers& b = buf();
    const MtpSlotView& sv = slot_pool_.slot(0);
    const int64_t delta = rope_delta_for(0);
    const MtpGraphPlan gp =
        backend_->plan_graph(steps, false, sv.window.cell_of(abs_pos0) + steps);
    const bool explicit_min_conf = c.min_confidence_explicit && c.min_confidence > 0.0f;

    auto s = static_cast<cudaStream_t>(stream);
    nn::TapScalar* const h_buf[2] = {
        b.dev_h_cur,
        b.dev_h_cur + static_cast<std::size_t>(c.hidden_row_elems),
    };
    CUDA_CHECK(cudaMemcpyAsync(h_buf[1], first_h.data, ckpt_row_bytes_, cudaMemcpyDeviceToDevice, s));

    int actual_steps = 0;
    int timed_steps = 0;
    double spent_draft_ms = 0.0;
    double exp_tokens = 1.0;
    double run_prob = 1.0;
    float cum_p = 1.0f;
    int32_t cur_tok = anchor_token;
    std::array<int32_t, k_mtp_staging_max_steps> chain_toks{};

    for (int d = 0; d < steps; ++d) {
        wait_tok_stage();
        host_solo_stage_->anchor_tok = maybe_sanitize(cur_tok, c);
        host_solo_stage_->step_pos[0] = static_cast<int64_t>(sv.window.cell_of(abs_pos0 + d));
        host_solo_stage_->step_pos[1] = static_cast<int64_t>(abs_pos0 + d) + delta;
        CUDA_CHECK(cudaMemcpyAsync(&dev_solo_stage_->anchor_tok, &host_solo_stage_->anchor_tok,
                                   sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dev_solo_stage_->step_pos, host_solo_stage_->step_pos,
                                   2u * sizeof(int64_t), cudaMemcpyHostToDevice, s));

        const int step_slot = (d == 0) ? 0 : (1 + (d & 1));
        const int step_idx = (d == 0) ? 0 : 1;
        nn::TapScalar* const h_in_ptr = h_buf[(d + 1) & 1];
        nn::TapScalar* const h_out_ptr = h_buf[d & 1];
        auto emit_one = [&] {
            nn::Ctx ctx = scratch_ctx(stream);
            backend_->emit_step(
                ctx, MtpStepArgs{
                         .exec_slots = 1,
                         .step_idx = step_idx,
                         .tok_dev = &dev_solo_stage_->anchor_tok,
                         .host_embed_dev = nullptr,
                         .h_in = {h_in_ptr, 1, c.hidden_row_elems},
                         .solo_pos_dev = dev_solo_stage_->step_pos,
                         .slots_dev = nullptr,
                         .rope_off_dev = nullptr,
                         .draft_vocab = gp.draft_vocab,
                         .stochastic = false,
                         .graph_flags = gp.flags,
                         .h_out_dev = h_out_ptr,
                         .solo_tok_out_dev = &dev_step_out_->tok,
                         .solo_prob_out_dev = &dev_step_out_->prob,
                     });
        };

        const std::size_t cache_before = draft_graphs_.entries.size();
        const auto step_t0 = std::chrono::steady_clock::now();
        auto step_body = [&] {
            if (c.graphs_enabled) {
                const MtpGraphKey key{MtpGraphMode::step_calibrated,
                                      step_slot,
                                      1,
                                      gp.draft_vocab,
                                      nullptr,
                                      1,
                                      false,
                                      static_cast<uint16_t>(gp.flags & 0xFFFFu),
                                      gp.extra_bucket};
                cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                     "mtp_graph_fallback",
                                     "spec::MtpDrafter: calibrated step graph failed", emit_one);
            } else {
                emit_one();
            }
        };
        run_in_spill_window(buf().spill_moe, stream, step_body);
        CUDA_CHECK(cudaMemcpyAsync(host_step_out_, dev_step_out_, sizeof(MtpStepOut),
                                   cudaMemcpyDeviceToHost, s));
        cuda::sync_download(stream);
        const auto step_t1 = std::chrono::steady_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        if (draft_graphs_.entries.size() == cache_before && step_ms > 0.0) {
            spent_draft_ms += step_ms;
            ++timed_steps;
        }

        cur_tok = host_step_out_->tok;
        const float p_j = host_step_out_->prob;
        chain_toks[static_cast<std::size_t>(actual_steps)] = cur_tok;
        last_step_probs_[static_cast<std::size_t>(actual_steps)] = p_j;
        ++actual_steps;

        if (explicit_min_conf) {
            cum_p *= p_j;
            if (p_j < c.min_confidence || cum_p < c.min_confidence) break;
        } else if (chain_cost_model_ != nullptr) {
            const double q_j = chain_cost_model_->chain_chance_rate(d, p_j);
            run_prob *= q_j;
            exp_tokens += run_prob;
            if (!chain_cost_model_->should_continue_chain(actual_steps, steps, actual_steps + 1,
                                                          actual_steps + 2, exp_tokens, run_prob,
                                                          spent_draft_ms, chain_deterministic_)) {
                break;
            }
        }
    }

    last_step_prob_count_ = actual_steps;
    last_draft_step_ms_ =
        (timed_steps > 0) ? (spent_draft_ms / static_cast<double>(timed_steps)) : 0.0;
    if (actual_steps > 0 && b.dev_draft_tokens != nullptr) {
        std::copy_n(chain_toks.data(), actual_steps, host_solo_stage_->override_toks);
        CUDA_CHECK(cudaMemcpyAsync(b.dev_draft_tokens, host_solo_stage_->override_toks,
                                   static_cast<std::size_t>(actual_steps) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        tok_stage_done_.record(stream);
        tok_stage_in_flight_ = true;
    }
    return make_proposal(actual_steps, false, gp.draft_vocab);
}

spec::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    backend_->observe_tokens(std::span<const int32_t>(&anchor_token, 1));
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    const MtpConfig& c = cfg();
    const int abs_pos0 = token_pos - 1;
    MtpSlotView& sv = slot_pool_.slot(0);
    if (abs_pos0 < 0 || sv.pending_h_pos != abs_pos0) {
        return make_proposal(0, false, c.vocab_size);
    }
    if (!sv.window.contains(abs_pos0)) sv.window.reanchor_at(abs_pos0);

    const nn::Tensor<const nn::TapScalar> pending_h{
        reinterpret_cast<const nn::TapScalar*>(sv.pending_h_bf16), 1, c.hidden_row_elems};
    const bool stochastic = temperature > 0.0f;

    const int steps = std::min(max_tokens(), sv.window.remaining_from(abs_pos0));
    if (steps <= 0) return make_proposal(0, false, c.vocab_size);
    if (should_run_calibrated_chain(stochastic, steps)) {
        return run_calibrated_chain(anchor_token, abs_pos0, pending_h, steps, stream);
    }

    if (!c.embed_on_host && c.graphs_enabled) {
        const MtpGraphPlan gp =
            backend_->plan_graph(steps, stochastic, sv.window.cell_of(abs_pos0) + steps);
        stage_solo_inputs(anchor_token, {}, abs_pos0, abs_pos0, steps, temperature, seed, stream);
        const MtpGraphKey key{MtpGraphMode::propose_full,
                              0,
                              steps,
                              gp.draft_vocab,
                              nullptr,
                              1,
                              stochastic,
                              static_cast<uint16_t>(gp.flags & 0xFFFFu),
                              gp.extra_bucket};
        const auto propose_body = [&] {
            cuda::replay_or_emit(draft_graphs_, key, stream, perf::state().spec_graph(),
                                 "mtp_graph_fallback",
                                 "spec::MtpDrafter: solo propose graph failed", [&] {
                                     nn::Ctx ctx = scratch_ctx(stream);
                                     emit_chain(ctx, 0, steps, pending_h, gp.draft_vocab,
                                                stochastic, gp.flags);
                                 });
        };
        run_in_spill_window(buf().spill_moe, stream, propose_body);
        return make_proposal(steps, stochastic, gp.draft_vocab);
    }

    return run_chain(anchor_token, abs_pos0, pending_h, temperature, seed, stream);
}

spec::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "spec::MtpDrafter::advance: missing verified tokens or taps");
    backend_->observe_tokens(verified_tokens);
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    const MtpConfig& c = cfg();
    const int accepted = static_cast<int>(verified_tokens.size()) - 1;
    const int abs_pos0 = first_verified_pos - 1;
    const int chain_pos0 = abs_pos0 + accepted;
    MtpSlotView& sv = slot_pool_.slot(0);
    int commit_acc = accepted;
    if (chain_pos0 >= 0 && !sv.window.contains(chain_pos0)) {
        sv.window.reanchor_at(chain_pos0);
        commit_acc = 0;
    } else if (commit_acc > 0 && !sv.window.contains(abs_pos0)) {
        commit_acc = 0;
    }

    const auto* const h_rows = reinterpret_cast<const nn::TapScalar*>(verified_taps_bf16_dev);
    const nn::Tensor<const nn::TapScalar> anchor_h{
        h_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(c.hidden_row_elems),
        1, c.hidden_row_elems};
    const bool stochastic = temperature > 0.0f;
    const void* const stable_taps = buf().stable_taps_ptr;
    const bool stable_ptr = (stable_taps == nullptr || verified_taps_bf16_dev == stable_taps);

    const int steps = std::min(max_tokens(), sv.window.remaining_from(chain_pos0));
    if (should_run_calibrated_chain(stochastic, steps)) {
        if (commit_acc > 0) {
            if (c.graphs_enabled && commit_acc <= c.max_decode_m && stable_ptr) {
                stage_solo_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                                  verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                                  abs_pos0, chain_pos0, 1, 0.0f, 0, stream);
                const MtpGraphKey key{MtpGraphMode::commit_kv, commit_acc, 0, 0, h_rows, 1, false,
                                      0, 0, nullptr};
                auto commit_body = [&] {
                    cuda::replay_or_emit(
                        draft_graphs_, key, stream, perf::state().spec_graph(),
                        "mtp_graph_fallback", "spec::MtpDrafter: solo commit_kv graph failed",
                        [&] {
                            nn::Ctx ctx = scratch_ctx(stream);
                            backend_->emit_kv_only(
                                ctx, MtpKvArgs{
                                         .slot_id = 0,
                                         .tokens = commit_acc,
                                         .bucket_slots = 1,
                                         .tok_dev = dev_solo_stage_->kv_toks,
                                         .host_tokens = {},
                                         .h_in = {h_rows, commit_acc, c.hidden_row_elems},
                                         .cell0 = 0,
                                         .rope_pos0 = 0,
                                         .pos_dev = dev_solo_stage_->kv_pos,
                                         .slots_dev = nullptr,
                                         .rope_off_dev = nullptr,
                                     });
                        });
                };
                run_in_spill_window(buf().spill_moe, stream, commit_body);
            } else {
                const int take = std::min(commit_acc, sv.window.remaining_from(abs_pos0));
                if (take > 0) {
                    run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                                      verified_taps_bf16_dev, abs_pos0, stream);
                }
            }
        }
        return run_calibrated_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0,
                                    anchor_h, steps, stream);
    }

    if (!c.embed_on_host && c.graphs_enabled && commit_acc <= c.max_decode_m && stable_ptr) {
        if (steps <= 0) {
            if (commit_acc > 0) {
                commit_verified_kv(verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                                   verified_taps_bf16_dev, abs_pos0, stream);
            }
            return make_proposal(0, false, c.vocab_size);
        }
        const MtpGraphPlan gp =
            backend_->plan_graph(steps, stochastic, sv.window.cell_of(chain_pos0) + steps);
        stage_solo_inputs(verified_tokens[static_cast<std::size_t>(accepted)],
                          verified_tokens.subspan(0, static_cast<std::size_t>(commit_acc)),
                          commit_acc > 0 ? abs_pos0 : chain_pos0, chain_pos0, steps, temperature,
                          seed, stream);
        const MtpGraphKey key{MtpGraphMode::advance_full,
                              commit_acc,
                              steps,
                              gp.draft_vocab,
                              h_rows,
                              1,
                              stochastic,
                              static_cast<uint16_t>(gp.flags & 0xFFFFu),
                              gp.extra_bucket,
                              anchor_h.data};
        const auto advance_body = [&] {
            cuda::replay_or_emit(
                draft_graphs_, key, stream, perf::state().spec_graph(), "mtp_graph_fallback",
                "spec::MtpDrafter: solo advance graph failed", [&] {
                    nn::Ctx ctx = scratch_ctx(stream);
                    if (commit_acc > 0) {
                        backend_->emit_kv_only(
                            ctx, MtpKvArgs{
                                     .slot_id = 0,
                                     .tokens = commit_acc,
                                     .bucket_slots = 1,
                                     .tok_dev = dev_solo_stage_->kv_toks,
                                     .host_tokens = {},
                                     .h_in = {h_rows, commit_acc, c.hidden_row_elems},
                                     .cell0 = 0,
                                     .rope_pos0 = 0,
                                     .pos_dev = dev_solo_stage_->kv_pos,
                                     .slots_dev = nullptr,
                                     .rope_off_dev = nullptr,
                                 });
                    }
                    emit_chain(ctx, 0, steps, anchor_h, gp.draft_vocab, stochastic, gp.flags);
                });
        };
        run_in_spill_window(buf().spill_moe, stream, advance_body);
        return make_proposal(steps, stochastic, gp.draft_vocab);
    }

    if (commit_acc > 0) {
        const int take = std::min(commit_acc, sv.window.remaining_from(abs_pos0));
        if (take > 0) {
            run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                              verified_taps_bf16_dev, abs_pos0, stream);
        }
    }
    return run_chain(verified_tokens[static_cast<std::size_t>(accepted)], chain_pos0, anchor_h,
                     temperature, seed, stream);
}

void MtpDrafter::commit_pending_kv(int32_t anchor_token, int abs_pos0, Stream stream) {
    MtpSlotView& sv = slot_pool_.slot(0);
    if (abs_pos0 < 0 || sv.pending_h_pos != abs_pos0 || !sv.window.contains(abs_pos0)) return;
    run_kv_pairs_slot(0, std::span<const int32_t>(&anchor_token, 1), sv.pending_h_bf16, abs_pos0,
                      stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> verified_tokens,
                                    const uint16_t* verified_taps_bf16_dev, int abs_pos0,
                                    Stream stream) {
    if (verified_tokens.empty() || verified_taps_bf16_dev == nullptr) return;
    MtpSlotView& sv = slot_pool_.slot(0);
    const int take =
        std::min(static_cast<int>(verified_tokens.size()), sv.window.remaining_from(abs_pos0));
    if (take > 0) {
        run_kv_pairs_slot(0, verified_tokens.subspan(0, static_cast<std::size_t>(take)),
                          verified_taps_bf16_dev, abs_pos0, stream);
    }
}

spec::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    const int n = std::min<int>(static_cast<int>(tokens.size()), k_suffix_max_tokens);
    int32_t* const dst = buf().dev_draft_tokens;
    if (n <= 0 || dst == nullptr) return make_greedy_proposal(dst, 0);
    wait_tok_stage();
    std::copy_n(tokens.data(), n, host_solo_stage_->override_toks);
    CUDA_CHECK(cudaMemcpyAsync(dst, host_solo_stage_->override_toks,
                               static_cast<std::size_t>(n) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    tok_stage_done_.record(stream);
    tok_stage_in_flight_ = true;
    return make_greedy_proposal(dst, n);
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const MtpSlotView& sv = slot_pool_.slot(0);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_h_, sv.pending_h_bf16, ckpt_row_bytes_,
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    ckpt_h_pos_ = sv.pending_h_pos;
    ckpt_pos_base_ = sv.window.pos_base;
    const auto encoded = sv.window.encode_meta(ckpt_h_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "spec::MtpDrafter::restore_checkpoint: no saved checkpoint");
    MtpSlotView& sv = slot_pool_.slot(0);
    CUDA_CHECK(cudaMemcpyAsync(sv.pending_h_bf16, dev_ckpt_h_, ckpt_row_bytes_,
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    sv.pending_h_pos = ckpt_h_pos_;
    sv.window.pos_base = ckpt_pos_base_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    std::vector<ConstDeviceSpan> spans;
    spans.push_back(ConstDeviceSpan{dev_ckpt_h_, ckpt_row_bytes_, 0, 1});
    slot_pool_.append_slot0_checkpoint_spans(spans);
    return spans;
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    return MtpSlotPool::to_write_spans(checkpoint_read_spans());
}

std::span<const int32_t> MtpDrafter::context_tokens() const noexcept { return ckpt_ctx_meta_; }

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return slot_pool_.initialized() && slot_pool_.slot(0).window.can_adopt_meta(ctx_tokens);
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    if (!slot_pool_.initialized()) return false;
    int pos = -1;
    int base = 0;
    if (!slot_pool_.slot(0).window.decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_h_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_h_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

void emit_mtp_head(nn::Ctx& c, const MtpHeadArgs& args) {
    const int rows = args.rows;
    const int hidden = args.hidden;
    const weights::Dense& hw = args.lm_head;
    const int valid_v =
        std::clamp(args.draft_vocab > 0 ? args.draft_vocab : hw.rows, 1, hw.rows);
    const int top_k = args.stochastic ? std::min(args.max_sparse_k, valid_v) : 1;

    auto hsc = c.scope();
    auto batch_ids = args.batched ? c.alloc<int32_t>(rows, top_k) : nn::Tensor<int32_t>{};
    auto batch_vals =
        (args.batched && args.stochastic) ? c.alloc<float>(rows, top_k) : nn::Tensor<float>{};
    auto stoch_ids =
        (!args.batched && args.stochastic) ? c.alloc<int32_t>(1, top_k) : nn::Tensor<int32_t>{};
    auto stoch_vals =
        (!args.batched && args.stochastic) ? c.alloc<float>(1, top_k) : nn::Tensor<float>{};

    int32_t* const solo_out_tok =
        args.solo_tok_out_dev != nullptr
            ? args.solo_tok_out_dev
            : (args.solo_tokens_dev != nullptr ? (args.solo_tokens_dev + args.step_idx) : nullptr);
    int32_t* const cand_ids =
        args.batched ? batch_ids.data : (args.stochastic ? stoch_ids.data : solo_out_tok);
    float* const cand_vals =
        args.batched ? batch_vals.data : (args.stochastic ? stoch_vals.data : nullptr);

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        if (args.batched) {
            SEPPIA_CHECK(args.drafter != nullptr, "spec::emit_mtp_head: unbound drafter");
            MtpBatchParams* const bp = args.drafter->batch_staging().device_params();
            if (args.stochastic) {
                kernels::control::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, rows, top_k, bp->in.temperature, bp->in.top_k,
                    bp->in.top_p, bp->in.seed, args.step_idx, MtpBatchStaging::k_max_steps,
                    bp->out.draft_tokens, c.stream);
            } else {
                kernels::control::mtp_scatter_draft_step_tokens(
                    cand_ids, rows, MtpBatchStaging::k_max_steps, args.step_idx,
                    bp->out.draft_tokens, c.stream);
            }
            return;
        }
        if (args.stochastic) {
            if (args.solo_sparse_ids_dev != nullptr && args.solo_sparse_probs_dev != nullptr) {
                const std::size_t off = static_cast<std::size_t>(args.step_idx) *
                                        static_cast<std::size_t>(args.max_sparse_k);
                kernels::head::sample_sparse_topk(
                    cand_ids, cand_vals, top_k, args.solo_temp_dev, args.solo_top_k_dev,
                    args.solo_top_p_dev, args.solo_seed_dev, args.step_idx, solo_out_tok,
                    args.solo_sparse_ids_dev + off, args.solo_sparse_probs_dev + off, c.stream,
                    nullptr);
            } else {
                kernels::control::mtp_sample_batch_step_tokens(
                    cand_ids, cand_vals, 1, top_k, args.solo_temp_dev, args.solo_top_k_dev,
                    args.solo_top_p_dev, args.solo_seed_dev, args.step_idx,
                    k_mtp_staging_max_steps, args.solo_tokens_dev, c.stream);
            }
        }
    };

    const bool can_pruned =
        args.pruned != nullptr && args.pruned->ready && hw.row_map == nullptr &&
        rows <= kernels::head::pruned::k_max_batch_rows &&
        (!args.stochastic ? args.allow_pruned_argmax
                          : (args.allow_pruned_topk && top_k <= args.pruned_max_top_k));
    if (can_pruned) {
        if (!c.is_measuring()) {
            if (!args.stochastic) {
                args.pruned->argmax_rows(args.final_h.data, rows, cand_ids, c.stream, nullptr,
                                         args.softcap, args.solo_prob_out_dev,
                                         args.pruned_vocab_limit);
                if (args.batched) emit_commit();
            } else {
                args.pruned->topk_rows(args.final_h.data, rows, top_k, cand_ids, cand_vals,
                                       c.stream, nullptr, false);
                emit_commit();
            }
        }
        return;
    }

    if (kernels::dense::supports_gemv_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(valid_v);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(args.final_h.data, rows, hidden, hw, valid_v, top_k,
                                      stage_vals.data, stage_ids.data, *args.facts, *args.paths,
                                      c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
                                      args.softcap, cand_ids, cand_vals ? cand_vals : out_val.data,
                                      c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }

    if (kernels::head::supports_q6k_lm_head_topk(hw, rows, top_k)) {
        const int n_blocks = kernels::head::q6k_topk_blocks(valid_v);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(rows, n_blocks * top_k);
        auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::head::q6k_lm_head_topk(args.final_h.data, rows, hidden, hw, valid_v, top_k,
                                            q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                            c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, rows, n_blocks, top_k, 1.0f,
                                      args.softcap, cand_ids, cand_vals ? cand_vals : out_val.data,
                                      c.stream, hw.row_map);
            emit_commit();
        }
        return;
    }

    weights::Dense pruned_w = hw;
    if (pruned_w.row_map == nullptr) pruned_w.rows = valid_v;
    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(pruned_w.rows), 4u));
    auto step_logits = c.alloc<float>(rows, stride);
    nn::LmHead head{};
    head.w = pruned_w;
    head.facts = args.facts;
    head.paths = args.paths;
    head.softcap = args.softcap;
    head.valid_vocab = pruned_w.rows;
    head.forward(c, args.final_h, {step_logits.data, rows, pruned_w.rows});
    if (!args.stochastic && args.argmax_ws != nullptr) {
        if (!c.is_measuring()) {
            nn::Sampler sampler{};
            sampler.argmax(c, {step_logits.data, rows, pruned_w.rows}, cand_ids, stride,
                           *args.argmax_ws);
            if (args.batched) emit_commit();
        }
        return;
    }
    auto stage_vals = c.alloc<float>(rows, kernels::head::k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(rows, kernels::head::k_topk_chunks * top_k);
    auto out_val = (cand_vals == nullptr) ? c.alloc<float>(rows, 1) : nn::Tensor<float>{};
    if (!c.is_measuring()) {
        kernels::head::topk_candidates(step_logits.data, rows, pruned_w.rows, stride, top_k, 1.0f,
                                       0.0f, stage_vals.data, stage_ids.data, cand_ids,
                                       cand_vals ? cand_vals : out_val.data, c.stream,
                                       pruned_w.row_map);
        emit_commit();
    }
}

}  // namespace seppia::spec
