#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "spec/suffix_hybrid.h"
#include "weights/layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = weights::k_align_bytes;
constexpr int k_mtp_suffix_t1_min_len = 8;

int resolve_mtp_steps(const spec::Settings& settings) {
    const bool use_setting =
        settings.max_tokens_explicit ||
        (settings.max_tokens > 0 && settings.max_tokens < k_max_mtp_steps);
    const int base = use_setting ? settings.max_tokens : k_default_mtp_steps;
    const int steps =
        settings.max_tokens_explicit ? base : env::integer_or("SEPPIA_MTP_STEPS", base);
    return std::clamp(steps, 1, k_max_mtp_steps);
}

int resolve_mtp_vocab_override(const spec::Settings& settings, int vocab) {
    const int raw = settings.vocab_override > 0 ? settings.vocab_override
                                                : env::integer_or("SEPPIA_MTP_VOCAB", 0);
    if (raw <= 0) return 0;
    const int lo = std::min(k_mtp_vocab_min, vocab);
    return std::clamp(raw, lo, vocab);
}

}  // namespace

MtpBackend::MtpBackend(Model& rt, const spec::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.cfg_.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      fitted_ctx_tokens_(std::max(16, max_ctx_tokens)),
      max_ctx_tokens_(std::max(16, max_ctx_tokens)),
      max_steps_(resolve_mtp_steps(settings)),
      vocab_override_(resolve_mtp_vocab_override(settings, rt.model_.vocab_size)),
      graphs_enabled_(rt.graphs_enabled_) {
    weights_ = load_mtp_weights(rt_.cfg_, rt_.model_, rt_.stream_.get());
    uint64_t fp = math::fnv1a64("seppia.qwen4.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;
    sample_h2d_done_ = cuda::Event::create();
    allocate_fixed_buffers();
    refresh_buffers();
}

MtpBackend::~MtpBackend() noexcept { on_clear_caches(); }

int MtpBackend::hc_dim() const noexcept { return eff_hc_count(rt_.model_) * rt_.model_.hidden; }

int32_t MtpBackend::image_token_id() const noexcept {
    return rt_.model_.ple_image_token_id > 0 ? rt_.model_.ple_image_token_id : 248056;
}

spec::MtpBuffers MtpBackend::buffers() const noexcept {
    spec::MtpBuffers out = buffers_;
    if (rt_.state_ != nullptr) {
        out.slot_rope_deltas = std::span<const int64_t>(rt_.state_->rope_pos_delta.data(),
                                                        rt_.state_->rope_pos_delta.size());
        out.stable_taps_ptr = rt_.state_->dev_hc_mid;
        out.q8_workspace = rt_.state_->q8_workspace.data();
        out.q8_workspace_bytes = rt_.state_->q8_workspace.bytes();
    } else {
        out.slot_rope_deltas = {};
        out.stable_taps_ptr = nullptr;
        out.q8_workspace = nullptr;
        out.q8_workspace_bytes = 0;
    }
    return out;
}

void MtpBackend::refresh_buffers() noexcept {
    buffers_.cfg = spec::MtpConfig{
        .hidden_row_elems = hc_dim(),
        .max_steps = max_steps_,
        .kv_chunk_tokens = k_mtp_kv_chunk,
        .max_decode_m = k_max_decode_m,
        .sanitize_placeholder_id = image_token_id(),
        .vocab_size = rt_.model_.vocab_size,
        .zero_kv_on_reset = true,
        .embed_on_host = rt_.weights_->embed_on_host,
        .graphs_enabled = graphs_enabled_,
        .has_taps = true,
        .default_confidence = 0.75f,
        .display_name = "Qwen4 MTP drafter",
        .family_tag = "qwen4::mtp",
        .fingerprint_hash = fingerprint_hash_,
        .requested_tap_layers = {},
    };
    buffers_.vram_floor_bytes = rt_.cfg_.vram_floor_bytes;
    buffers_.extra_workspace_bytes = fixed_arena_.capacity_bytes() + scratch_arena_.capacity_bytes();
    buffers_.dev_draft_tokens = dev_draft_tokens_;
    buffers_.dev_sparse_ids = dev_sparse_ids_;
    buffers_.dev_sparse_probs = dev_sparse_probs_;
    buffers_.sparse_stride_elems = k_mtp_sparse_k;
    buffers_.dev_h_cur = reinterpret_cast<nn::TapScalar*>(dev_hc_cur_);
    buffers_.dev_embed_stage = reinterpret_cast<nn::TapScalar*>(dev_embed_stage_);
    buffers_.scratch_base = scratch_arena_.data();
    buffers_.scratch_bytes = scratch_arena_.capacity_bytes();
}

spec::MtpSlotPoolSpec MtpBackend::configure_pool(int slot0_ctx, std::size_t usable_vram_bytes,
                                                 int requested_slots,
                                                 const spec::MtpSlotPool* rebuilt) {
    if (rebuilt != nullptr) {
        pool_ = rebuilt;
        max_ctx_tokens_ = rebuilt->spec().slot0_ctx_tokens;
        allocate_scratch(*rebuilt);
        refresh_buffers();
        return rebuilt->spec();
    }

    const int page_toks = seppia::kernels::attn::k_kv_page_tokens;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int eff_ctx = std::max(16, fitted_ctx_tokens_ > 0 ? fitted_ctx_tokens_ : slot0_ctx);
    const std::size_t page_bytes =
        seppia::kernels::attn::gqa_k_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        seppia::kernels::attn::gqa_v_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        seppia::kernels::attn::gqa_aux_bytes(kv_fmt_, page_toks, kv_heads, head_dim);
    const std::size_t pending_h_bytes = static_cast<std::size_t>(hc_dim()) * sizeof(uint16_t);
    const int target_extra =
        requested_slots > 1 ? (requested_slots - 1) : (spec::k_mtp_max_batch_slots - 1);
    const spec::MtpRingSizing ring =
        spec::plan_mtp_ring_ctx(eff_ctx, 16, page_toks, page_bytes, usable_vram_bytes,
                                rt_.cfg_.facts.vram_bytes, target_extra, pending_h_bytes,
                                sizeof(int32_t));

    spec::MtpSlotPoolSpec sp{};
    sp.max_slots = spec::k_mtp_max_neural_slots;
    sp.min_slots = 2;
    sp.slot0_ctx_tokens = ring.slot0_ctx_tokens;
    sp.extra_slot_ctx_tokens = ring.extra_slot_ctx_tokens;
    sp.slot0_planes = spec::MtpPlaneBytes{
        .k_bytes = seppia::kernels::attn::gqa_k_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads,
                                                      head_dim),
        .v_bytes = seppia::kernels::attn::gqa_v_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads,
                                                      head_dim),
        .aux_bytes = seppia::kernels::attn::gqa_aux_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads,
                                                          head_dim),
        .extra_plane_bytes = 0,
    };
    sp.extra_planes = spec::MtpPlaneBytes{
        .k_bytes = seppia::kernels::attn::gqa_k_bytes(kv_fmt_, ring.extra_slot_ctx_tokens, kv_heads,
                                                      head_dim),
        .v_bytes = seppia::kernels::attn::gqa_v_bytes(kv_fmt_, ring.extra_slot_ctx_tokens, kv_heads,
                                                      head_dim),
        .aux_bytes = seppia::kernels::attn::gqa_aux_bytes(kv_fmt_, ring.extra_slot_ctx_tokens,
                                                          kv_heads, head_dim),
        .extra_plane_bytes = 0,
    };
    sp.pending_h_bytes = pending_h_bytes;
    sp.extra_vram_budget_bytes = ring.extra_vram_budget_bytes;
    sp.paged_kv = true;
    sp.kv_page_tokens = page_toks;
    return sp;
}

void MtpBackend::allocate_fixed_buffers() {
    const int hidden = rt_.model_.hidden;
    const int hd = hc_dim();

    Bump b = Bump::measure();
    const std::size_t o_hc_cur = weights::bump_offset(
        b, static_cast<std::size_t>(spec::k_mtp_max_batch_slots) * static_cast<std::size_t>(hd) *
               sizeof(__nv_bfloat16));
    const std::size_t o_emb = weights::bump_offset(
        b, static_cast<std::size_t>(spec::k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_draft_tok =
        weights::bump_offset(b, static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = weights::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = weights::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_samp = weights::bump_offset(b, sizeof(MtpSoloSampleParams));

    fixed_arena_.resize(b.used_bytes(k_align_bytes), rt_.stream());
    dev_hc_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_hc_cur));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_solo_sampling_ = reinterpret_cast<MtpSoloSampleParams*>(fixed_arena_.at(o_samp));

    const std::size_t host_b = math::align_up(sizeof(MtpSoloSampleParams), k_align_bytes);
    auto pinned = cuda::try_pin(host_b, os::host_pin_headroom_bytes(), nullptr, "unpinned_host");
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen4::mtp: sample staging fell back to pageable");
    }
    sample_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(host_b);
    std::memset(sample_pinned_.data(), 0, host_b);
    host_solo_sampling_ = reinterpret_cast<MtpSoloSampleParams*>(sample_pinned_.data());
}

void MtpBackend::allocate_scratch(const spec::MtpSlotPool& pool) {
    const int hd = hc_dim();
    const int vocab = rt_.model_.vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_step_impl(m_greedy, 1, 0, nullptr, nullptr, {nullptr, 1, hd}, nullptr, nullptr, nullptr,
                   vocab, false, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_step_impl(m_stoch, 1, 0, nullptr, nullptr, {nullptr, 1, hd}, nullptr, nullptr, nullptr,
                   vocab, true, false);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int slots_n = std::max(1, pool.slot_count());
    const int max_exec = spec::bucket_mtp_batch_slots(std::min(slots_n, spec::k_mtp_max_batch_slots));
    for (int exec_m : spec::k_mtp_batch_slot_buckets) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            auto sc = m_b.scope();
            auto first_hc = m_b.alloc<__nv_bfloat16>(exec_m, hd);
            emit_step_impl(m_b, exec_m, 0, nullptr, nullptr, first_hc, nullptr, nullptr, nullptr,
                           vocab, stoch, true);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slots_n > 1) {
        const int obs_slots = std::min(slots_n, spec::k_mtp_max_batch_slots);
        for (int obs_m : spec::mtp_kv_scratch_probe_tokens(spec::k_mtp_max_batch_observe_rows)) {
            nn::Ctx m_obs = nn::Ctx::measure();
            auto sc = m_obs.scope();
            auto hc_in = m_obs.alloc<__nv_bfloat16>(obs_m, hd);
            emit_kv_only_slots(m_obs, obs_m, obs_slots, nullptr, hc_in, nullptr, nullptr);
            bytes = std::max(bytes, m_obs.total_bytes());
        }
    }
    for (int kv_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only_slot(m_kv, 0, kv_m, nullptr, {}, {nullptr, kv_m, hd}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes, rt_.stream());
}

void MtpBackend::observe_tokens(std::span<const int32_t> tokens) noexcept {
    const int vocab = rt_.model_.vocab_size;
    if (vocab_override_ > 0 || vocab <= k_default_mtp_vocab) return;
    const int special_cut = vocab > 512 ? (vocab - 512) : vocab;
    for (int32_t id : tokens) {
        if (id < 0 || id >= special_cut) continue;
        ++obs_total_;
        if (id >= k_default_mtp_vocab) ++obs_gt_t0_;
        if (id >= k_mtp_vocab_tier1) ++obs_gt_t1_;
        if (id >= k_mtp_vocab_tier2) ++obs_gt_t2_;
    }
}

int MtpBackend::active_draft_vocab() const noexcept {
    const int vocab = rt_.model_.vocab_size;
    if (vocab_override_ > 0) return std::min(vocab_override_, vocab);
    if (vocab <= k_default_mtp_vocab) return vocab;
    if (obs_total_ >= 16) {
        if (obs_gt_t2_ * 8 > obs_total_) return vocab;
        if (obs_gt_t1_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier2, vocab);
        if (obs_gt_t0_ * 8 > obs_total_) return std::min(k_mtp_vocab_tier1, vocab);
    }
    return std::min(k_default_mtp_vocab, vocab);
}

spec::MtpGraphPlan MtpBackend::plan_graph(int, bool, int) {
    return {.flags = 0, .draft_vocab = active_draft_vocab(), .extra_bucket = 0};
}

void MtpBackend::on_reset(Stream) noexcept {
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

void MtpBackend::on_clear_caches() noexcept {
    if (sample_h2d_in_flight_ && sample_h2d_done_) {
        cuda::drain_teardown(sample_h2d_done_);
        sample_h2d_in_flight_ = false;
    }
}

void MtpBackend::wait_sample_stage() {
    if (sample_h2d_in_flight_ && sample_h2d_done_) {
        cuda::sync_stage(sample_h2d_done_);
        sample_h2d_in_flight_ = false;
    }
}

std::unique_ptr<spec::Drafter> make_mtp_drafter(Model& rt, spec::Kind kind,
                                                 const spec::Settings& settings,
                                                 int max_ctx_tokens) {
    auto backend = std::make_unique<MtpBackend>(rt, settings, max_ctx_tokens);
    const int max_steps = backend->max_steps();
    const int32_t placeholder_id = backend->image_token_id();
    auto mtp = std::make_unique<spec::MtpDrafter>(std::move(backend), max_ctx_tokens, rt.stream());
    if (kind == spec::Kind::hybrid ||
        (kind == spec::Kind::mtp && env::integer_or("SEPPIA_MTP_SUFFIX", 1) != 0)) {
        spec::HybridConfig hcfg{};
        hcfg.override_mode = spec::HybridOverride::strong_or_cost;
        hcfg.allow_stochastic_suffix = true;
        hcfg.min_t1_suffix_len = k_mtp_suffix_t1_min_len;
        hcfg.suffix_max_tokens = settings.max_tokens_explicit
                                     ? std::min(max_steps, spec::k_suffix_max_tokens)
                                     : spec::k_suffix_max_tokens;
        hcfg.kind = kind;
        const std::string_view name =
            kind == spec::Kind::mtp ? "Qwen4 MTP drafter" : "Qwen4 MTP + Suffix drafter";
        return std::make_unique<spec::SuffixHybridDrafter>(
            std::move(mtp), name, "seppia.qwen4.hybrid_mtp.v1", hcfg, settings, max_ctx_tokens,
            placeholder_id);
    }
    return mtp;
}

void resize_mtp_drafter_ctx(spec::Drafter* drafter, int fitted_ctx_tokens) {
    if (drafter == nullptr) return;
    if (auto* hyb = dynamic_cast<spec::SuffixHybridDrafter*>(drafter)) drafter = &hyb->inner();
    auto* mtp = dynamic_cast<spec::MtpDrafter*>(drafter);
    if (mtp == nullptr) return;
    auto* backend = dynamic_cast<MtpBackend*>(&mtp->backend());
    if (backend == nullptr) return;
    backend->set_fitted_ctx(fitted_ctx_tokens);
    if (mtp->slot_pool().initialized() && mtp->slot_pool().slot_count() > 1) {
        mtp->init_slots(mtp->slot_pool().slot_count(), 0, backend->stream());
    }
}

}  // namespace seppia::models::qwen4
