#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "weights/weight_layout.h"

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
constexpr float k_mtp_d1_t1_min_conf = 0.45f;

int resolve_mtp_steps(const draft::Settings& settings) {
    const bool use_setting =
        settings.max_tokens_explicit ||
        (settings.max_tokens > 0 && settings.max_tokens < k_max_mtp_steps);
    const int base = use_setting ? settings.max_tokens : k_default_mtp_steps;
    const int steps =
        settings.max_tokens_explicit ? base : env::integer_or("SEPPIA_MTP_STEPS", base);
    return std::clamp(steps, 1, k_max_mtp_steps);
}

int resolve_mtp_vocab_override(int vocab) {
    const int env_vocab = env::integer_or("SEPPIA_MTP_VOCAB", 0);
    if (env_vocab <= 0) return 0;
    const int lo = std::min(k_mtp_vocab_min, vocab);
    return std::clamp(env_vocab, lo, vocab);
}

spec::MtpOps make_mtp_ops(MtpState* state) noexcept {
    spec::MtpOps ops{};
    ops.self = state;
    ops.config = [](const void* self) noexcept {
        return static_cast<const MtpState*>(self)->config();
    };
    ops.make_pool_spec = [](const void* self, int ctx_tokens, std::size_t usable_vram_bytes,
                            int target_slots) {
        return static_cast<const MtpState*>(self)->make_pool_spec(ctx_tokens, usable_vram_bytes,
                                                                  target_slots);
    };
    ops.vram_floor_bytes = [](const void* self) noexcept {
        return static_cast<const MtpState*>(self)->vram_floor_bytes();
    };
    ops.slot_rope_deltas = [](const void* self) noexcept {
        return static_cast<const MtpState*>(self)->slot_rope_deltas();
    };
    ops.on_pool_rebuilt = [](void* self, const MtpSlotPool& pool) {
        static_cast<MtpState*>(self)->on_pool_rebuilt(pool);
    };
    ops.observe_tokens_hook = [](void* self, std::span<const int32_t> tokens) noexcept {
        static_cast<MtpState*>(self)->observe_tokens(tokens);
    };
    ops.graph_flags_for = [](void* self, int, bool, int, int& out_draft_vocab,
                             uint8_t& out_extra_bucket) {
        out_draft_vocab = static_cast<const MtpState*>(self)->active_draft_vocab();
        out_extra_bucket = 0;
        return uint64_t{0};
    };
    ops.emit_kv_only_slot = [](void* self, nn::Ctx& c, int32_t slot_id, int tokens,
                               const int32_t* tok_dev, std::span<const int32_t> host_tokens,
                               nn::Tensor<const nn::TapScalar> h_in, int cell0, int rope_pos0,
                               const int64_t* pos_dev) {
        static_cast<const MtpState*>(self)->emit_kv_only_slot(c, slot_id, tokens, tok_dev,
                                                              host_tokens, h_in, cell0, rope_pos0,
                                                              pos_dev);
    };
    ops.emit_kv_only_slots = [](void* self, nn::Ctx& c, int total_rows, int bucket_slots,
                                const int32_t* tok_dev, nn::Tensor<const nn::TapScalar> h_in,
                                const kernels::SlotInput* slots_dev, const int64_t* rope_off_dev) {
        static_cast<const MtpState*>(self)->emit_kv_only_slots(c, total_rows, bucket_slots, tok_dev,
                                                               h_in, slots_dev, rope_off_dev);
    };
    ops.emit_step = [](void* self, nn::Ctx& c, int exec_slots, int step_idx, const int32_t* tok_dev,
                       const nn::TapScalar* host_embed_dev, nn::Tensor<const nn::TapScalar> h_in,
                       const int64_t* solo_pos_dev, const kernels::SlotInput* slots_dev,
                       const int64_t* rope_off_dev, int draft_vocab, bool stochastic, uint64_t) {
        static_cast<const MtpState*>(self)->emit_step(
            c, exec_slots, step_idx, tok_dev, reinterpret_cast<const __nv_bfloat16*>(host_embed_dev),
            h_in, solo_pos_dev, slots_dev, rope_off_dev, draft_vocab, stochastic,
            slots_dev != nullptr);
    };
    ops.scratch_ctx = [](void* self, Stream s) {
        return static_cast<const MtpState*>(self)->scratch_ctx(s);
    };
    ops.stage_host_embed = [](void* self, nn::Ctx& c, std::span<const int32_t> toks,
                              nn::TapScalar* dst_dev) {
        static_cast<const MtpState*>(self)->stage_host_embed(
            c, toks, reinterpret_cast<__nv_bfloat16*>(dst_dev));
    };
    ops.dev_draft_tokens = [](void* self) noexcept {
        return static_cast<MtpState*>(self)->dev_draft_tokens_;
    };
    ops.dev_h_cur = [](void* self) noexcept {
        return reinterpret_cast<nn::TapScalar*>(static_cast<MtpState*>(self)->dev_hc_cur_);
    };
    ops.dev_embed_stage = [](void* self) noexcept {
        return reinterpret_cast<nn::TapScalar*>(static_cast<MtpState*>(self)->dev_embed_stage_);
    };
    ops.stable_taps_ptr = [](const void* self) noexcept -> const void* {
        return static_cast<const MtpState*>(self)->stable_taps_ptr();
    };
    ops.make_proposal = [](const void* self, int count, bool stochastic, int draft_vocab) noexcept {
        return static_cast<const MtpState*>(self)->make_proposal(count, stochastic, draft_vocab);
    };
    ops.stage_solo_sampling = [](void* self, float temperature, uint64_t seed, int steps,
                                 Stream s) {
        static_cast<MtpState*>(self)->stage_solo_sampling(temperature, seed, steps, s);
    };
    ops.set_sampling = [](void* self, int32_t top_k, float top_p) noexcept {
        auto& st = *static_cast<MtpState*>(self);
        st.sampling_top_k_ = top_k;
        st.sampling_top_p_ = top_p;
    };
    ops.extra_workspace_bytes = [](const void* self) noexcept {
        const auto& st = *static_cast<const MtpState*>(self);
        return st.fixed_arena_.capacity_bytes() + st.scratch_arena_.capacity_bytes();
    };
    ops.on_reset = [](void* self, Stream) noexcept {
        auto& st = *static_cast<MtpState*>(self);
        st.obs_total_ = 0;
        st.obs_gt_t0_ = 0;
        st.obs_gt_t1_ = 0;
        st.obs_gt_t2_ = 0;
    };
    ops.on_clear_caches = [](void* self) noexcept {
        auto& st = *static_cast<MtpState*>(self);
        if (st.sample_h2d_in_flight_ && st.sample_h2d_done_) {
            cuda::drain_teardown(st.sample_h2d_done_);
            st.sample_h2d_in_flight_ = false;
        }
    };
    ops.destroy_self = [](void* self) noexcept { delete static_cast<MtpState*>(self); };
    return ops;
}

}  // namespace

MtpState::MtpState(Model& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.cfg_.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      fitted_ctx_tokens_(std::max(16, max_ctx_tokens)),
      max_ctx_tokens_(std::max(16, max_ctx_tokens)),
      max_steps_(resolve_mtp_steps(settings)),
      vocab_override_(resolve_mtp_vocab_override(rt.model_.vocab_size)),
      graphs_enabled_(rt.graphs_enabled_) {
    weights_ = load_mtp_weights(rt_.cfg_, rt_.model_, rt_.stream_.get());
    uint64_t fp = math::fnv1a64("seppia.qwen4.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;
    sample_h2d_done_ = cuda::Event::create();
    allocate_fixed_buffers();
}

MtpState::~MtpState() noexcept {
    if (sample_h2d_in_flight_ && sample_h2d_done_) {
        cuda::drain_teardown(sample_h2d_done_);
        sample_h2d_in_flight_ = false;
    }
}

int MtpState::hc_dim() const noexcept {
    return eff_hc_count(rt_.model_) * rt_.model_.hidden;
}

int32_t MtpState::image_token_id() const noexcept {
    return rt_.model_.ple_image_token_id > 0 ? rt_.model_.ple_image_token_id : 248056;
}

std::size_t MtpState::vram_floor_bytes() const noexcept { return rt_.cfg_.vram_floor_bytes; }

std::span<const int64_t> MtpState::slot_rope_deltas() const noexcept {
    if (rt_.state_ == nullptr) return {};
    return std::span<const int64_t>(rt_.state_->rope_pos_delta.data(),
                                    rt_.state_->rope_pos_delta.size());
}

const void* MtpState::stable_taps_ptr() const noexcept {
    return rt_.state_ != nullptr ? rt_.state_->dev_hc_mid : nullptr;
}

spec::MtpConfig MtpState::config() const noexcept {
    return spec::MtpConfig{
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
}

MtpSlotPoolSpec MtpState::make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                         int requested_slots) const noexcept {
    const int page_toks = kernels::attn::k_kv_page_tokens;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int eff_ctx = std::max(16, fitted_ctx_tokens_ > 0 ? fitted_ctx_tokens_ : slot0_ctx);
    const std::size_t page_bytes =
        kernels::attn::gqa_k_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        kernels::attn::gqa_v_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        kernels::attn::gqa_aux_bytes(kv_fmt_, page_toks, kv_heads, head_dim);
    const std::size_t pending_h_bytes = static_cast<std::size_t>(hc_dim()) * sizeof(uint16_t);
    const int target_extra =
        requested_slots > 1 ? (requested_slots - 1) : (k_mtp_max_batch_slots - 1);
    const MtpRingSizing ring =
        plan_mtp_ring_ctx(eff_ctx, 16, page_toks, page_bytes, usable_vram_bytes,
                          rt_.cfg_.facts.vram_bytes, target_extra, pending_h_bytes,
                          sizeof(int32_t));

    MtpSlotPoolSpec spec{};
    spec.max_slots = k_mtp_max_neural_slots;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = ring.slot0_ctx_tokens;
    spec.extra_slot_ctx_tokens = ring.extra_slot_ctx_tokens;
    spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = kernels::attn::gqa_k_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
        .v_bytes = kernels::attn::gqa_v_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
        .aux_bytes =
            kernels::attn::gqa_aux_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
        .extra_plane_bytes = 0,
    };
    spec.extra_planes = MtpPlaneBytes{
        .k_bytes =
            kernels::attn::gqa_k_bytes(kv_fmt_, ring.extra_slot_ctx_tokens, kv_heads, head_dim),
        .v_bytes =
            kernels::attn::gqa_v_bytes(kv_fmt_, ring.extra_slot_ctx_tokens, kv_heads, head_dim),
        .aux_bytes =
            kernels::attn::gqa_aux_bytes(kv_fmt_, ring.extra_slot_ctx_tokens, kv_heads, head_dim),
        .extra_plane_bytes = 0,
    };
    spec.pending_h_bytes = pending_h_bytes;
    spec.extra_vram_budget_bytes = ring.extra_vram_budget_bytes;
    spec.paged_kv = true;
    spec.kv_page_tokens = page_toks;
    return spec;
}

void MtpState::allocate_fixed_buffers() {
    const int hidden = rt_.model_.hidden;
    const int hd = hc_dim();

    Bump b = Bump::measure();
    const std::size_t o_hc_cur = weights::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hd) *
               sizeof(__nv_bfloat16));
    const std::size_t o_emb = weights::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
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

void MtpState::allocate_scratch(const MtpSlotPool& pool) {
    const int hd = hc_dim();
    const int vocab = rt_.model_.vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_step(m_greedy, 1, 0, nullptr, nullptr, {nullptr, 1, hd}, nullptr, nullptr, nullptr, vocab,
              false, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_step(m_stoch, 1, 0, nullptr, nullptr, {nullptr, 1, hd}, nullptr, nullptr, nullptr, vocab,
              true, false);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int slots_n = std::max(1, pool.slot_count());
    const int max_exec = bucket_mtp_batch_slots(std::min(slots_n, k_mtp_max_batch_slots));
    for (int exec_m : k_mtp_batch_slot_buckets) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            auto sc = m_b.scope();
            auto first_hc = m_b.alloc<__nv_bfloat16>(exec_m, hd);
            emit_step(m_b, exec_m, 0, nullptr, nullptr, first_hc, nullptr, nullptr, nullptr, vocab,
                      stoch, true);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slots_n > 1) {
        const int obs_slots = std::min(slots_n, k_mtp_max_batch_slots);
        for (int obs_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {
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

void MtpState::on_pool_rebuilt(const MtpSlotPool& pool) {
    pool_ = &pool;
    max_ctx_tokens_ = pool.spec().slot0_ctx_tokens;
    allocate_scratch(pool);
}

void MtpState::observe_tokens(std::span<const int32_t> tokens) noexcept {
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

int MtpState::active_draft_vocab() const noexcept {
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

draft::Proposal MtpState::make_proposal(int produced, bool stochastic,
                                        int draft_vocab) const noexcept {
    draft::Proposal p = make_greedy_proposal(dev_draft_tokens_, produced);
    if (stochastic && produced > 0 && dev_sparse_ids_ != nullptr && dev_sparse_probs_ != nullptr) {
        p.sparse_ids_dev = dev_sparse_ids_;
        p.sparse_probs_dev = dev_sparse_probs_;
        p.sparse_stride_elems = k_mtp_sparse_k;
        p.sparse_k_elems = std::min(k_mtp_sparse_k, draft_vocab);
    }
    return p;
}

void MtpState::wait_sample_stage() {
    if (sample_h2d_in_flight_ && sample_h2d_done_) {
        cuda::sync_stage(sample_h2d_done_);
        sample_h2d_in_flight_ = false;
    }
}

MtpDrafter::MtpDrafter(std::unique_ptr<MtpState> state, int max_ctx_tokens, Stream stream)
    : host_(
          [&] {
              spec::MtpOps ops = make_mtp_ops(state.get());
              ops.destroy_self = nullptr;
              return ops;
          }(),
          max_ctx_tokens, stream) {
    host_.ops().destroy_self = [](void* p) noexcept { delete static_cast<MtpState*>(p); };
    MtpState* const raw = state.release();
    raw->bind_host(&host_);
}

MtpDrafter::MtpDrafter(Model& rt, const draft::Settings& settings, int max_ctx_tokens)
    : MtpDrafter(std::make_unique<MtpState>(rt, settings, max_ctx_tokens), max_ctx_tokens,
                 rt.stream()) {}

int MtpDrafter::max_ctx() const noexcept {
    return host_.ops().self != nullptr ? static_cast<const MtpState*>(host_.ops().self)->max_ctx_tokens_
                                       : 0;
}

void MtpDrafter::resize_ctx(int fitted_ctx_tokens) {
    if (host_.ops().self == nullptr) return;
    auto* const state = static_cast<MtpState*>(host_.ops().self);
    state->fitted_ctx_tokens_ = std::max(16, fitted_ctx_tokens);
    host_.init_slots(std::max(1, host_.slot_pool().slot_count()), 0, state->rt_.stream());
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid ||
        (kind == draft::Kind::mtp && env::integer_or("SEPPIA_MTP_SUFFIX", 1) != 0)) {
        auto state = std::make_unique<MtpState>(rt, settings, max_ctx_tokens);
        MtpState* const state_ptr = state.get();
        const int max_steps = state_ptr->max_steps_;
        const int32_t placeholder_id = state_ptr->image_token_id();
        spec::MtpOps ops = make_mtp_ops(state_ptr);
        const auto destroy_fn = ops.destroy_self;
        ops.destroy_self = nullptr;
        spec::HybridConfig hcfg{};
        hcfg.allow_stochastic_suffix = true;
        hcfg.min_t1_suffix_len = k_mtp_suffix_t1_min_len;
        hcfg.d1_t1_min_conf = k_mtp_d1_t1_min_conf;
        hcfg.suffix_max_tokens = settings.max_tokens_explicit
                                     ? std::min(max_steps, draft::k_suffix_max_tokens)
                                     : draft::k_suffix_max_tokens;
        hcfg.kind = kind;
        const std::string_view name =
            kind == draft::Kind::mtp ? "Qwen4 MTP drafter" : "Qwen4 MTP + Suffix drafter";
        auto drafter = std::make_unique<spec::SuffixHybridDrafter<spec::MtpHost>>(
            name, "seppia.qwen4.hybrid_mtp.v1", hcfg, settings, max_ctx_tokens, placeholder_id, ops,
            max_ctx_tokens, rt.stream());
        drafter->inner().ops().destroy_self = destroy_fn;
        state.release();
        state_ptr->bind_host(&drafter->inner());
        return drafter;
    }

    return std::make_unique<MtpDrafter>(rt, settings, max_ctx_tokens);
}

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens) {
    if (drafter == nullptr) return;
    spec::MtpHost* host = nullptr;
    if (auto* mtp = dynamic_cast<MtpDrafter*>(drafter)) {
        host = &mtp->host();
    } else if (auto* direct = dynamic_cast<spec::MtpHost*>(drafter)) {
        host = direct;
    } else if (auto* hyb = dynamic_cast<spec::SuffixHybridDrafter<spec::MtpHost>*>(drafter)) {
        host = &hyb->inner();
    }
    if (host == nullptr || host->ops().self == nullptr) return;
    auto* const state = static_cast<MtpState*>(host->ops().self);
    state->fitted_ctx_tokens_ = std::max(16, fitted_ctx_tokens);
    if (host->slot_pool().initialized() && host->slot_pool().slot_count() > 1) {
        host->init_slots(host->slot_pool().slot_count(), 0, state->rt_.stream());
    }
}

}  // namespace seppia::models::qwen4
