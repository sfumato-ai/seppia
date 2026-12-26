#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr int k_mtp_suffix_t1_min_len = 8;

bool is_strong_suffix(const draft::SuffixMatch& m, bool stochastic) noexcept {
    return stochastic ? (m.count >= 2 && m.match_len >= k_mtp_suffix_t1_min_len) : m.is_strong();
}

int resolve_mtp_steps(const draft::Settings& settings) noexcept {
    const int base = (settings.max_tokens_explicit || settings.max_tokens > 0)
                         ? settings.max_tokens
                         : k_default_mtp_steps;
    return std::clamp(base, 1, k_max_mtp_steps);
}

}  // namespace

MtpDrafter::MtpDrafter(Qwen35Runtime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.runtime_config().facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      max_steps_(resolve_mtp_steps(settings)),
      graphs_enabled_(rt.runtime_config().use_cuda_graphs) {
    weights_ = load_mtp_weights(rt_.runtime_config(), rt_.config(), rt_.stream());
    uint64_t fp = math::fnv1a64("seppia.qwen35.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    tok_stage_done_ = cuda::Event::create();
    allocate_fixed_buffers();
    batch_staging_.init(rt_.stream());
    if (max_ctx_tokens >= 16) ensure_allocated(max_ctx_tokens);
}

MtpDrafter::~MtpDrafter() noexcept {
    batch_staging_.drain_teardown();
    if (tok_stage_in_flight_) {
        cuda::drain_teardown(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
    draft_graphs_.clear(rt_.stream());
}

void MtpDrafter::clear_caches() {
    batch_staging_.drain_in_flight();
    if (tok_stage_in_flight_) {
        cuda::sync_stage(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
    draft_graphs_.clear(rt_.stream());
}

int32_t MtpDrafter::image_token_id() const noexcept {
    return rt_.config().ple_image_token_id > 0 ? rt_.config().ple_image_token_id
                                               : k_image_placeholder_token_id;
}

MtpSlotPoolSpec MtpDrafter::make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                           int requested_slots) const noexcept {
    const int page_toks = kernels::attn::k_kv_page_tokens;
    const int kv_heads = rt_.config().kv_heads;
    const int head_dim = rt_.config().head_dim;
    const std::size_t page_bytes =
        kernels::attn::gqa_k_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        kernels::attn::gqa_v_bytes(kv_fmt_, page_toks, kv_heads, head_dim) +
        kernels::attn::gqa_aux_bytes(kv_fmt_, page_toks, kv_heads, head_dim);
    const std::size_t pending_h_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    const int target_extra =
        requested_slots > 1 ? (requested_slots - 1) : (k_mtp_max_batch_slots - 1);
    const MtpRingSizing ring =
        plan_mtp_ring_ctx(slot0_ctx, 16, page_toks, page_bytes, usable_vram_bytes,
                          rt_.runtime_config().facts.vram_bytes, target_extra, pending_h_bytes,
                          sizeof(int32_t));

    MtpSlotPoolSpec spec{};
    spec.max_slots = k_mtp_max_neural_slots;
    spec.min_slots = 2;
    spec.slot0_ctx_tokens = ring.slot0_ctx_tokens;
    spec.extra_slot_ctx_tokens = ring.extra_slot_ctx_tokens;
    spec.slot0_planes = MtpPlaneBytes{
        .k_bytes = kernels::attn::gqa_k_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
        .v_bytes = kernels::attn::gqa_v_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
        .aux_bytes = kernels::attn::gqa_aux_bytes(kv_fmt_, ring.slot0_ctx_tokens, kv_heads, head_dim),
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

void MtpDrafter::allocate_fixed_buffers() {
    const int hidden = rt_.config().hidden;
    Bump b = Bump::measure();
    const std::size_t o_h_cur = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_ckpt =
        model::bump_offset(b, static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_emb = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_mtp_kv_chunk) * sizeof(int32_t));
    const std::size_t o_draft_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t o_override_tok =
        model::bump_offset(b, static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = model::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = model::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_stage = model::bump_offset(b, sizeof(MtpStepStage));

    fixed_arena_.resize(b.used_bytes(k_align_bytes), rt_.stream());
    dev_h_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_h_cur));
    dev_ckpt_h_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_ckpt));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_tok_in_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_tok));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_override_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_override_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_step_stage_ = reinterpret_cast<MtpStepStage*>(fixed_arena_.at(o_stage));

    constexpr std::size_t k_io_bytes = 2560;
    auto pinned = cuda::try_pin(k_io_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen35::mtp: IO staging buffer fell back to pageable");
    }
    io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_bytes);
    std::byte* p = io_pinned_.data();
    host_tok_stage_ = reinterpret_cast<int32_t*>(p);
    host_step_stage_ = reinterpret_cast<MtpStepStage*>(p + 1024);
    host_override_stage_ = reinterpret_cast<int32_t*>(p + 1536);
    host_step_tok_ = reinterpret_cast<int32_t*>(p + 1792);
}

void MtpDrafter::allocate_scratch() {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.config().vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_chain(m_greedy, 1, {nullptr, 1, hidden}, vocab, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_chain(m_stoch, 1, {nullptr, 1, hidden}, vocab, true);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int slots_n = std::max(1, slot_pool_.slot_count());
    const int max_exec = bucket_mtp_batch_slots(std::min(slots_n, k_mtp_max_batch_slots));
    for (int exec_m : {1, 2, 4, 8, 12, 16, 24, 32, 48, 64}) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            emit_batch_propose(m_b, exec_m, 1, vocab, stoch);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slots_n > 1) {
        const int obs_slots = std::min(slots_n, k_mtp_max_batch_slots);
        for (int obs_m : mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {
            nn::Ctx m_obs = nn::Ctx::measure();
            auto sc = m_obs.scope();
            auto h_in = m_obs.alloc<__nv_bfloat16>(obs_m, hidden);
            emit_kv_only_slots(m_obs, obs_m, obs_slots, nullptr, h_in, nullptr, nullptr);
            bytes = std::max(bytes, m_obs.total_bytes());
        }
    }
    for (int kv_m : mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only_slot(m_kv, 0, kv_m, nullptr, {}, {nullptr, kv_m, hidden}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes, rt_.stream());
}

void MtpDrafter::allocate_kv_pool(int slot0_ctx, int slot_count, Stream stream) {
    SEPPIA_CHECK(slot0_ctx >= 16, "qwen35::MtpDrafter: ctx_tokens must be >= 16");
    const int clamped_slots = std::clamp(slot_count, 1, k_mtp_max_neural_slots);
    const std::size_t live_usable =
        cuda::available_vram_above_floor(-1, rt_.runtime_config().vram_floor_bytes);
    const std::size_t usable =
        slot_pool_.initialized() ? (live_usable + slot_pool_.pool_bytes()) : live_usable;
    MtpSlotPoolSpec spec = make_pool_spec(slot0_ctx, usable, clamped_slots);
    spec.min_slots = clamped_slots;
    if (spec.slot0_ctx_tokens < math::align_up(std::max(slot0_ctx, 16), spec.kv_page_tokens)) {
        perf::state().note("mtp_ctx_vram_clamped",
                           "qwen35::mtp: clamped MTP KV ring to available VRAM headroom");
    }
    if (slot_pool_.initialized() && max_ctx_tokens_ == spec.slot0_ctx_tokens &&
        slot_pool_.spec().extra_slot_ctx_tokens == spec.extra_slot_ctx_tokens &&
        slot_pool_.slot_count() == clamped_slots) {
        return;
    }

    batch_staging_.drain_in_flight();
    draft_graphs_.clear(stream);

    slot_pool_.init(spec, clamped_slots, usable, stream);
    max_ctx_tokens_ = spec.slot0_ctx_tokens;

    allocate_scratch();
    ckpt_h_pos_ = -1;
    ckpt_pos_base_ = 0;
    has_checkpoint_ = false;
    ckpt_ctx_meta_.clear();
}

void MtpDrafter::ensure_allocated(int ctx_tokens) {
    allocate_kv_pool(ctx_tokens, std::max(1, slot_pool_.slot_count()), rt_.stream());
}

void MtpDrafter::reset(Stream stream) {
    slot0_window().reset();
    slot0_pending_h_pos() = -1;
    if (slot_pool_.initialized() && stream != nullptr) {
        slot_pool_.zero_slot_kv(0, stream);
    }
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

void MtpDrafter::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    if (slot0_pending_h() != nullptr) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_h_, slot0_pending_h(), row_bytes,
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    }
    ckpt_h_pos_ = slot0_pending_h_pos();
    ckpt_pos_base_ = slot0_window().pos_base;
    const auto encoded = slot0_window().encode_meta(ckpt_h_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "qwen35::mtp::restore_checkpoint: no saved checkpoint");
    if (slot0_pending_h() != nullptr) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(slot0_pending_h(), dev_ckpt_h_, row_bytes,
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    }
    slot0_pending_h_pos() = ckpt_h_pos_;
    slot0_window().pos_base = ckpt_pos_base_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(__nv_bfloat16);
    std::vector<ConstDeviceSpan> spans;
    spans.push_back(ConstDeviceSpan{dev_ckpt_h_, row_bytes, 0, 1});
    slot_pool_.append_slot0_checkpoint_spans(spans);
    return spans;
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    return MtpSlotPool::to_write_spans(checkpoint_read_spans());
}

std::span<const int32_t> MtpDrafter::context_tokens() const noexcept { return ckpt_ctx_meta_; }

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return slot0_window().can_adopt_meta(ctx_tokens);
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    int pos = -1;
    int base = 0;
    if (!slot0_window().decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_h_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_h_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

HybridMtpDrafter::HybridMtpDrafter(Qwen35Runtime& rt, const draft::Settings& settings,
                                   int max_ctx_tokens, draft::Kind kind)
    : SuffixHybridMixin("seppia.qwen35.hybrid_mtp.v1", settings, max_ctx_tokens,
                        rt.config().ple_image_token_id > 0 ? rt.config().ple_image_token_id
                                                           : k_image_placeholder_token_id,
                        rt, settings, max_ctx_tokens),
      kind_(kind),
      suffix_max_tokens_(settings.max_tokens_explicit
                             ? std::min(inner_.max_tokens(), draft::k_suffix_max_tokens)
                             : draft::k_suffix_max_tokens) {}

draft::Proposal HybridMtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                          uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{
        draft::sanitize_token_id(anchor_token, placeholder_id_)};
    solo_suffix().append(token_pos, anchor_arr);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_pending_kv(anchor_token, token_pos - 1, stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal HybridMtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                          const int32_t* verified_tokens_dev,
                                          const uint16_t* verified_taps_bf16_dev,
                                          int first_verified_pos, float temperature, uint64_t seed,
                                          Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(),
                 "qwen35::hybrid_mtp::advance: verified_tokens is empty");
    solo_suffix().append(first_verified_pos, verified_tokens);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_verified_kv(verified_tokens, verified_taps_bf16_dev, first_verified_pos - 1,
                                  stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                          first_verified_pos, temperature, seed, stream);
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen35Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid) {
        return std::make_unique<HybridMtpDrafter>(rt, settings, max_ctx_tokens, kind);
    }
    return std::make_unique<MtpDrafter>(rt, settings, max_ctx_tokens);
}

}  // namespace seppia::models::qwen35
