#include "models/qwen35/mtp.h"
#include "models/qwen35/prompt.h"

#include "core/bump.h"
#include "cuda/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "weights/weight_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align_bytes = weights::k_align_bytes;
constexpr int k_mtp_suffix_t1_min_len = 8;

int resolve_mtp_steps(const draft::Settings& settings) noexcept {
    const int base = (settings.max_tokens_explicit || settings.max_tokens > 0)
                         ? settings.max_tokens
                         : k_default_mtp_steps;
    return std::clamp(base, 1, k_max_mtp_steps);
}

}  // namespace

MtpBackend::MtpBackend(Model& rt, const draft::Settings& settings)
    : rt_(rt),
      kv_fmt_(rt.runtime_config().facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      max_steps_(resolve_mtp_steps(settings)),
      graphs_enabled_(rt.runtime_config().use_cuda_graphs) {
    weights_ = load_mtp_weights(rt_.runtime_config(), rt_.config(), rt_.stream());
    uint64_t fp = math::fnv1a64("seppia.qwen35.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    sampling_stage_done_ = cuda::Event::create();
    allocate_fixed_buffers();
}

MtpBackend::~MtpBackend() noexcept {
    if (sampling_stage_in_flight_ && sampling_stage_done_) {
        cuda::drain_teardown(sampling_stage_done_);
        sampling_stage_in_flight_ = false;
    }
}

int32_t MtpBackend::image_token_id() const noexcept {
    return rt_.config().ple_image_token_id > 0 ? rt_.config().ple_image_token_id
                                               : k_image_placeholder_token_id;
}

spec::MtpConfig MtpBackend::config() const noexcept {
    return spec::MtpConfig{
        .hidden_row_elems = rt_.config().hidden,
        .max_steps = max_steps_,
        .kv_chunk_tokens = k_mtp_kv_chunk,
        .max_decode_m = k_max_decode_m,
        .sanitize_placeholder_id = image_token_id(),
        .vocab_size = rt_.config().vocab_size,
        .zero_kv_on_reset = true,
        .embed_on_host = rt_.weights().embed_on_host,
        .graphs_enabled = graphs_enabled_,
        .has_taps = true,
        .default_confidence = 0.75f,
        .display_name = "Qwen3.5 MTP drafter",
        .family_tag = "qwen35::mtp",
        .fingerprint_hash = fingerprint_hash_,
        .requested_tap_layers = {},
    };
}

MtpSlotPoolSpec MtpBackend::make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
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

void MtpBackend::allocate_fixed_buffers() {
    const int hidden = rt_.config().hidden;
    const int draft_cap = std::max(k_max_mtp_steps, draft::k_suffix_max_tokens);
    Bump b = Bump::measure();
    const std::size_t o_h_cur = weights::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_emb = weights::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_draft_tok =
        weights::bump_offset(b, static_cast<std::size_t>(draft_cap) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = weights::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = weights::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_sampling = weights::bump_offset(b, sizeof(MtpSoloSamplingStage));

    fixed_arena_.resize(b.used_bytes(k_align_bytes), rt_.stream());
    dev_h_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_h_cur));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_sampling_stage_ = reinterpret_cast<MtpSoloSamplingStage*>(fixed_arena_.at(o_sampling));

    const std::size_t stage_bytes = math::align_up(sizeof(MtpSoloSamplingStage), k_align_bytes);
    auto pinned = cuda::try_pin(stage_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen35::mtp: sampling stage fell back to pageable");
    }
    sampling_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
    std::memset(sampling_pinned_.data(), 0, stage_bytes);
    host_sampling_stage_ = reinterpret_cast<MtpSoloSamplingStage*>(sampling_pinned_.data());
}

void MtpBackend::allocate_scratch(const MtpSlotPool& pool) {
    const int hidden = rt_.config().hidden;
    const int vocab = rt_.config().vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_step(m_greedy, 1, 0, nullptr, nullptr, {nullptr, 1, hidden}, nullptr, nullptr, nullptr,
              vocab, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_step(m_stoch, 1, 0, nullptr, nullptr, {nullptr, 1, hidden}, nullptr, nullptr, nullptr,
              vocab, true);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int slots_n = std::max(1, pool.slot_count());
    const int max_exec = bucket_mtp_batch_slots(std::min(slots_n, k_mtp_max_batch_slots));
    const kernels::SlotInput dummy_slot{};
    for (int exec_m : k_mtp_batch_slot_buckets) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            auto sc = m_b.scope();
            auto first_h = m_b.alloc<nn::TapScalar>(exec_m, hidden);
            emit_step(m_b, exec_m, 0, nullptr, nullptr, first_h, nullptr, &dummy_slot, nullptr,
                      vocab, stoch);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slots_n > 1) {
        const int obs_slots = std::min(slots_n, k_mtp_max_batch_slots);
        for (int obs_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {
            nn::Ctx m_obs = nn::Ctx::measure();
            auto sc = m_obs.scope();
            auto h_in = m_obs.alloc<nn::TapScalar>(obs_m, hidden);
            emit_kv_only_slots(m_obs, obs_m, obs_slots, nullptr, h_in, nullptr, nullptr);
            bytes = std::max(bytes, m_obs.total_bytes());
        }
    }
    for (int kv_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only_slot(m_kv, 0, kv_m, nullptr, {}, {nullptr, kv_m, hidden}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes, rt_.stream());
}

void MtpBackend::on_pool_rebuilt(const MtpSlotPool& pool) {
    pool_ = &pool;
    max_ctx_tokens_ = pool.spec().slot0_ctx_tokens;
    allocate_scratch(pool);
}

void MtpBackend::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void MtpBackend::on_reset() noexcept {
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

spec::MtpOps MtpBackend::make_ops() noexcept {
    spec::MtpOps ops{};
    ops.self = this;
    ops.config = [](const void* p) noexcept {
        return static_cast<const MtpBackend*>(p)->config();
    };
    ops.make_pool_spec = [](const void* p, int ctx, std::size_t usable, int target_slots) {
        return static_cast<const MtpBackend*>(p)->make_pool_spec(ctx, usable, target_slots);
    };
    ops.vram_floor_bytes = [](const void* p) noexcept {
        return static_cast<const MtpBackend*>(p)->rt().runtime_config().vram_floor_bytes;
    };
    ops.slot_rope_deltas = [](const void* p) noexcept {
        return static_cast<const MtpBackend*>(p)->rt().rope_pos_delta();
    };
    ops.on_pool_rebuilt = [](void* p, const MtpSlotPool& pool) {
        static_cast<MtpBackend*>(p)->on_pool_rebuilt(pool);
    };
    ops.observe_tokens_hook = [](void* p, std::span<const int32_t> tokens) noexcept {
        static_cast<MtpBackend*>(p)->observe_tokens(tokens);
    };
    ops.can_batch_observe = [](const void*) noexcept { return true; };
    ops.graph_flags_for = [](void* p, int, bool, int, int& out_draft_vocab,
                             uint8_t& out_extra_bucket) -> uint64_t {
        out_draft_vocab = static_cast<const MtpBackend*>(p)->active_draft_vocab();
        out_extra_bucket = 0;
        return 0;
    };
    ops.emit_kv_only_slot = [](void* p, nn::Ctx& c, int32_t slot_id, int tokens,
                               const int32_t* tok_dev, std::span<const int32_t> host_tokens,
                               nn::Tensor<const nn::TapScalar> h_in, int cell0, int rope_pos0,
                               const int64_t* pos_dev) {
        static_cast<const MtpBackend*>(p)->emit_kv_only_slot(c, slot_id, tokens, tok_dev,
                                                             host_tokens, h_in, cell0, rope_pos0,
                                                             pos_dev);
    };
    ops.emit_kv_only_slots = [](void* p, nn::Ctx& c, int total_rows, int bucket_slots,
                                const int32_t* tok_dev, nn::Tensor<const nn::TapScalar> h_in,
                                const kernels::SlotInput* slots_dev,
                                const int64_t* rope_off_dev) {
        static_cast<const MtpBackend*>(p)->emit_kv_only_slots(c, total_rows, bucket_slots, tok_dev,
                                                              h_in, slots_dev, rope_off_dev);
    };
    ops.emit_step = [](void* p, nn::Ctx& c, int exec_slots, int step_idx, const int32_t* tok_dev,
                       const nn::TapScalar* host_embed_dev, nn::Tensor<const nn::TapScalar> h_in,
                       const int64_t* solo_pos_dev, const kernels::SlotInput* slots_dev,
                       const int64_t* rope_off_dev, int draft_vocab, bool stochastic, uint64_t) {
        static_cast<const MtpBackend*>(p)->emit_step(c, exec_slots, step_idx, tok_dev,
                                                     host_embed_dev, h_in, solo_pos_dev, slots_dev,
                                                     rope_off_dev, draft_vocab, stochastic);
    };
    ops.scratch_ctx = [](void* p, Stream s) {
        return static_cast<MtpBackend*>(p)->scratch_ctx(s);
    };
    ops.stage_host_embed = [](void* p, nn::Ctx& c, std::span<const int32_t> toks,
                              nn::TapScalar* dst_dev) {
        static_cast<const MtpBackend*>(p)->stage_host_embed(c, toks, dst_dev);
    };
    ops.dev_draft_tokens = [](void* p) noexcept {
        return static_cast<MtpBackend*>(p)->dev_draft_tokens();
    };
    ops.dev_h_cur = [](void* p) noexcept { return static_cast<MtpBackend*>(p)->dev_h_cur(); };
    ops.dev_embed_stage = [](void* p) noexcept {
        return static_cast<MtpBackend*>(p)->dev_embed_stage();
    };
    ops.stable_taps_ptr = [](const void* p) noexcept -> const void* {
        return static_cast<const MtpBackend*>(p)->rt().final_hidden_dev();
    };
    ops.make_proposal = [](const void* p, int count, bool stochastic, int draft_vocab) noexcept {
        return static_cast<const MtpBackend*>(p)->make_proposal(count, stochastic, draft_vocab);
    };
    ops.stage_solo_sampling = [](void* p, float temperature, uint64_t seed, int, Stream s) {
        static_cast<MtpBackend*>(p)->stage_solo_sampling(temperature, seed, s);
    };
    ops.set_sampling = [](void* p, int32_t top_k, float top_p) noexcept {
        static_cast<MtpBackend*>(p)->set_sampling(top_k, top_p);
    };
    ops.extra_workspace_bytes = [](const void* p) noexcept {
        return static_cast<const MtpBackend*>(p)->extra_workspace_bytes();
    };
    ops.on_reset = [](void* p, Stream) noexcept { static_cast<MtpBackend*>(p)->on_reset(); };
    ops.destroy_self = [](void* p) noexcept { delete static_cast<MtpBackend*>(p); };
    return ops;
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    const int eff_ctx = std::max({16, max_ctx_tokens, rt.max_ctx_tokens()});
    auto backend = std::make_unique<MtpBackend>(rt, settings);
    MtpBackend* raw = backend.get();
    spec::MtpOps ops = raw->make_ops();
    const auto destroy_fn = ops.destroy_self;
    ops.destroy_self = nullptr;

    if (kind == draft::Kind::hybrid) {
        const int steps = resolve_mtp_steps(settings);
        const int32_t placeholder_id = rt.config().ple_image_token_id > 0
                                           ? rt.config().ple_image_token_id
                                           : k_image_placeholder_token_id;
        const spec::HybridConfig hcfg{
            .allow_stochastic_suffix = true,
            .min_t1_suffix_len = k_mtp_suffix_t1_min_len,
            .suffix_max_tokens = settings.max_tokens_explicit
                                     ? std::min(steps, draft::k_suffix_max_tokens)
                                     : draft::k_suffix_max_tokens,
            .kind = kind,
        };
        auto hybrid = std::make_unique<spec::SuffixHybridDrafter<spec::MtpHost>>(
            "Qwen3.5 MTP + Suffix drafter", "seppia.qwen35.hybrid_mtp.v1", hcfg, settings, eff_ctx,
            placeholder_id, ops, eff_ctx, rt.stream());
        hybrid->inner().ops().destroy_self = destroy_fn;
        backend.release();
        raw->bind_host(&hybrid->inner());
        return hybrid;
    }

    auto host = std::make_unique<spec::MtpHost>(ops, eff_ctx, rt.stream());
    host->ops().destroy_self = destroy_fn;
    backend.release();
    raw->bind_host(host.get());
    return host;
}

}  // namespace seppia::models::qwen35
