#include "models/qwen4/mtp.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align = 256;

struct ArenaPack {
    std::size_t total_bytes = 0;

    std::size_t add(std::size_t bytes, std::size_t align = k_align) noexcept {
        total_bytes = math::align_up(total_bytes, align);
        const std::size_t off = total_bytes;
        total_bytes += bytes;
        return off;
    }

    std::size_t finish() const noexcept { return math::align_up(total_bytes, k_align); }
};

int resolve_mtp_steps(const draft::Settings& settings) {
    const int base = (settings.max_tokens > 0 && settings.max_tokens < k_max_mtp_steps)
                         ? settings.max_tokens
                         : k_default_mtp_steps;
    const int env_steps = env::integer_or("SEPPIA_MTP_STEPS", base);
    return std::clamp(env_steps, 1, k_max_mtp_steps);
}

}  // namespace

MtpDrafter::MtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.cfg_.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      max_steps_(resolve_mtp_steps(settings)),
      graphs_enabled_(rt.graphs_enabled_) {
    weights_ = load_mtp_weights(rt_.cfg_, rt_.model_, rt_.stream_.get());
    uint64_t fp = math::fnv1a64("seppia.qwen4.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    allocate_fixed_buffers();
    if (max_ctx_tokens >= 16 && rt_.state_->max_ctx > 0) {
        ensure_allocated(max_ctx_tokens);
    }
}

MtpDrafter::~MtpDrafter() noexcept { draft_graphs_.clear(); }

void MtpDrafter::allocate_fixed_buffers() {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int vocab = rt_.model_.vocab_size;

    ArenaPack b;
    const std::size_t o_hc_cur = b.add(static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16));
    const std::size_t o_pending = b.add(static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16));
    const std::size_t o_ckpt = b.add(static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16));
    const std::size_t o_emb = b.add(static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    const std::size_t o_tok = b.add(static_cast<std::size_t>(k_mtp_kv_chunk) * sizeof(int32_t));
    const std::size_t o_draft_tok =
        b.add(static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t o_override_tok =
        b.add(static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
    const std::size_t o_pos =
        b.add(static_cast<std::size_t>(k_max_mtp_steps) * 2 * sizeof(int64_t));
    const std::size_t o_logits =
        b.add(static_cast<std::size_t>(max_steps_) * static_cast<std::size_t>(vocab) *
              sizeof(float));

    fixed_arena_.resize(b.finish());
    dev_hc_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_hc_cur));
    dev_pending_hc_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_pending));
    dev_ckpt_hc_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_ckpt));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_tok_in_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_tok));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_override_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_override_tok));
    dev_pos_steps_ = reinterpret_cast<int64_t*>(fixed_arena_.at(o_pos));
    dev_draft_logits_ = reinterpret_cast<float*>(fixed_arena_.at(o_logits));

    constexpr std::size_t k_io_bytes = 4096;
    auto pinned = cuda::try_pin(k_io_bytes);
    io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_bytes);
    std::byte* p = io_pinned_.data();
    host_tok_stage_ = reinterpret_cast<int32_t*>(p);
    host_pos_stage_ = reinterpret_cast<int64_t*>(p + 1024);
    host_override_stage_ = reinterpret_cast<int32_t*>(p + 1536);
    host_step_tok_ = reinterpret_cast<int32_t*>(p + 1792);
}

void MtpDrafter::allocate_scratch() {
    kernels::head::SamplerRng dummy_rng{0ULL, 0ULL};
    nn::Ctx m_step = nn::Ctx::measure();
    emit_draft_step(m_step, 0, nullptr, nullptr, nullptr, false, 0.0f, dummy_rng);

    nn::Ctx m_kv = nn::Ctx::measure();
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    emit_kv_only(m_kv, k_mtp_kv_chunk, nullptr, {}, {nullptr, k_mtp_kv_chunk, hc_dim}, 0, 0);

    const std::size_t bytes =
        std::max({m_step.total_bytes(), m_kv.total_bytes(), std::size_t{4096}});
    scratch_arena_.resize(bytes);
}

void MtpDrafter::ensure_allocated(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4::MtpDrafter: ctx_tokens must be >= 16");
    if (max_ctx_ == ctx_tokens && kv_k_ != nullptr && kv_v_ != nullptr) return;

    draft_graphs_.clear();
    max_ctx_ = ctx_tokens;
    kv_k_bytes_ = kv::k_bytes(kv_fmt_, max_ctx_, rt_.model_);
    kv_v_bytes_ = kv::v_bytes(kv_fmt_, max_ctx_, rt_.model_);

    ArenaPack b;
    const std::size_t o_k = b.add(kv_k_bytes_);
    const std::size_t o_v = b.add(kv_v_bytes_);
    kv_arena_.resize(b.finish());
    kv_k_ = kv_arena_.at(o_k);
    kv_v_ = kv_arena_.at(o_v);

    allocate_scratch();
    pending_hc_pos_ = -1;
    ckpt_hc_pos_ = -1;
    has_checkpoint_ = false;
    ckpt_ctx_meta_.clear();
}

void MtpDrafter::resize_ctx(int fitted_ctx_tokens) { ensure_allocated(fitted_ctx_tokens); }

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = dev_draft_tokens_;
    p.logits_dev = dev_draft_logits_;
    p.logits_stride_elems = rt_.model_.vocab_size;
    p.max_tokens = max_steps_;
    p.host_count = max_steps_;
    return p;
}

void MtpDrafter::reset(Stream) { pending_hc_pos_ = -1; }

void MtpDrafter::stage_single_host_embed(int32_t token, Stream stream) {
    const int32_t safe = draft::sanitize_token_id(token);
    SEPPIA_CHECK(safe >= 0 && safe < rt_.model_.vocab_size, "qwen4::mtp: token id out of range");
    const std::size_t rb = static_cast<std::size_t>(rt_.model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(rt_.weights_->embed.data);
    CUDA_CHECK(cudaMemcpyAsync(dev_embed_stage_, base + static_cast<std::size_t>(safe) * rb, rb,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

void MtpDrafter::emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                                 std::span<const int32_t> host_tokens,
                                 const __nv_bfloat16* host_emb_dev,
                                 nn::Tensor<const __nv_bfloat16> hc_in,
                                 nn::Tensor<__nv_bfloat16> hc_out) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> emb_out{};
    if (host_emb_dev != nullptr) {
        emb_out = {const_cast<__nv_bfloat16*>(host_emb_dev), tokens, hidden};
    } else if (rt_.weights_->embed_on_host) {
        nn::Embedding emb{};
        emb.table = rt_.weights_->embed;
        emb.paths = &rt_.cfg_.profile.precision.paths;
        emb_out = emb.forward_host(c, host_tokens);
    } else {
        nn::Embedding emb{};
        emb.table = rt_.weights_->embed;
        emb.paths = &rt_.cfg_.profile.precision.paths;
        emb_out = emb(c, tok_dev, tokens);
    }

    auto e_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto h_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(emb_out.data, weights_->enorm, tokens, hidden,
                                rt_.model_.rms_norm_eps, e_norm.data, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_in.data, weights_->hnorm, h_norm.data, tokens,
                                          hc_count, hidden, rt_.model_.rms_norm_eps, c.stream);
    }

    if (weights_->has_fused_eh()) {
        auto concat = c.alloc<__nv_bfloat16>(tokens * hc_count, 2 * hidden);
        if (!c.is_measuring()) {
            kernels_q4::mtp_concat_eh_bf16(e_norm.data, h_norm.data, concat.data, tokens, hidden,
                                           hc_count, c.stream);
        }
        rt_.run_linear_bf16(c, weights_->eh_proj, concat, {hc_out.data, tokens * hc_count, hidden});
    } else {
        auto e_proj = rt_.run_linear_bf16(c, weights_->fc_embedding, e_norm);
        auto h_proj =
            rt_.run_linear_bf16(c, weights_->fc_hidden, {h_norm.data, tokens * hc_count, hidden});
        if (!c.is_measuring()) {
            kernels_q4::mtp_add_broadcast_bf16(h_proj.data, e_proj.data, hc_out.data, tokens,
                                               hidden, hc_count, c.stream);
        }
    }
}

void MtpDrafter::emit_kv_only(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens,
                              nn::Tensor<const __nv_bfloat16> hc_in, int pos0,
                              int rope_pos0) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const LayerWeights& lw = weights_->layer;

    auto sc = c.scope();
    auto hc_state = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    emit_input_proj(c, tokens, tok_dev, host_tokens, nullptr, hc_in, hc_state);

    bool x_q8 = false;
    auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, nullptr, false, false, nullptr, 0, -1, x_q8);

    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (lw.qsa.qkv.data != nullptr) {
        const int qg_dim = rt_.model_.q_heads * head_dim * 2;
        const int kv_dim = kv_heads * head_dim;
        auto qkv = rt_.run_linear_bf16(c, lw.qsa.qkv, x);
        auto qg_unused = c.alloc<__nv_bfloat16>(tokens, qg_dim);
        k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        if (!c.is_measuring()) {
            kernels_q4::split_qkv_bf16(qkv.data, qg_unused.data, k.data, v.data, tokens, qg_dim,
                                       kv_dim, kv_dim, c.stream);
        }
    } else {
        k = rt_.run_linear_bf16(c, lw.qsa.k, x);
        v = rt_.run_linear_bf16(c, lw.qsa.v, x);
    }

    if (!c.is_measuring()) {
        kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                rt_.model_.rms_norm_eps, k.data, c.stream);

        kernels::rope::Args ra{};
        ra.q = k.data;
        ra.k = nullptr;
        ra.tokens = tokens;
        ra.q_heads = kv_heads;
        ra.kv_heads = 0;
        ra.pos_offset = rope_pos0;
        ra.positions = nullptr;
        ra.pos_stride = 0;
        ra.params.theta = rt_.model_.rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        kernels::rope::apply_neox(ra, c.stream);

        kernels::attn::GqaPackKv pk{};
        pk.format = kv_fmt_;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos0;
        pk.pos_dev = nullptr;
        pk.k_cache = kv_k_;
        pk.v_cache = kv_v_;
        pk.shape = kernels::attn::GqaShape{
            .q_heads = rt_.model_.q_heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
        };
        kernels::attn::gqa_pack_kv(pk, c.stream);
    }
}

void MtpDrafter::emit_draft_step(nn::Ctx& c, int step_idx, const int32_t* tok_dev,
                                 const __nv_bfloat16* host_emb_dev, const int64_t* pos_dev,
                                 bool stochastic, float temperature,
                                 kernels::head::SamplerRng& rng) const {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int q_heads = rt_.model_.q_heads;
    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int rotary_dim = rt_.model_.effective_rotary_dim();
    const int vocab = rt_.model_.vocab_size;
    const LayerWeights& lw = weights_->layer;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> hc_state{dev_hc_cur_, 1, hc_dim};
    emit_input_proj(c, 1, tok_dev, {}, host_emb_dev, hc_state, hc_state);

    auto hc_norm = c.alloc<__nv_bfloat16>(1, hc_dim);
    {
        auto asc = c.scope();
        auto inj_attn = c.alloc<float>(1, hc_count);
        bool x_q8 = false;
        auto x = rt_.run_hc_mix(c, lw.hc_attn, hc_state, {}, inj_attn.data, false, false, nullptr, 0, -1, x_q8);

        const int qg_dim = q_heads * head_dim * 2;
        const int kv_dim = kv_heads * head_dim;
        nn::Tensor<__nv_bfloat16> qg{};
        nn::Tensor<__nv_bfloat16> k{};
        nn::Tensor<__nv_bfloat16> v{};
        if (lw.qsa.qkv.data != nullptr) {
            auto qkv = rt_.run_linear_bf16(c, lw.qsa.qkv, x);
            qg = {qkv.data, 1, qg_dim};
            k = {qkv.data ? (qkv.data + qg_dim) : nullptr, 1, kv_dim};
            v = {qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr, 1, kv_dim};
        } else {
            qg = rt_.run_linear_bf16(c, lw.qsa.q, x);
            k = rt_.run_linear_bf16(c, lw.qsa.k, x);
            v = rt_.run_linear_bf16(c, lw.qsa.v, x);
        }

        auto q = c.alloc<__nv_bfloat16>(1, q_heads * head_dim);
        auto attn_out = c.alloc<__nv_bfloat16>(1, q_heads * head_dim);
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(1, shape));

        if (!c.is_measuring()) {
            kernels_q4::q_extract_rmsnorm(qg.data, lw.qsa.q_norm, q.data, 1, q_heads, head_dim,
                                          rt_.model_.rms_norm_eps, c.stream);
            kernels::norm::rms_norm(k.data, lw.qsa.k_norm, kv_heads, head_dim,
                                    rt_.model_.rms_norm_eps, k.data, c.stream);

            kernels::rope::Args ra{};
            ra.q = q.data;
            ra.k = k.data;
            ra.tokens = 1;
            ra.q_heads = q_heads;
            ra.kv_heads = kv_heads;
            ra.pos_offset = 0;
            ra.positions = pos_dev + 1;
            ra.pos_stride = 0;
            ra.params.theta = rt_.model_.rope_theta;
            ra.params.head_dim = head_dim;
            ra.params.rotary_dim = rotary_dim;
            kernels::rope::apply_neox(ra, c.stream);

            kernels::attn::GqaPackKv pk{};
            pk.format = kv_fmt_;
            pk.k = k.data;
            pk.v = v.data;
            pk.tokens = 1;
            pk.pos0 = 0;
            pk.pos_dev = pos_dev;
            pk.k_cache = kv_k_;
            pk.v_cache = kv_v_;
            pk.shape = shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);

            const __nv_bfloat16* const gate_ptr = qg.data + head_dim;
            const int gate_hs = 2 * head_dim;
            const int gate_rs = q_heads * gate_hs;

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = 1;
            dec.format = kv_fmt_;
            dec.k_cache = kv_k_;
            dec.v_cache = kv_v_;
            dec.pos0 = 0;
            dec.pos_dev = pos_dev;
            dec.max_ctx_tokens = max_ctx_;
            dec.selected_blocks = nullptr;
            dec.top_blocks = 0;
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.shape = shape;
            kernels::attn::gqa_decode(dec, c.stream);
        }

        auto o_out = rt_.run_linear_bf16(c, lw.qsa.o, attn_out);
        if (!c.is_measuring()) {
            kernels_q4::hc_post_combine(hc_state.data, nullptr, o_out.data, nullptr, nullptr,
                                        inj_attn.data, lw.hc_mlp.norm, hc_norm.data, 1, hidden,
                                        hc_count, rt_.model_.rms_norm_eps, c.stream);
        }
    }

    {
        auto msc = c.scope();
        auto inj_mlp = c.alloc<float>(1, hc_count);
        bool x_mlp_q8 = false;
        auto x_mlp = rt_.run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj_mlp.data, false, true, nullptr, 0, -1, x_mlp_q8);
        bool next_hc_q8 = false;
        rt_.run_moe_and_combine(c, lw, x_mlp, x_mlp_q8, hc_state, inj_mlp.data, weights_->hc_head.norm,
                                hc_norm, false, next_hc_q8, false);
    }

    bool final_q8 = false;
    auto final_h = rt_.run_hc_mix(c, weights_->hc_head, hc_state, hc_norm, nullptr, false, false, nullptr, 0, -1, final_q8);
    float* const step_logits =
        dev_draft_logits_ + static_cast<std::size_t>(step_idx) * static_cast<std::size_t>(vocab);
    rt_.make_lm_head().forward(c, final_h, {step_logits, 1, vocab});

    if (!c.is_measuring()) {
        const kernels::head::Workspace hws{rt_.state_->head_scratch, rt_.state_->head_scratch_bytes,
                                           rt_.state_->head_counters,
                                           rt_.state_->head_counter_bytes};
        kernels::head::SamplingParams sp{};
        sp.temperature = stochastic ? temperature : 0.0f;
        nn::Sampler sampler{sp};
        if (stochastic) {
            sampler.sample(c, {step_logits, 1, vocab}, rng, dev_draft_tokens_ + step_idx, vocab,
                           hws);
        } else {
            sampler.argmax(c, {step_logits, 1, vocab}, dev_draft_tokens_ + step_idx, vocab, hws);
        }
    }
}

void MtpDrafter::emit_greedy_chain(nn::Ctx& c, int steps) const {
    kernels::head::SamplerRng dummy_rng{0ULL, 0ULL};
    for (int j = 0; j < steps; ++j) {
        const int32_t* tok_ptr = (j == 0) ? dev_tok_in_ : (dev_draft_tokens_ + (j - 1));
        const int64_t* pos_ptr = dev_pos_steps_ + static_cast<std::size_t>(j) * 2;
        emit_draft_step(c, j, tok_ptr, nullptr, pos_ptr, false, 0.0f, dummy_rng);
    }
}

void MtpDrafter::run_kv_pairs(std::span<const int32_t> tokens, const __nv_bfloat16* hc_rows_dev,
                              int cell0, Stream stream) {
    const int total = static_cast<int>(tokens.size());
    if (total <= 0) return;
    SEPPIA_CHECK(cell0 >= 0 && cell0 + total <= max_ctx_, "qwen4::mtp: KV pairs exceed max_ctx");
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const int rope_delta = static_cast<int>(rt_.state_->rope_pos_delta);
    auto s = static_cast<cudaStream_t>(stream);

    int done = 0;
    while (done < total) {
        const int n = std::min(k_mtp_kv_chunk, total - done);
        for (int i = 0; i < n; ++i) {
            host_tok_stage_[i] =
                draft::sanitize_token_id(tokens[static_cast<std::size_t>(done + i)]);
        }
        const int32_t* tok_dev = nullptr;
        if (!rt_.weights_->embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            tok_dev = dev_tok_in_;
        }
        const std::span<const int32_t> stage_span(host_tok_stage_, static_cast<std::size_t>(n));
        const __nv_bfloat16* hc_chunk =
            hc_rows_dev + static_cast<std::size_t>(done) * static_cast<std::size_t>(hc_dim);
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        emit_kv_only(c, n, tok_dev, stage_span, {hc_chunk, n, hc_dim}, cell0 + done,
                     cell0 + done + rope_delta);
        done += n;
    }
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || taps_bf16_dev == nullptr) return;
    ensure_allocated(std::max(max_ctx_, rt_.state_->max_ctx));

    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    auto s = static_cast<cudaStream_t>(stream);

    if (start_token_pos > 0 && pending_hc_pos_ == start_token_pos - 1) {
        const std::array<int32_t, 1> first_tok{tokens[0]};
        run_kv_pairs(first_tok, dev_pending_hc_, start_token_pos - 1, stream);
    }

    if (n > 1) {
        run_kv_pairs(tokens.subspan(1), hc_rows, start_token_pos, stream);
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        dev_pending_hc_,
        hc_rows + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(hc_dim), row_bytes,
        cudaMemcpyDeviceToDevice, s));
    pending_hc_pos_ = start_token_pos + n - 1;
}

draft::Proposal MtpDrafter::run_chain(int32_t anchor_token, int cell0, float temperature,
                                      uint64_t seed, Stream stream) {
    draft::Proposal empty{};
    empty.mode = draft::Mode::greedy_only;
    empty.tokens_dev = dev_draft_tokens_;
    empty.max_tokens = 0;
    empty.host_count = 0;

    if (cell0 < 0 || cell0 >= max_ctx_) return empty;
    const int steps = std::min(max_steps_, max_ctx_ - cell0);
    if (steps <= 0) return empty;

    auto s = static_cast<cudaStream_t>(stream);
    const int64_t rope_delta = rt_.state_->rope_pos_delta;
    for (int j = 0; j < steps; ++j) {
        host_pos_stage_[j * 2] = static_cast<int64_t>(cell0 + j);
        host_pos_stage_[j * 2 + 1] = static_cast<int64_t>(cell0 + j) + rope_delta;
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_pos_steps_, host_pos_stage_,
                               static_cast<std::size_t>(steps) * 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, s));

    const bool stochastic = temperature > 0.0f;
    const int32_t safe_anchor = draft::sanitize_token_id(anchor_token);
    if (!rt_.weights_->embed_on_host) {
        host_tok_stage_[0] = safe_anchor;
        CUDA_CHECK(cudaMemcpyAsync(dev_tok_in_, host_tok_stage_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
    }

    if (!stochastic && !rt_.weights_->embed_on_host && graphs_enabled_) {
        const auto replay = model::capture_or_replay(draft_graphs_, steps, s, [&] {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_greedy_chain(c, steps);
        });
        if (replay.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_greedy_chain(c, steps);
        }
    } else if (!rt_.weights_->embed_on_host) {
        kernels::head::SamplerRng rng{seed, 0ULL};
        nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
        for (int j = 0; j < steps; ++j) {
            const int32_t* tok_ptr = (j == 0) ? dev_tok_in_ : (dev_draft_tokens_ + (j - 1));
            const int64_t* pos_ptr = dev_pos_steps_ + static_cast<std::size_t>(j) * 2;
            emit_draft_step(c, j, tok_ptr, nullptr, pos_ptr, stochastic, temperature, rng);
        }
    } else {
        kernels::head::SamplerRng rng{seed, 0ULL};
        int32_t cur_tok = safe_anchor;
        for (int j = 0; j < steps; ++j) {
            stage_single_host_embed(cur_tok, stream);
            const int64_t* pos_ptr = dev_pos_steps_ + static_cast<std::size_t>(j) * 2;
            nn::Ctx c = nn::Ctx::over(scratch_arena_.data(), scratch_arena_.capacity_bytes(), s);
            emit_draft_step(c, j, nullptr, dev_embed_stage_, pos_ptr, stochastic, temperature, rng);
            if (j + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(host_step_tok_, dev_draft_tokens_ + j, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                cur_tok = *host_step_tok_;
            }
        }
    }

    draft::Proposal prop{};
    prop.mode = stochastic ? draft::Mode::distribution : draft::Mode::greedy_only;
    prop.tokens_dev = dev_draft_tokens_;
    prop.logits_dev = stochastic ? dev_draft_logits_ : nullptr;
    prop.logits_stride_elems = stochastic ? rt_.model_.vocab_size : 0;
    prop.max_tokens = steps;
    prop.host_count = steps;
    return prop;
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const int cell0 = token_pos - 1;
    if (cell0 < 0 || pending_hc_pos_ != cell0) {
        draft::Proposal empty{};
        empty.mode = draft::Mode::greedy_only;
        empty.tokens_dev = dev_draft_tokens_;
        empty.max_tokens = 0;
        empty.host_count = 0;
        return empty;
    }

    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_hc_cur_, dev_pending_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    return run_chain(anchor_token, cell0, temperature, seed, stream);
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens, const int32_t*,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr,
                 "qwen4::mtp::advance: missing verified tokens or taps");
    const int n_ver = static_cast<int>(verified_tokens.size());
    const int accepted = n_ver - 1;
    const int cell0 = first_verified_pos - 1;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);

    if (accepted > 0) {
        run_kv_pairs(verified_tokens.subspan(0, static_cast<std::size_t>(accepted)), hc_rows, cell0,
                     stream);
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        dev_hc_cur_,
        hc_rows + static_cast<std::size_t>(accepted) * static_cast<std::size_t>(hc_dim), row_bytes,
        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));

    return run_chain(verified_tokens[static_cast<std::size_t>(accepted)], cell0 + accepted,
                     temperature, seed, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    if (verified_taps_bf16_dev == nullptr) return;
    const int keep_acc = static_cast<int>(accepted_tokens.size());
    const int cell0 = first_accepted_pos - 1;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const auto* hc_rows = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);

    if (keep_acc > 0) {
        run_kv_pairs(accepted_tokens, hc_rows, cell0, stream);
    }

    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        dev_pending_hc_,
        hc_rows + static_cast<std::size_t>(keep_acc) * static_cast<std::size_t>(hc_dim), row_bytes,
        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    pending_hc_pos_ = cell0 + keep_acc;
}

void MtpDrafter::commit_pending_kv(int32_t token, int cell, Stream stream) {
    if (cell < 0 || pending_hc_pos_ != cell) return;
    const std::array<int32_t, 1> arr{token};
    run_kv_pairs(arr, dev_pending_hc_, cell, stream);
}

void MtpDrafter::commit_verified_kv(std::span<const int32_t> tokens,
                                    const uint16_t* taps_bf16_dev, int cell0, Stream stream) {
    if (tokens.empty() || taps_bf16_dev == nullptr) return;
    run_kv_pairs(tokens, reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev), cell0, stream);
}

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int n = std::min(static_cast<int>(tokens.size()), draft::k_suffix_max_tokens);
    if (n > 0) {
        std::memcpy(host_override_stage_, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_override_tokens_, host_override_stage_,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    }
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = dev_override_tokens_;
    p.max_tokens = n;
    p.host_count = n;
    return p;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_hc_, dev_pending_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    ckpt_hc_pos_ = pending_hc_pos_;
    ckpt_ctx_meta_ = {ckpt_hc_pos_};
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "qwen4::mtp::restore_checkpoint: no saved checkpoint");
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_pending_hc_, dev_ckpt_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    pending_hc_pos_ = ckpt_hc_pos_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const std::size_t row_bytes =
        static_cast<std::size_t>(hc_count * rt_.model_.hidden) * sizeof(__nv_bfloat16);
    std::vector<ConstDeviceSpan> spans;
    spans.push_back(ConstDeviceSpan{dev_ckpt_hc_, row_bytes, 0, 1});
    if (kv_k_ != nullptr && kv_k_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_k_, kv_k_bytes_, 0, 1});
    }
    if (kv_v_ != nullptr && kv_v_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_v_, kv_v_bytes_, 0, 1});
    }
    return spans;
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    const auto rd = checkpoint_read_spans();
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& sp : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(sp.ptr), sp.row_bytes, sp.stride_bytes, sp.rows});
    }
    return out;
}

std::span<const int32_t> MtpDrafter::context_tokens() const noexcept { return ckpt_ctx_meta_; }

void MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    ckpt_hc_pos_ = ctx_tokens.empty() ? -1 : ctx_tokens[0];
    ckpt_ctx_meta_.assign(ctx_tokens.begin(), ctx_tokens.end());
    has_checkpoint_ = true;
}

HybridMtpDrafter::HybridMtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings,
                                   int max_ctx_tokens)
    : mtp_(rt, settings, max_ctx_tokens),
      suffix_(std::max(max_ctx_tokens, draft::k_suffix_hist_cap)) {
    if (settings.suffix_corpus_path.has_value()) {
        suffix_.load_corpus(*settings.suffix_corpus_path);
    }
    uint64_t fp = math::fnv1a64("seppia.qwen4.hybrid_mtp.v1");
    fp = math::hash_combine(fp, mtp_.fingerprint_hash());
    fp = math::hash_combine(fp, suffix_.corpus_fingerprint());
    fingerprint_hash_ = fp;
}

void HybridMtpDrafter::reset(Stream stream) {
    mtp_.reset(stream);
    suffix_.reset();
}

void HybridMtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                   int start_token_pos, Stream stream) {
    if (!tokens.empty()) suffix_.append(start_token_pos, tokens);
    mtp_.note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
}

draft::Proposal HybridMtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                          uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{draft::sanitize_token_id(anchor_token)};
    suffix_.append(token_pos, anchor_arr);
    if (const auto match = strong_suffix_match(temperature)) {
        mtp_.commit_pending_kv(anchor_token, token_pos - 1, stream);
        return mtp_.override_proposal(
            std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
            stream);
    }
    return mtp_.propose(anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal HybridMtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                          const int32_t* verified_tokens_dev,
                                          const uint16_t* verified_taps_bf16_dev,
                                          int first_verified_pos, float temperature, uint64_t seed,
                                          Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "qwen4::hybrid_mtp::advance: verified_tokens is empty");
    suffix_.append(first_verified_pos, verified_tokens);
    if (const auto match = strong_suffix_match(temperature)) {
        mtp_.commit_verified_kv(verified_tokens, verified_taps_bf16_dev, first_verified_pos - 1,
                                stream);
        return mtp_.override_proposal(
            std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
            stream);
    }
    return mtp_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                        first_verified_pos, temperature, seed, stream);
}

void HybridMtpDrafter::finish_round(std::span<const int32_t> accepted_tokens,
                                    const int32_t* accepted_tokens_dev,
                                    const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                    Stream stream) {
    if (!accepted_tokens.empty()) suffix_.append(first_accepted_pos, accepted_tokens);
    mtp_.finish_round(accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                      first_accepted_pos, stream);
}

void HybridMtpDrafter::save_checkpoint(Stream stream) {
    mtp_.save_checkpoint(stream);
    suffix_.save_checkpoint();
}

void HybridMtpDrafter::restore_checkpoint(Stream stream) {
    mtp_.restore_checkpoint(stream);
    suffix_.restore_checkpoint();
}

std::vector<ConstDeviceSpan> HybridMtpDrafter::checkpoint_read_spans() const {
    return mtp_.checkpoint_read_spans();
}

std::vector<DeviceSpan> HybridMtpDrafter::checkpoint_write_spans() {
    return mtp_.checkpoint_write_spans();
}

std::span<const int32_t> HybridMtpDrafter::context_tokens() const noexcept {
    return mtp_.context_tokens();
}

void HybridMtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    mtp_.adopt_checkpoint(ctx_tokens, stream);
    suffix_.reset();
    suffix_.save_checkpoint();
}

std::optional<draft::SuffixMatch> HybridMtpDrafter::strong_suffix_match(
    float temperature) const noexcept {
    if (temperature > 0.0f) return std::nullopt;
    const draft::SuffixMatch m = suffix_.lookup(draft::k_suffix_max_tokens);
    const bool strong = m.from_corpus ? (m.match_len >= 8) : (m.match_len >= 7);
    if (m.count <= 0 || !strong) return std::nullopt;
    return m;
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen4Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid) {
        return std::make_unique<HybridMtpDrafter>(rt, settings, max_ctx_tokens);
    }
    return std::make_unique<MtpDrafter>(rt, settings, max_ctx_tokens);
}

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens) {
    if (drafter == nullptr) return;
    if (auto* mtp = dynamic_cast<MtpDrafter*>(drafter)) {
        mtp->resize_ctx(fitted_ctx_tokens);
    } else if (auto* hyb = dynamic_cast<HybridMtpDrafter*>(drafter)) {
        hyb->resize_ctx(fitted_ctx_tokens);
    }
}

}  // namespace seppia::models::qwen4
