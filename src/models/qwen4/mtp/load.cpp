#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "models/common/weight_helpers.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr int k_adaptive_mtp_steps = 6;
constexpr float k_default_mtp_tau = 0.65f;
constexpr int k_mtp_suffix_t1_min_len = 8;
constexpr float k_mtp_d1_t1_min_conf = 0.45f;
constexpr std::size_t k_stage_conf_off = math::align_up(sizeof(MtpStepStage), std::size_t{64});
constexpr std::size_t k_host_conf_off = 2048;

bool is_strong_suffix(const draft::SuffixMatch& m, bool stochastic) noexcept {
    return stochastic ? (m.count >= 2 && m.match_len >= k_mtp_suffix_t1_min_len) : m.is_strong();
}

float resolve_mtp_tau(const draft::Settings& settings) {
    const bool use_setting =
        settings.min_confidence_explicit || std::fabs(settings.min_confidence - 0.8f) > 1e-6f;
    const float tau =
        use_setting ? settings.min_confidence : env::floating_or("SEPPIA_MTP_TAU", k_default_mtp_tau);
    return std::clamp(tau, 0.0f, 1.0f);
}
int resolve_mtp_steps(const draft::Settings& settings, float tau) {
    const int def = (tau > 0.0f) ? k_adaptive_mtp_steps : k_default_mtp_steps;
    const bool use_setting =
        settings.max_tokens_explicit || (settings.max_tokens > 0 && settings.max_tokens < k_max_mtp_steps);
    const int base = use_setting ? settings.max_tokens : def;
    const int steps = settings.max_tokens_explicit ? base : env::integer_or("SEPPIA_MTP_STEPS", base);
    return std::clamp(steps, 1, k_max_mtp_steps);
}

int resolve_mtp_vocab_override(int vocab) {
    const int env_vocab = env::integer_or("SEPPIA_MTP_VOCAB", 0);
    if (env_vocab <= 0) return 0;
    const int lo = std::min(k_mtp_vocab_min, vocab);
    return std::clamp(env_vocab, lo, vocab);
}

}  // namespace

MtpDrafter::MtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      kv_fmt_(rt.cfg_.facts.has_fp8 ? kv::Format::fp8 : kv::Format::bf16),
      tau_(resolve_mtp_tau(settings)),
      max_steps_(resolve_mtp_steps(settings, tau_)),
      vocab_override_(resolve_mtp_vocab_override(rt.model_.vocab_size)),
      graphs_enabled_(rt.graphs_enabled_) {
    slot_states_.resize(1);
    weights_ = load_mtp_weights(rt_.cfg_, rt_.model_, rt_.stream_.get());
    uint64_t fp = math::fnv1a64("seppia.qwen4.mtp.v1");
    fp = math::hash_combine(fp, weights_->hash);
    fp = math::hash_combine(fp, static_cast<uint64_t>(max_steps_));
    fingerprint_hash_ = fp;

    tok_stage_done_ = cuda::Event::create();
    batch_h2d_done_ = cuda::Event::create();
    batch_draft_done_ = cuda::Event::create();
    allocate_fixed_buffers();
    if (max_ctx_tokens >= 16 && rt_.state_->max_ctx > 0) {
        allocate_kv_pool(max_ctx_tokens, 1, rt_.stream());
    }
}

MtpDrafter::~MtpDrafter() noexcept {
    drain_batch_in_flight(true);
    if (tok_stage_in_flight_) {
        cuda::drain_teardown(tok_stage_done_);
        tok_stage_in_flight_ = false;
    }
    draft_graphs_.clear();
}

void MtpDrafter::drain_batch_in_flight(bool teardown) noexcept {
    if (batch_h2d_in_flight_) {
        if (batch_h2d_done_) {
            if (teardown) {
                cuda::drain_teardown(batch_h2d_done_);
            } else {
                cuda::sync_stage(batch_h2d_done_);
            }
        }
        batch_h2d_in_flight_ = false;
    }
    if (batch_draft_in_flight_) {
        if (batch_draft_done_) {
            if (teardown) {
                cuda::drain_teardown(batch_draft_done_);
            } else {
                cuda::sync_stage(batch_draft_done_);
            }
        }
        batch_draft_in_flight_ = false;
    }
    batch_pending_slots_ = 0;
}

int MtpDrafter::slot_base_page(int32_t slot_id) const noexcept {
    return (slot_id <= 0) ? 0 : (slot0_pages_ + (slot_id - 1) * extra_slot_pages_);
}

void* MtpDrafter::slot_kv_k(int32_t slot_id) const noexcept {
    if (kv_k_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_k_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_k_page_stride_);
}

void* MtpDrafter::slot_kv_v(int32_t slot_id) const noexcept {
    if (kv_v_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_v_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_v_page_stride_);
}

void* MtpDrafter::slot_kv_aux(int32_t slot_id) const noexcept {
    if (kv_aux_ == nullptr) return nullptr;
    return static_cast<std::byte*>(kv_aux_) +
           static_cast<std::size_t>(slot_base_page(slot_id)) *
               static_cast<std::size_t>(kv_aux_page_stride_);
}

__nv_bfloat16* MtpDrafter::slot_pending_hc(int32_t slot_id) const noexcept {
    if (dev_slot_pending_hc_ == nullptr) return nullptr;
    return dev_slot_pending_hc_ +
           static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(hc_dim());
}

int MtpDrafter::hc_dim() const noexcept {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    return hc_count * rt_.model_.hidden;
}

int32_t MtpDrafter::image_token_id() const noexcept {
    return rt_.model_.ple_image_token_id > 0 ? rt_.model_.ple_image_token_id : 248056;
}

void MtpDrafter::allocate_fixed_buffers() {
    const int hidden = rt_.model_.hidden;
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    Bump b = Bump::measure();
    const std::size_t o_hc_cur = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hc_dim) *
               sizeof(__nv_bfloat16));
    const std::size_t o_ckpt = model::bump_offset(b, static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16));
    const std::size_t o_emb = model::bump_offset(
        b, static_cast<std::size_t>(k_mtp_max_batch_slots) * static_cast<std::size_t>(hidden) *
               sizeof(__nv_bfloat16));
    const std::size_t o_tok = model::bump_offset(b, static_cast<std::size_t>(k_mtp_kv_chunk) * sizeof(int32_t));
    const std::size_t o_draft_tok =
        model::bump_offset(b, static_cast<std::size_t>(k_max_mtp_steps) * sizeof(int32_t));
    const std::size_t o_override_tok =
        model::bump_offset(b, static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
    const std::size_t sparse_elems =
        static_cast<std::size_t>(k_max_mtp_steps) * static_cast<std::size_t>(k_mtp_sparse_k);
    const std::size_t o_sparse_ids = model::bump_offset(b, sparse_elems * sizeof(int32_t));
    const std::size_t o_sparse_probs = model::bump_offset(b, sparse_elems * sizeof(float));
    const std::size_t o_stage = model::bump_offset(b, k_stage_conf_off + 128);
    const std::size_t o_batch_params = model::bump_offset(b, sizeof(MtpBatchParams));
    const std::size_t o_batch_step_toks =
        model::bump_offset(b, static_cast<std::size_t>(k_mtp_max_batch_slots) * sizeof(int32_t));

    fixed_arena_.resize(b.used_bytes(k_align_bytes));
    dev_hc_cur_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_hc_cur));
    dev_ckpt_hc_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_ckpt));
    dev_embed_stage_ = reinterpret_cast<__nv_bfloat16*>(fixed_arena_.at(o_emb));
    dev_tok_in_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_tok));
    dev_draft_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_draft_tok));
    dev_override_tokens_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_override_tok));
    dev_sparse_ids_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_sparse_ids));
    dev_sparse_probs_ = reinterpret_cast<float*>(fixed_arena_.at(o_sparse_probs));
    dev_step_stage_ = reinterpret_cast<MtpStepStage*>(fixed_arena_.at(o_stage));
    batch_params_dev_ = reinterpret_cast<MtpBatchParams*>(fixed_arena_.at(o_batch_params));
    dev_batch_step_toks_ = reinterpret_cast<int32_t*>(fixed_arena_.at(o_batch_step_toks));

    constexpr std::size_t k_io_bytes = 5120;
    constexpr std::size_t k_sparse_ids_off = 2560;
    constexpr std::size_t k_sparse_probs_off = 3584;
    static_assert(k_sparse_ids_off + static_cast<std::size_t>(k_max_mtp_steps) * k_mtp_sparse_k *
                                         sizeof(int32_t) <=
                  k_sparse_probs_off);
    static_assert(k_sparse_probs_off + static_cast<std::size_t>(k_max_mtp_steps) * k_mtp_sparse_k *
                                           sizeof(float) <=
                  k_io_bytes);
    auto pinned = cuda::try_pin(k_io_bytes);
    if (!pinned) {
        perf::state().note("unpinned_host", "qwen4::mtp: IO staging buffer fell back to pageable");
    }
    io_pinned_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_bytes);
    std::byte* p = io_pinned_.data();
    host_tok_stage_ = reinterpret_cast<int32_t*>(p);
    host_step_stage_ = reinterpret_cast<MtpStepStage*>(p + 1024);
    host_override_stage_ = reinterpret_cast<int32_t*>(p + 1536);
    host_step_tok_ = reinterpret_cast<int32_t*>(p + 1792);
    host_sparse_ids_stage_ = reinterpret_cast<int32_t*>(p + k_sparse_ids_off);
    host_sparse_probs_stage_ = reinterpret_cast<float*>(p + k_sparse_probs_off);

    auto bpinned = cuda::try_pin(sizeof(MtpBatchParams));
    if (!bpinned) {
        perf::state().note("unpinned_host",
                           "qwen4::mtp: batch params buffer fell back to pageable");
    }
    batch_params_pinned_ =
        bpinned ? std::move(*bpinned) : cuda::PinnedHost::unpinned(sizeof(MtpBatchParams));
}

void MtpDrafter::allocate_scratch() {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const int vocab = rt_.model_.vocab_size;

    nn::Ctx m_greedy = nn::Ctx::measure();
    emit_step(m_greedy, 1, 0, nullptr, nullptr, {nullptr, 1, hc_dim}, nullptr, nullptr, nullptr,
              vocab, false);

    nn::Ctx m_stoch = nn::Ctx::measure();
    emit_step(m_stoch, 1, 0, nullptr, nullptr, {nullptr, 1, hc_dim}, nullptr, nullptr, nullptr,
              vocab, true);

    std::size_t bytes =
        std::max({m_greedy.total_bytes(), m_stoch.total_bytes(), std::size_t{4096}});
    const int max_exec = bucket_mtp_batch_slots(std::min(slot_count_, k_mtp_max_batch_slots));
    for (int exec_m : {1, 2, 4, 8, 12, 16}) {
        if (exec_m > max_exec) continue;
        for (bool stoch : {false, true}) {
            nn::Ctx m_b = nn::Ctx::measure();
            emit_batch_propose(m_b, exec_m, 1, vocab, stoch);
            bytes = std::max(bytes, m_b.total_bytes());
        }
    }
    if (slot_count_ > 1) {
        const int obs_slots = std::min(slot_count_, k_mtp_max_batch_slots);
        for (int obs_m : {8, 9, 16, 17, 32, 48, 49, 64}) {
            nn::Ctx m_obs = nn::Ctx::measure();
            auto sc = m_obs.scope();
            auto hc_in = m_obs.alloc<__nv_bfloat16>(obs_m, hc_dim);
            emit_kv_only_slots(m_obs, obs_m, obs_slots, nullptr, hc_in, nullptr, nullptr);
            bytes = std::max(bytes, m_obs.total_bytes());
        }
    }
    for (int kv_m : mtp_kv_scratch_probe_tokens(k_mtp_kv_chunk)) {
        nn::Ctx m_kv = nn::Ctx::measure();
        emit_kv_only_slot(m_kv, 0, kv_m, nullptr, {}, {nullptr, kv_m, hc_dim}, 0, 0, nullptr);
        bytes = std::max(bytes, m_kv.total_bytes());
    }
    scratch_arena_.resize(bytes);
}

void MtpDrafter::allocate_kv_pool(int slot0_ctx, int slot_count, Stream stream) {
    SEPPIA_CHECK(slot0_ctx >= 16, "qwen4::MtpDrafter: ctx_tokens must be >= 16");
    constexpr int k_mtp_extra_slot_ctx = 4096;
    const int capped_ctx =
        math::align_up(std::min(slot0_ctx, k_mtp_max_ctx_tokens), kernels::attn::k_kv_page_tokens);
    const int clamped_slots = std::clamp(slot_count, 1, k_mtp_max_neural_slots);
    const int extra_ctx = math::align_up(std::min(capped_ctx, k_mtp_extra_slot_ctx),
                                         kernels::attn::k_kv_page_tokens);
    if (max_ctx_tokens_ == capped_ctx && slot_count_ == clamped_slots &&
        slot_max_ctx_ == extra_ctx && kv_k_ != nullptr && kv_v_ != nullptr &&
        dev_slot_pending_hc_ != nullptr && dev_slot_block_tables_ != nullptr &&
        (kv_aux_bytes_ == 0 || kv_aux_ != nullptr)) {
        return;
    }

    drain_batch_in_flight(false);
    draft_graphs_.clear(stream);

    max_ctx_tokens_ = capped_ctx;
    slot_count_ = clamped_slots;
    slot_max_ctx_ = extra_ctx;

    const int kv_heads = rt_.model_.kv_heads;
    const int head_dim = rt_.model_.head_dim;
    const int page_toks = kernels::attn::k_kv_page_tokens;
    slot0_pages_ = max_ctx_tokens_ / page_toks;
    extra_slot_pages_ = slot_max_ctx_ / page_toks;
    max_pages_per_slot_ = std::max(slot0_pages_, extra_slot_pages_);
    const int total_pages = slot0_pages_ + (slot_count_ - 1) * extra_slot_pages_;

    kv_k_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_k_bytes(kv_fmt_, page_toks, kv_heads, head_dim));
    kv_v_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_v_bytes(kv_fmt_, page_toks, kv_heads, head_dim));
    kv_aux_page_stride_ = static_cast<int64_t>(
        kernels::attn::gqa_aux_bytes(kv_fmt_, page_toks, kv_heads, head_dim));

    kv_k_bytes_ = static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_k_page_stride_);
    kv_v_bytes_ = static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_v_page_stride_);
    kv_aux_bytes_ =
        static_cast<std::size_t>(slot0_pages_) * static_cast<std::size_t>(kv_aux_page_stride_);

    const std::size_t total_k_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_k_page_stride_);
    const std::size_t total_v_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_v_page_stride_);
    const std::size_t total_aux_bytes =
        static_cast<std::size_t>(total_pages) * static_cast<std::size_t>(kv_aux_page_stride_);
    const std::size_t pending_bytes = static_cast<std::size_t>(slot_count_) *
                                      static_cast<std::size_t>(hc_dim()) * sizeof(__nv_bfloat16);
    const std::size_t bt_elems =
        static_cast<std::size_t>(slot_count_) * static_cast<std::size_t>(max_pages_per_slot_);
    const std::size_t bt_bytes = bt_elems * sizeof(int32_t);

    Bump b = Bump::measure();
    const std::size_t o_k = model::bump_offset(b, total_k_bytes);
    const std::size_t o_v = model::bump_offset(b, total_v_bytes);
    const std::size_t o_aux = total_aux_bytes > 0 ? model::bump_offset(b, total_aux_bytes) : 0;
    const std::size_t o_pending = model::bump_offset(b, pending_bytes);
    const std::size_t o_bt = model::bump_offset(b, bt_bytes);

    kv_arena_.resize(b.used_bytes(k_align_bytes));
    kv_k_ = kv_arena_.at(o_k);
    kv_v_ = kv_arena_.at(o_v);
    kv_aux_ = total_aux_bytes > 0 ? kv_arena_.at(o_aux) : nullptr;
    dev_slot_pending_hc_ = reinterpret_cast<__nv_bfloat16*>(kv_arena_.at(o_pending));
    dev_pending_hc_ = dev_slot_pending_hc_;
    dev_slot_block_tables_ = reinterpret_cast<int32_t*>(kv_arena_.at(o_bt));

    CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_arena_.capacity_bytes(),
                               static_cast<cudaStream_t>(stream)));
    std::vector<int32_t> host_bt(bt_elems, -1);
    for (int s = 0; s < slot_count_; ++s) {
        const int base = slot_base_page(s);
        const int pages = (s == 0) ? slot0_pages_ : extra_slot_pages_;
        for (int p = 0; p < pages; ++p) {
            host_bt[static_cast<std::size_t>(s) * static_cast<std::size_t>(max_pages_per_slot_) +
                    static_cast<std::size_t>(p)] = base + p;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_slot_block_tables_, host_bt.data(), bt_bytes,
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    cuda::sync_setup(stream);

    slot_states_.assign(static_cast<std::size_t>(slot_count_), SlotState{});
    slot_states_[0].window.max_ctx = max_ctx_tokens_;
    slot_states_[0].window.reset();
    slot_states_[0].pending_hc_pos = -1;
    for (int s = 1; s < slot_count_; ++s) {
        slot_states_[static_cast<std::size_t>(s)].window.max_ctx = slot_max_ctx_;
        slot_states_[static_cast<std::size_t>(s)].window.reset();
        slot_states_[static_cast<std::size_t>(s)].pending_hc_pos = -1;
    }

    allocate_scratch();
    ckpt_hc_pos_ = -1;
    ckpt_pos_base_ = 0;
    has_checkpoint_ = false;
    ckpt_ctx_meta_.clear();
}

void MtpDrafter::resize_ctx(int fitted_ctx_tokens) {
    allocate_kv_pool(fitted_ctx_tokens, slot_count_, rt_.stream());
}

draft::Proposal MtpDrafter::make_proposal(int produced, bool stochastic,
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

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    return make_greedy_proposal(dev_draft_tokens_, max_steps_);
}

void MtpDrafter::reset(Stream) {
    slot0_window().reset();
    slot0_pending_hc_pos() = -1;
    obs_total_ = 0;
    obs_gt_t0_ = 0;
    obs_gt_t1_ = 0;
    obs_gt_t2_ = 0;
}

void MtpDrafter::observe_tokens(std::span<const int32_t> tokens) noexcept {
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

int MtpDrafter::active_draft_vocab() const noexcept {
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

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int n = std::min(static_cast<int>(tokens.size()), draft::k_suffix_max_tokens);
    if (n > 0) {
        std::memcpy(host_override_stage_, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(dev_override_tokens_, host_override_stage_,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    }
    return make_greedy_proposal(dev_override_tokens_, n);
}

draft::Proposal MtpDrafter::append_suffix_slots(int existing_count,
                                                std::span<const int32_t> suffix_tokens,
                                                bool stochastic, Stream stream) {
    const int start = std::clamp(existing_count, 0, k_max_mtp_steps);
    const int add = std::min(static_cast<int>(suffix_tokens.size()), k_max_mtp_steps - start);
    if (add <= 0) return make_proposal(start, stochastic, active_draft_vocab());

    auto s = static_cast<cudaStream_t>(stream);
    std::memcpy(host_override_stage_, suffix_tokens.data(),
                static_cast<std::size_t>(add) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(dev_draft_tokens_ + start, host_override_stage_,
                               static_cast<std::size_t>(add) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    if (stochastic) {
        const std::size_t elems = static_cast<std::size_t>(add) * k_mtp_sparse_k;
        for (int i = 0; i < add; ++i) {
            const std::size_t row = static_cast<std::size_t>(i) * k_mtp_sparse_k;
            host_sparse_ids_stage_[row] = suffix_tokens[static_cast<std::size_t>(i)];
            host_sparse_probs_stage_[row] = 1.0f;
            for (int k = 1; k < k_mtp_sparse_k; ++k) {
                host_sparse_ids_stage_[row + static_cast<std::size_t>(k)] = -1;
                host_sparse_probs_stage_[row + static_cast<std::size_t>(k)] = 0.0f;
            }
        }
        const std::size_t off = static_cast<std::size_t>(start) * k_mtp_sparse_k;
        CUDA_CHECK(cudaMemcpyAsync(dev_sparse_ids_ + off, host_sparse_ids_stage_,
                                   elems * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dev_sparse_probs_ + off, host_sparse_probs_stage_,
                                   elems * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    return make_proposal(start + add, stochastic, active_draft_vocab());
}

void MtpDrafter::set_sampling(int32_t top_k, float top_p) noexcept {
    sampling_top_k_ = top_k;
    sampling_top_p_ = top_p;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_hc_, dev_pending_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    ckpt_hc_pos_ = slot0_pending_hc_pos();
    ckpt_pos_base_ = slot0_window().pos_base;
    const auto encoded = slot0_window().encode_meta(ckpt_hc_pos_);
    ckpt_ctx_meta_.assign(encoded.begin(), encoded.end());
    has_checkpoint_ = true;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    SEPPIA_CHECK(has_checkpoint_, "qwen4::mtp::restore_checkpoint: no saved checkpoint");
    const int hc_count = rt_.model_.hc_count > 0 ? rt_.model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * rt_.model_.hidden;
    const std::size_t row_bytes = static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dev_pending_hc_, dev_ckpt_hc_, row_bytes, cudaMemcpyDeviceToDevice,
                               static_cast<cudaStream_t>(stream)));
    slot0_pending_hc_pos() = ckpt_hc_pos_;
    slot0_window().pos_base = ckpt_pos_base_;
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
    if (kv_aux_ != nullptr && kv_aux_bytes_ > 0) {
        spans.push_back(ConstDeviceSpan{kv_aux_, kv_aux_bytes_, 0, 1});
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

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return slot0_window().can_adopt_meta(ctx_tokens);
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream) {
    int pos = -1;
    int base = 0;
    if (!slot0_window().decode_meta(ctx_tokens, pos, base)) return false;
    ckpt_hc_pos_ = pos;
    ckpt_pos_base_ = base;
    ckpt_ctx_meta_ = {ckpt_hc_pos_, ckpt_pos_base_};
    has_checkpoint_ = true;
    return true;
}

HybridMtpDrafter::HybridMtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings,
                                   int max_ctx_tokens, draft::Kind kind)
    : SuffixHybridMixin("seppia.qwen4.hybrid_mtp.v1", settings, max_ctx_tokens,
                        rt.config().ple_image_token_id > 0 ? rt.config().ple_image_token_id : 248056,
                        rt, settings, max_ctx_tokens),
      kind_(kind),
      suffix_max_tokens_(settings.max_tokens_explicit
                             ? std::min(inner_.max_tokens(), draft::k_suffix_max_tokens)
                             : draft::k_suffix_max_tokens),
      stop_d1_enabled_(env::integer_or("SEPPIA_HYBRID_STOP_D1", 1) != 0) {}

draft::Proposal HybridMtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                          uint64_t seed, Stream stream) {
    const std::array<int32_t, 1> anchor_arr{draft::sanitize_token_id(anchor_token, placeholder_id_)};
    solo_suffix().append(token_pos, anchor_arr);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_pending_kv(anchor_token, token_pos - 1, stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    const int abs_pos0 = token_pos - 1;
    if (stop_d1_enabled_ && m.is_d1_candidate(2) && inner_.has_pending_hc(abs_pos0) &&
        inner_.in_window(abs_pos0)) {
        float conf0 = 1.0f;
        const int32_t d1 =
            inner_.propose_d1(anchor_token, token_pos, temperature, seed, &conf0, stream);
        if (d1 == m.tokens[0] && (!stochastic || conf0 >= k_mtp_d1_t1_min_conf)) {
            if (!stochastic) {
                return inner_.override_proposal(
                    std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
            }
            return inner_.append_suffix_slots(
                1, std::span<const int32_t>(m.tokens + 1, static_cast<std::size_t>(m.count - 1)),
                true, stream);
        }
        return inner_.continue_after_d1(abs_pos0, stochastic, conf0, stream);
    }
    return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal HybridMtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                          const int32_t* verified_tokens_dev,
                                          const uint16_t* verified_taps_bf16_dev,
                                          int first_verified_pos, float temperature, uint64_t seed,
                                          Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "qwen4::hybrid_mtp::advance: verified_tokens is empty");
    solo_suffix().append(first_verified_pos, verified_tokens);
    const bool stochastic = temperature > 0.0f;
    const draft::SuffixMatch m = solo_suffix().lookup(suffix_max_tokens_);
    if (is_strong_suffix(m, stochastic)) {
        inner_.commit_verified_kv(verified_tokens, verified_taps_bf16_dev, first_verified_pos - 1,
                                  stream);
        return inner_.override_proposal(
            std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)), stream);
    }
    if (stop_d1_enabled_ && m.is_d1_candidate(2)) {
        const int accepted = static_cast<int>(verified_tokens.size()) - 1;
        const int pos_anchor = first_verified_pos - 1 + accepted;
        if (inner_.in_window(pos_anchor)) {
            float conf0 = 1.0f;
            const int32_t d1 = inner_.advance_d1(verified_tokens, verified_taps_bf16_dev,
                                                 first_verified_pos, temperature, seed, &conf0,
                                                 stream);
            if (d1 == m.tokens[0] && (!stochastic || conf0 >= k_mtp_d1_t1_min_conf)) {
                if (!stochastic) {
                    return inner_.override_proposal(
                        std::span<const int32_t>(m.tokens, static_cast<std::size_t>(m.count)),
                        stream);
                }
                return inner_.append_suffix_slots(
                    1,
                    std::span<const int32_t>(m.tokens + 1, static_cast<std::size_t>(m.count - 1)),
                    true, stream);
            }
            return inner_.continue_after_d1(pos_anchor, stochastic, conf0, stream);
        }
    }
    return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                          first_verified_pos, temperature, seed, stream);
}

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen4Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    if (kind == draft::Kind::hybrid ||
        (kind == draft::Kind::mtp && env::integer_or("SEPPIA_MTP_SUFFIX", 1) != 0)) {
        return std::make_unique<HybridMtpDrafter>(rt, settings, max_ctx_tokens, kind);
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
