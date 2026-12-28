#include "models/nemochonk/mtp.h"

#include "mem/admission.h"
#include "cuda/arena.h"
#include "core/bump.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/head/topk_lm_head.h"
#include "models/common/hybrid.h"
#include "models/common/spec/mtp.h"
#include "models/common/spec/mtp_ops.h"
#include "models/common/spec/mtp_pool.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/common/weight_layout.h"
#include "models/nemochonk/kernels.h"
#include "seppia/vram.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

enum MtpGraphFlags : uint64_t {
    k_gf_sparse = 1ULL << 0,
    k_gf_q4_head = 1ULL << 1,
    k_gf_shortlist_narrow = 1ULL << 2,
    k_gf_shortlist_128k = 1ULL << 3,
    k_gf_pruned_d0 = 1ULL << 4,
    k_gf_pruned_d1 = 1ULL << 5,
};

constexpr uint8_t unpack_horizon_bucket(uint64_t flags) noexcept {
    return static_cast<uint8_t>((flags >> 8u) & 0xFu);
}

constexpr uint64_t pack_horizon_bucket(uint8_t bucket) noexcept {
    return static_cast<uint64_t>(bucket & 0xFu) << 8u;
}

kv::Format resolve_mtp_kv_format(kv::Format trunk_fmt, bool has_fp8) noexcept {
    if (kv::is_sealed(trunk_fmt)) return has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    return trunk_fmt;
}

bool can_pack_draft_q4_0(const weights::Dense& src) noexcept {
    if (src.data == nullptr || src.rows <= 0 || src.cols <= 0 || (src.cols % 32) != 0) return false;
    if (src.layout != weights::DenseLayout::row_major || src.row_map != nullptr) return false;
    return weights::dense_has_cap(src.format, weights::QuantCap::draft_q4_pack);
}

struct SoloSamplingDev {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
};
static_assert(std::is_trivially_copyable_v<SoloSamplingDev>);

struct MtpBackend {
    Model& rt;
    std::unique_ptr<MtpWeights> weights;
    const spec::MtpHost* host = nullptr;
    const MtpSlotPool* pool = nullptr;
    int max_ctx = 64;
    int max_steps = k_mtp_default_depth;
    kv::Format kv_fmt = kv::Format::fp8;
    uint64_t fingerprint_hash = 0;
    std::size_t draft_head_q4_bytes = 0;

    cuda::Arena scratch_arena;
    cuda::Arena io_arena;
    int32_t* dev_prop_tokens = nullptr;
    __nv_bfloat16* dev_h_cur = nullptr;
    float* dev_logits = nullptr;
    SoloSamplingDev* dev_solo_sampling = nullptr;

    cuda::PinnedHost solo_sampling_pinned;
    SoloSamplingDev* host_solo_sampling = nullptr;
    cuda::Event ev_sampling_done;
    bool sampling_in_flight = false;
    int32_t sampling_top_k = 0;
    float sampling_top_p = 1.0f;

    cuda::Arena draft_head_q4_arena;
    weights::Dense draft_lm_head_128k{};
    weights::Dense draft_lm_head_64k{};
    bool draft_head_q4_attempted = false;

    uint64_t shortlist_high_mask = 0;
    int shortlist_obs = 0;
    int shortlist_win_pos = 0;
    bool shortlist_escalated_128k = false;

    MtpBackend(Model& model, const draft::Settings& settings, int max_ctx_tokens)
        : rt(model),
          weights(load_mtp_weights(model, settings, model.stream())),
          max_ctx(std::max(max_ctx_tokens, 64)),
          kv_fmt(resolve_mtp_kv_format(model.kv_format(), model.facts().has_fp8)) {
        const int base_depth = weights->cfg.depth > 0 ? weights->cfg.depth : k_mtp_default_depth;
        const int req_depth =
            settings.max_tokens_explicit && settings.max_tokens > 0 ? settings.max_tokens
                                                                    : base_depth;
        max_steps = std::clamp(req_depth, 1, std::min(k_max_decode_m - 1, k_mtp_staging_max_steps));
        if (!settings.max_tokens_explicit && settings.max_verify_nodes >= 2) {
            max_steps = std::min(max_steps, settings.max_verify_nodes - 1);
        }
        uint64_t fp = math::hash_combine(weights->hash, static_cast<uint64_t>(max_steps));
        fp = math::hash_combine(fp, static_cast<uint64_t>(kv_fmt));
        fingerprint_hash = fp;

        const ModelConfig& m = rt.config();
        const Stream stream = rt.stream();
        Bump ib;
        const std::size_t ptok_off = model::bump_offset(
            ib, static_cast<std::size_t>(draft::k_suffix_max_tokens) * sizeof(int32_t));
        const std::size_t hcur_off = model::bump_offset(
            ib, static_cast<std::size_t>(k_mtp_max_batch_slots) *
                    static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
        const std::size_t log_off =
            model::bump_offset(ib, static_cast<std::size_t>(m.vocab_size) * sizeof(float));
        const std::size_t samp_off = model::bump_offset(ib, sizeof(SoloSamplingDev));
        io_arena.resize(ib.offset, stream);
        CUDA_CHECK(cudaMemsetAsync(io_arena.data(), 0, ib.offset, stream));
        auto* ibase = static_cast<std::byte*>(io_arena.data());
        dev_prop_tokens = reinterpret_cast<int32_t*>(ibase + ptok_off);
        dev_h_cur = reinterpret_cast<__nv_bfloat16*>(ibase + hcur_off);
        dev_logits = reinterpret_cast<float*>(ibase + log_off);
        dev_solo_sampling = reinterpret_cast<SoloSamplingDev*>(ibase + samp_off);

        const std::size_t hp_bytes = math::align_up(sizeof(SoloSamplingDev), model::k_align_bytes);
        auto hpin = cuda::try_pin(hp_bytes);
        if (!hpin.has_value()) {
            perf::state().note("unpinned_host",
                               "nemochonk::mtp: sampling stage fell back to pageable");
        }
        solo_sampling_pinned =
            hpin.has_value() ? std::move(*hpin) : cuda::PinnedHost::unpinned(hp_bytes);
        host_solo_sampling = reinterpret_cast<SoloSamplingDev*>(solo_sampling_pinned.data());
        *host_solo_sampling = {};
        ev_sampling_done = cuda::Event::create();
    }

    ~MtpBackend() noexcept {
        if (sampling_in_flight && ev_sampling_done) {
            cuda::drain_teardown(ev_sampling_done);
            sampling_in_flight = false;
        }
    }

    void bind_host(const spec::MtpHost* h) noexcept { host = h; }

    void observe_shortlist_tokens(std::span<const int32_t> tokens) noexcept {
        for (int32_t tok : tokens) {
            const uint64_t bit = uint64_t{1} << (shortlist_win_pos & 63);
            if (tok >= k_mtp_narrow_vocab) {
                shortlist_high_mask |= bit;
            } else {
                shortlist_high_mask &= ~bit;
            }
            shortlist_win_pos = (shortlist_win_pos + 1) & 63;
            if (shortlist_obs < 64) ++shortlist_obs;
        }
        if (shortlist_obs >= 32) {
            const int high_cnt = std::popcount(shortlist_high_mask);
            if (!shortlist_escalated_128k && high_cnt * 10 > shortlist_obs) {
                shortlist_escalated_128k = true;
            } else if (shortlist_escalated_128k && high_cnt * 20 <= shortlist_obs) {
                shortlist_escalated_128k = false;
            }
        }
    }

    const weights::Dense& ensure_draft_lm_head(Stream stream) {
        if (draft_lm_head_128k.data != nullptr) return draft_lm_head_128k;
        if (draft_head_q4_attempted) return rt.weights().lm_head;
        draft_head_q4_attempted = true;

        const weights::Dense& src_full = rt.weights().lm_head;
        if (!can_pack_draft_q4_0(src_full)) {
            if (src_full.format == weights::DenseFormat::q4_0) {
                kernels::dense::q8_1_prewarm_scratch(stream);
            }
            return src_full;
        }

        const int wide_rows =
            (src_full.rows > k_mtp_wide_vocab) ? k_mtp_wide_vocab : (src_full.rows & ~15);
        const auto sliced_src =
            (wide_rows > 0 && wide_rows < src_full.rows)
                ? weights::slice_rows(src_full, 0, wide_rows)
                : std::optional<weights::Dense>{src_full};
        const weights::Dense src = sliced_src.value_or(src_full);
        const int narrow_rows =
            (src.rows > k_mtp_narrow_vocab) ? k_mtp_narrow_vocab : (src.rows & ~15);

        const std::size_t n_blocks =
            static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols / 32);
        const std::size_t need_bytes = n_blocks * 18u;
        const std::size_t usable =
            cuda::available_vram_above_floor(-1, rt.runtime_cfg().vram_floor_bytes);
        if (usable < need_bytes) {
            perf::state().note("mtp_q4_head_oom",
                               "nemochonk::mtp: Q4_0 draft head skipped (low VRAM)");
            return src_full;
        }

        const std::size_t s8tc_bytes =
            kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q4_0, src.rows, src.cols);
        const std::size_t chunk_scratch_bytes =
            kernels::dense::q4_0_s8tc_chunk_scratch_bytes(src.rows, src.cols);
        const bool s8tc_eligible = (rt.facts().cc_major >= 8 && s8tc_bytes > 0);
        const bool use_s8tc = s8tc_eligible && (usable >= s8tc_bytes + chunk_scratch_bytes);

        weights::Dense d{};
        d.rows = src.rows;
        d.cols = src.cols;
        d.format = weights::DenseFormat::q4_0;
        try {
            if (use_s8tc) {
                draft_head_q4_arena.resize(s8tc_bytes, stream);
                kernels::dense::pack_dense_to_q4_0_s8tc_chunked(src, draft_head_q4_arena.data(),
                                                                stream);
                d.layout = weights::DenseLayout::s8tc_16x32;
                draft_head_q4_bytes = s8tc_bytes;
            } else {
                if (s8tc_eligible) {
                    perf::state().note(
                        "mtp_q4_head_row_major",
                        "nemochonk::mtp: Q4_0 draft head fell back to row_major (low VRAM)");
                }
                draft_head_q4_arena.resize(need_bytes, stream);
                kernels::dense::pack_dense_to_q4_0(src, draft_head_q4_arena.data(), stream);
                d.layout = weights::DenseLayout::row_major;
                draft_head_q4_bytes = need_bytes;
            }
        } catch (const admission::Exhausted&) {
            draft_head_q4_arena.resize(0, stream);
            draft_head_q4_bytes = 0;
            perf::state().note(
                "mtp_q4_head_oom",
                "nemochonk::mtp: Q4_0 draft head allocation exhausted VRAM; using full head");
            return src_full;
        }
        kernels::dense::q8_1_prewarm_scratch(stream);
        d.data = draft_head_q4_arena.data();
        draft_lm_head_128k = d;
        draft_lm_head_64k = (narrow_rows > 0 && narrow_rows < d.rows)
                                ? weights::slice_rows(d, 0, narrow_rows).value_or(d)
                                : d;
        return draft_lm_head_128k;
    }

    MtpSlotPoolSpec make_pool_spec(int slot0_ctx, std::size_t usable_vram_bytes,
                                   int target_slots) const noexcept {
        const int page_toks = kernels::attn::k_kv_page_tokens;
        const ModelConfig& m = rt.config();
        const KvLayerBytes kb_page = single_layer_kv_bytes(kv_fmt, page_toks, m);
        const std::size_t page_bytes =
            kb_page.k + kb_page.v + kb_page.aux +
            (weights->has_indexer ? kb_page.pool : std::size_t{0});
        const std::size_t pending_h_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
        const int target_extra =
            target_slots > 1 ? (target_slots - 1) : (k_mtp_max_batch_slots - 1);
        const MtpRingSizing ring =
            plan_mtp_ring_ctx(slot0_ctx, 64, page_toks, page_bytes, usable_vram_bytes,
                              rt.facts().vram_bytes, target_extra, pending_h_bytes,
                              sizeof(int32_t));
        const KvLayerBytes kb0 = single_layer_kv_bytes(kv_fmt, ring.slot0_ctx_tokens, m);
        const KvLayerBytes kbe = single_layer_kv_bytes(kv_fmt, ring.extra_slot_ctx_tokens, m);

        MtpSlotPoolSpec spec{};
        spec.max_slots = k_mtp_max_neural_slots;
        spec.min_slots = std::max(1, target_slots);
        spec.slot0_ctx_tokens = ring.slot0_ctx_tokens;
        spec.extra_slot_ctx_tokens = ring.extra_slot_ctx_tokens;
        spec.slot0_planes = MtpPlaneBytes{
            .k_bytes = kb0.k,
            .v_bytes = kb0.v,
            .aux_bytes = kb0.aux,
            .extra_plane_bytes = weights->has_indexer ? kb0.pool : std::size_t{0},
        };
        spec.extra_planes = MtpPlaneBytes{
            .k_bytes = kbe.k,
            .v_bytes = kbe.v,
            .aux_bytes = kbe.aux,
            .extra_plane_bytes = weights->has_indexer ? kbe.pool : std::size_t{0},
        };
        spec.pending_h_bytes = pending_h_bytes;
        spec.extra_vram_budget_bytes = ring.extra_vram_budget_bytes;
        spec.paged_kv = true;
        spec.kv_page_tokens = page_toks;
        return spec;
    }

    uint64_t select_graph_flags(int steps, bool stochastic, int max_end_cell,
                                int& out_draft_vocab, uint8_t& out_extra_bucket) {
        const bool sparse = weights->has_indexer && (max_end_cell > rt.config().indexer_budget);
        const uint8_t h_bucket = sparse ? pick_dsa_horizon_bucket(max_end_cell, max_ctx) : 0;
        out_extra_bucket = h_bucket;
        uint64_t flags = (sparse ? k_gf_sparse : uint64_t{0}) | pack_horizon_bucket(h_bucket);
        const bool greedy = !stochastic;
        const bool pruned_d0 = greedy && rt.pruned_head().ready;
        bool pruned_d1 = pruned_d0;

        if (pruned_d0) {
            flags |= k_gf_pruned_d0;
            if (pruned_d1) flags |= k_gf_pruned_d1;
            if (steps > 1) {
                flags |= shortlist_escalated_128k ? k_gf_shortlist_128k : k_gf_shortlist_narrow;
            }
            out_draft_vocab = rt.config().vocab_size;
            return flags;
        }

        const weights::Dense& draft_head = ensure_draft_lm_head(rt.stream());
        out_draft_vocab = draft_head.rows;
        if (draft_head.format == weights::DenseFormat::q4_0) flags |= k_gf_q4_head;
        if (draft_head.rows < rt.config().vocab_size) flags |= k_gf_shortlist_128k;
        if (steps > 1 && draft_lm_head_64k.data != nullptr) {
            const weights::Dense& d1 =
                shortlist_escalated_128k ? draft_lm_head_128k : draft_lm_head_64k;
            if (d1.format == weights::DenseFormat::q4_0) flags |= k_gf_q4_head;
            flags |= shortlist_escalated_128k ? k_gf_shortlist_128k : k_gf_shortlist_narrow;
        }
        return flags;
    }

    const weights::Dense* head_for_step(int step_idx, uint64_t flags,
                                        bool& out_pruned) const noexcept {
        out_pruned = (step_idx == 0) ? ((flags & k_gf_pruned_d0) != 0)
                                     : ((flags & k_gf_pruned_d1) != 0);
        if (out_pruned) return nullptr;
        if (step_idx > 0 && (flags & k_gf_shortlist_narrow) != 0 &&
            draft_lm_head_64k.data != nullptr) {
            return &draft_lm_head_64k;
        }
        if (draft_lm_head_128k.data != nullptr) return &draft_lm_head_128k;
        return &rt.weights().lm_head;
    }

    void emit_head_select(nn::Ctx& c, int exec_slots, int step_idx,
                          nn::Tensor<const __nv_bfloat16> h_final, bool stochastic,
                          bool use_pruned_argmax, const weights::Dense* lm_head_override,
                          int pruned_vocab_limit, bool batch_mode) const {
        const ModelConfig& m = rt.config();
        const ArchConfig& arch = rt.arch();
        const weights::Dense& head_w =
            lm_head_override != nullptr ? *lm_head_override : rt.weights().lm_head;
        const int head_vocab = head_w.rows;
        const int top_k =
            stochastic ? std::min(kernels::head::k_max_sparse_topk, head_vocab) : 1;

        auto hsc = c.scope();
        auto cand_ids = c.alloc<int32_t>(exec_slots, top_k);
        auto cand_vals = stochastic ? c.alloc<float>(exec_slots, top_k) : nn::Tensor<float>{};

        auto emit_commit = [&] {
            if (c.is_measuring()) return;
            if (batch_mode) {
                MtpBatchParams* bp = host->batch_staging().device_params();
                if (stochastic) {
                    hybrid_ops::mtp_sample_batch_step_tokens(
                        cand_ids.data, cand_vals.data, exec_slots, top_k, bp->in.temperature,
                        bp->in.top_k, bp->in.top_p, bp->in.seed, step_idx,
                        MtpBatchStaging::k_max_steps, bp->out.draft_tokens, c.stream);
                } else {
                    hybrid_ops::mtp_scatter_draft_step_tokens(
                        cand_ids.data, exec_slots, MtpBatchStaging::k_max_steps, step_idx,
                        bp->out.draft_tokens, c.stream);
                }
            } else if (stochastic) {
                hybrid_ops::mtp_sample_batch_step_tokens(
                    cand_ids.data, cand_vals.data, 1, top_k, &dev_solo_sampling->temperature,
                    &dev_solo_sampling->top_k, &dev_solo_sampling->top_p,
                    &dev_solo_sampling->seed, step_idx, k_mtp_staging_max_steps, dev_prop_tokens,
                    c.stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens + step_idx, cand_ids.data,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, c.stream));
            }
        };

        if (!stochastic && use_pruned_argmax && rt.pruned_head().ready &&
            lm_head_override == nullptr && exec_slots <= kernels::head::pruned::k_max_batch_rows) {
            if (!c.is_measuring()) {
                int32_t* direct_out = batch_mode ? cand_ids.data : (dev_prop_tokens + step_idx);
                rt.pruned_head().argmax_rows(h_final.data, exec_slots, direct_out, c.stream,
                                             nullptr, arch.softmax_tanh_gating, nullptr,
                                             pruned_vocab_limit);
                if (batch_mode) emit_commit();
            }
            return;
        }

        if (kernels::dense::supports_gemv_topk(head_w, exec_slots, top_k)) {
            const int n_blocks = kernels::dense::gemv_topk_blocks(head_vocab);
            auto stage_vals = c.alloc<float>(exec_slots, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(exec_slots, n_blocks * top_k);
            auto out_val =
                (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1) : nn::Tensor<float>{};
            if (!c.is_measuring()) {
                kernels::dense::gemv_topk(h_final.data, exec_slots, m.hidden, head_w, head_vocab,
                                          top_k, stage_vals.data, stage_ids.data, rt.facts(),
                                          rt.paths(), c.stream);
                kernels::head::topk_merge(stage_vals.data, stage_ids.data, exec_slots, n_blocks,
                                          top_k, 1.0f, arch.softmax_tanh_gating, cand_ids.data,
                                          cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                          head_w.row_map);
                emit_commit();
            }
            return;
        }

        if (kernels::head::supports_q6k_lm_head_topk(head_w, exec_slots, top_k)) {
            const int n_blocks = kernels::head::q6k_topk_blocks(head_vocab);
            const int n_q8_blocks = m.hidden >> 5;
            auto q8_qs = c.alloc<int32_t>(exec_slots, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(exec_slots, n_q8_blocks);
            auto stage_vals = c.alloc<float>(exec_slots, n_blocks * top_k);
            auto stage_ids = c.alloc<int32_t>(exec_slots, n_blocks * top_k);
            auto out_val =
                (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1) : nn::Tensor<float>{};
            if (!c.is_measuring()) {
                kernels::head::q6k_lm_head_topk(h_final.data, exec_slots, m.hidden, head_w,
                                                head_vocab, top_k, q8_qs.data, q8_d.data,
                                                stage_vals.data, stage_ids.data, c.stream);
                kernels::head::topk_merge(stage_vals.data, stage_ids.data, exec_slots, n_blocks,
                                          top_k, 1.0f, arch.softmax_tanh_gating, cand_ids.data,
                                          cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                          head_w.row_map);
                emit_commit();
            }
            return;
        }

        const int stride =
            static_cast<int>(math::align_up(static_cast<std::size_t>(head_vocab), 4u));
        auto step_logits = c.alloc<float>(exec_slots, stride);
        nn::Tensor<float> lout{step_logits.data, exec_slots, head_vocab};
        rt.make_lm_head(lm_head_override).forward(c, h_final, lout);
        auto stage_vals = c.alloc<float>(exec_slots, kernels::head::k_topk_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(exec_slots, kernels::head::k_topk_chunks * top_k);
        auto out_val =
            (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1) : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::head::topk_candidates(step_logits.data, exec_slots, head_vocab, stride, top_k,
                                           1.0f, 0.0f, stage_vals.data, stage_ids.data,
                                           cand_ids.data,
                                           cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                           head_w.row_map);
            emit_commit();
        }
    }

    void emit_layer_body(nn::Ctx& c, int rows, int bucket_slots, int step_idx,
                         const int32_t* tok_dev, const __nv_bfloat16* host_emb_dev,
                         const __nv_bfloat16* h_in_dev, int slot_id, int pos0,
                         const int64_t* solo_pos_dev, const kernels::SlotInput* slots_dev,
                         bool keys_only, bool is_prefill, bool sparse_dsa, int dsa_horizon_blocks,
                         __nv_bfloat16* h_out_dev, bool stochastic, bool use_pruned_argmax,
                         const weights::Dense* lm_head_override) const {
        auto sc = c.scope();
        std::optional<kernels::dense::Q8WorkspaceScope> q8_scope;
        if (!c.is_measuring() && rt.state().q8_workspace.data() != nullptr) {
            q8_scope.emplace(rt.state().q8_workspace.data(), rt.state().q8_workspace.bytes());
        }
        const ModelConfig& m = rt.config();
        const ArchConfig& arch = rt.arch();
        const int dim = m.hidden;
        const bool batch_mode = (slots_dev != nullptr);

        auto emb = c.alloc<__nv_bfloat16>(rows, dim);
        if (host_emb_dev != nullptr) {
            if (!c.is_measuring()) {
                const std::size_t bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
                CUDA_CHECK(cudaMemcpyAsync(emb.data, host_emb_dev, bytes, cudaMemcpyDeviceToDevice,
                                           c.stream));
            }
        } else if (!rt.weights().embed_on_host) {
            nn::Embedding{rt.weights().embed, nullptr, &rt.paths(), m.rms_norm_eps}.forward(
                c, tok_dev, rows, emb);
        }

        const __nv_bfloat16* e_cat = emb.data;
        nn::Tensor<__nv_bfloat16> e_norm{};
        if (weights->cfg.norm_strategy == MtpNormMode::megatron && weights->enorm != nullptr) {
            e_norm = c.alloc<__nv_bfloat16>(rows, dim);
            nn::RmsNorm<__nv_bfloat16, float>{weights->enorm, m.rms_norm_eps}.forward(c, emb, e_norm);
            e_cat = e_norm.data;
        }

        const __nv_bfloat16* h_cat = h_in_dev;
        nn::Tensor<__nv_bfloat16> h_norm{};
        if (weights->cfg.norm_strategy == MtpNormMode::megatron && weights->hnorm != nullptr) {
            h_norm = c.alloc<__nv_bfloat16>(rows, dim);
            nn::RmsNorm<__nv_bfloat16, float>{weights->hnorm, m.rms_norm_eps}.forward(
                c, nn::Tensor<const __nv_bfloat16>{h_in_dev, rows, dim}, h_norm);
            h_cat = h_norm.data;
        }

        auto eh_cat = c.alloc<__nv_bfloat16>(rows, 2 * dim);
        if (!c.is_measuring()) {
            kernels_nc::concat_bf16_rows(e_cat, h_cat, eh_cat.data, rows, dim, c.stream);
        }

        auto x = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Linear{weights->eh_proj, nullptr, &rt.facts(), &rt.paths()}.forward(c, eh_cat, x);

        nn::Tensor<__nv_bfloat16> x_moe_pre{};
        const bool pre_moe_shortcut = !keys_only && weights->cfg.is_moe &&
                                      weights->cfg.shortcut_moe &&
                                      weights->ffn_pre_exp_norm != nullptr;
        LatentMoeFork mtp_fork{};
        if (pre_moe_shortcut) {
            x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
            nn::RmsNorm<__nv_bfloat16, float>{weights->ffn_pre_exp_norm, m.rms_norm_eps}.forward(
                c, x, x_moe_pre);
            rt.fork_latent_moe(c, weights->moe, x_moe_pre, rows, is_prefill, mtp_fork);
        }

        auto x_attn = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights->attn_norm, m.rms_norm_eps}.forward(c, x, x_attn);

        const std::size_t n_slices = weights->dsa.in_proj.slices.size();
        std::vector<__nv_bfloat16*> sl(n_slices, nullptr);
        weights->dsa.in_proj.forward(c, x_attn, rt.facts(), rt.paths(), sl, 0);
        const __nv_bfloat16* const q = sl[0];
        const __nv_bfloat16* const k = sl[1];
        const __nv_bfloat16* const v = sl[2];

        const kernels::attn::GqaShape gshape{m.q_heads, m.kv_heads, m.head_dim};
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
        const int idx_h = weights->cfg.dsa_heads > 0 ? weights->cfg.dsa_heads : m.indexer_q_heads;
        const int idx_d =
            weights->cfg.dsa_head_dim > 0 ? weights->cfg.dsa_head_dim : m.indexer_head_dim;
        const int idx_budget =
            weights->cfg.dsa_topk > 0 ? weights->cfg.dsa_topk : m.indexer_budget;

        if (!c.is_measuring()) {
            if (batch_mode) {
                kernels::attn::GqaPackKvSlots pk{
                    .format = kv_fmt,
                    .k = k,
                    .v = v,
                    .slots_dev = slots_dev,
                    .bucket_slots = bucket_slots,
                    .max_rows = rows,
                    .block_tables = pool->block_tables_dev(),
                    .max_pages_per_slot = pool->max_pages_per_slot(),
                    .k_cache = pool->kv_k_slab(),
                    .v_cache = pool->kv_v_slab(),
                    .aux_cache = pool->kv_aux_slab(),
                    .k_page_stride_bytes = pool->k_page_stride_bytes(),
                    .v_page_stride_bytes = pool->v_page_stride_bytes(),
                    .aux_page_stride_bytes = pool->aux_page_stride_bytes(),
                    .shape = gshape,
                };
                kernels::attn::gqa_pack_kv_slots(pk, c.stream);
                if (weights->has_indexer && n_slices >= 5 && idx_d == kernels::attn::k_qsa_head_dim) {
                    kernels::attn::QsaIndexAppendSlots ap{};
                    ap.layers = 1;
                    ap.k_raw[0] = sl[3];
                    ap.k_norm_weight[0] = weights->dsa.idx_k_norm_w;
                    ap.k_norm_bias[0] = weights->dsa.idx_k_norm_b;
                    ap.k_raw_tail_base[0] = nullptr;
                    ap.k_pool_fp8[0] = static_cast<uint8_t*>(pool->extra_plane_slab());
                    ap.block_tables = pool->block_tables_dev();
                    ap.max_pages_per_slot = pool->max_pages_per_slot();
                    ap.slots_dev = slots_dev;
                    ap.bucket_slots = bucket_slots;
                    ap.norm_eps = weights->cfg.dsa_norm_eps;
                    ap.rotary_dim = 0;
                    ap.rope_theta = m.rope_theta;
                    ap.head_dim = idx_d;
                    ap.compress_ratio = 1;
                    kernels::attn::qsa_index_append_slots(ap, c.stream);
                }
            } else {
                const MtpSlotView& sv = pool->slot(slot_id);
                kernels::attn::GqaPackKv pk{
                    .format = kv_fmt,
                    .k = k,
                    .v = v,
                    .tokens = rows,
                    .pos0 = pos0,
                    .pos_dev = solo_pos_dev,
                    .k_cache = sv.kv_k,
                    .v_cache = sv.kv_v,
                    .aux_cache = sv.kv_aux,
                    .shape = gshape,
                };
                if (weights->has_indexer && n_slices >= 5) {
                    kernels::attn::QsaIndexAppend ap{
                        .k_raw = sl[3],
                        .k_norm_weight = weights->dsa.idx_k_norm_w,
                        .norm_eps = weights->cfg.dsa_norm_eps,
                        .rotary_dim = 0,
                        .rope_theta = m.rope_theta,
                        .head_dim = idx_d,
                        .compress_ratio = 1,
                        .tokens = rows,
                        .pos0 = pos0,
                        .pos_dev = solo_pos_dev,
                        .k_raw_tail = nullptr,
                        .k_pool_fp8 = static_cast<uint8_t*>(sv.extra_plane),
                        .save_tail = false,
                        .k_norm_bias = weights->dsa.idx_k_norm_b,
                    };
                    kernels::attn::gqa_pack_and_index_append(pk, ap, c.stream);
                } else {
                    kernels::attn::gqa_pack_kv(pk, c.stream);
                }
            }
        }

        if (keys_only) return;

        const int slot_max_ctx =
            (!batch_mode && pool != nullptr && pool->slot(slot_id).window.max_ctx > 0)
                ? pool->slot(slot_id).window.max_ctx
                : max_ctx;

        int32_t* selected_blocks_ptr = nullptr;
        int top_blocks = 0;
        if (weights->has_indexer && sparse_dsa && n_slices >= 5 &&
            (!batch_mode || idx_d == kernels::attn::k_qsa_head_dim)) {
            top_blocks = idx_budget;
            const float idx_score_scale =
                1.0f / std::sqrt(static_cast<float>(idx_d) * static_cast<float>(idx_h));
            auto q_norm = c.alloc<__nv_bfloat16>(rows, dim);
            nn::LayerNorm<__nv_bfloat16, float>{weights->dsa.idx_q_norm_w,
                                                weights->dsa.idx_q_norm_b,
                                                weights->cfg.dsa_norm_eps}
                .forward(c, x_attn, q_norm);
            auto q_idx = c.alloc<__nv_bfloat16>(rows, idx_h * idx_d);
            nn::Linear{weights->dsa.idx_wq_b, nullptr, &rt.facts(), &rt.paths()}.forward(c, q_norm,
                                                                                         q_idx);
            auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
            auto sel_counts = c.alloc<int32_t>(rows, 1);
            selected_blocks_ptr = sel_blocks.data;

            const int eff_horizon =
                (dsa_horizon_blocks > 0 && !c.is_measuring())
                    ? std::min(dsa_horizon_blocks, slot_max_ctx)
                    : slot_max_ctx;
            if (batch_mode) {
                const std::size_t sbytes =
                    kernels::attn::qsa_index_select_slots_scratch_bytes(rows, eff_horizon);
                auto sel_ws = c.alloc_ws(sbytes);
                if (!c.is_measuring()) {
                    kernels::attn::QsaIndexSelectSlots sa{
                        .q_idx = q_idx.data,
                        .k_pool_fp8 = static_cast<const uint8_t*>(pool->extra_plane_slab()),
                        .block_tables = pool->block_tables_dev(),
                        .max_pages_per_slot = pool->max_pages_per_slot(),
                        .slots_dev = slots_dev,
                        .bucket_slots = bucket_slots,
                        .max_rows = rows,
                        .q_heads = idx_h,
                        .head_dim = idx_d,
                        .compress_ratio = 1,
                        .budget_tokens = idx_budget,
                        .max_blocks = eff_horizon,
                        .read_only_verify = false,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks = sel_blocks.data,
                        .selected_counts = sel_counts.data,
                        .sort_output = false,
                        .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                        .score_scale = idx_score_scale,
                    };
                    kernels::attn::qsa_index_select_slots(sa, c.stream);
                }
            } else {
                const std::size_t sbytes =
                    kernels::attn::qsa_index_select_scratch_bytes(rows, eff_horizon);
                auto sel_ws = c.alloc_ws(sbytes);
                if (!c.is_measuring()) {
                    const MtpSlotView& sv = pool->slot(slot_id);
                    kernels::attn::QsaIndexSelect sa{
                        .q_idx = q_idx.data,
                        .k_pool_fp8 = static_cast<const uint8_t*>(sv.extra_plane),
                        .m = rows,
                        .q_heads = idx_h,
                        .head_dim = idx_d,
                        .compress_ratio = 1,
                        .budget_tokens = idx_budget,
                        .pos0 = pos0,
                        .pos_dev = solo_pos_dev,
                        .max_blocks = eff_horizon,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks = sel_blocks.data,
                        .selected_counts = sel_counts.data,
                        .tree_mode = false,
                        .sort_output = false,
                        .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                        .score_scale = idx_score_scale,
                    };
                    kernels::attn::qsa_index_select(sa, c.stream);
                }
            }
        }

        auto attn_out = c.alloc<__nv_bfloat16>(rows, m.q_heads * m.head_dim);
        if (batch_mode) {
            const std::size_t ws_b = kernels::attn::gqa_decode_paged_scratch_bytes(rows, gshape);
            auto dec_ws = c.alloc_ws(ws_b);
            if (!c.is_measuring()) {
                kernels::attn::GqaDecodePaged dec{
                    .q = q,
                    .format = kv_fmt,
                    .k_cache = pool->kv_k_slab(),
                    .v_cache = pool->kv_v_slab(),
                    .aux_cache = pool->kv_aux_slab(),
                    .k_page_stride_bytes = pool->k_page_stride_bytes(),
                    .v_page_stride_bytes = pool->v_page_stride_bytes(),
                    .aux_page_stride_bytes = pool->aux_page_stride_bytes(),
                    .block_tables = pool->block_tables_dev(),
                    .max_pages_per_slot = pool->max_pages_per_slot(),
                    .slots_dev = slots_dev,
                    .bucket_slots = bucket_slots,
                    .max_rows = rows,
                    .selected_blocks = selected_blocks_ptr,
                    .top_blocks = top_blocks,
                    .compress_ratio = 1,
                    .budget_tokens = idx_budget,
                    .read_only_verify = false,
                    .scale = attn_scale,
                    .scratch = dec_ws.data,
                    .scratch_bytes = dec_ws.bytes,
                    .out = attn_out.data,
                    .shape = gshape,
                    .sms = rt.facts().sms,
                };
                (void)kernels::attn::gqa_decode_paged(dec, c.stream);
            }
        } else {
            const std::size_t ws_b = kernels::attn::gqa_decode_scratch_bytes(rows, gshape);
            auto dec_ws = c.alloc_ws(ws_b);
            if (!c.is_measuring()) {
                const MtpSlotView& sv = pool->slot(slot_id);
                kernels::attn::GqaDecode dec{
                    .q = q,
                    .m = rows,
                    .format = kv_fmt,
                    .k_cache = sv.kv_k,
                    .v_cache = sv.kv_v,
                    .aux_cache = sv.kv_aux,
                    .pos0 = pos0,
                    .pos_dev = solo_pos_dev,
                    .max_ctx_tokens = slot_max_ctx,
                    .selected_blocks = selected_blocks_ptr,
                    .top_blocks = top_blocks,
                    .compress_ratio = 1,
                    .budget_tokens = idx_budget,
                    .scale = attn_scale,
                    .scratch = dec_ws.data,
                    .scratch_bytes = dec_ws.bytes,
                    .out = attn_out.data,
                    .shape = gshape,
                    .sms = rt.facts().sms,
                };
                (void)kernels::attn::gqa_decode(dec, c.stream);
            }
        }

        auto o_proj = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Linear{weights->dsa.wo, nullptr, &rt.facts(), &rt.paths()}.forward(c, attn_out, o_proj);
        nn::add_inplace(c, x, o_proj);

        auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights->ffn_norm, m.rms_norm_eps}.forward(c, x, x_ffn);

        if (weights->cfg.is_moe) {
            auto shared_out = c.alloc<__nv_bfloat16>(rows, dim);
            auto routed_out = c.alloc<__nv_bfloat16>(rows, dim);
            nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
            rt.run_latent_moe_exec(c, weights->moe, x_ffn, x_routed, shared_out, routed_out, rows,
                                   is_prefill, &mtp_fork);
            nn::add_inplace(c, x, shared_out);
            nn::add_inplace(c, x, routed_out);
        } else {
            auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
            nn::Mlp dense_mlp{
                .fc1 = nn::Linear{weights->dense_ffn.w1, nullptr, &rt.facts(), &rt.paths()},
                .up = {},
                .fc2 = nn::Linear{weights->dense_ffn.w2, nullptr, &rt.facts(), &rt.paths()},
                .act = nn::Activation::squared_relu_tanh,
                .chunk_rows = 4096,
                .act_clamp = arch.act_clamp,
            };
            dense_mlp.forward(c, x_ffn, ffn_out);
            nn::add_inplace(c, x, ffn_out);
        }

        nn::Tensor<__nv_bfloat16> h_final =
            h_out_dev != nullptr ? nn::Tensor<__nv_bfloat16>{h_out_dev, rows, dim}
                                 : c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights->out_norm, m.rms_norm_eps}.forward(c, x, h_final);

        const int vocab_limit =
            (use_pruned_argmax && !stochastic && lm_head_override == nullptr)
                ? ((step_idx == 0)
                       ? std::min(196608, m.vocab_size)
                       : std::min(shortlist_escalated_128k ? k_mtp_wide_vocab : k_mtp_narrow_vocab,
                                  m.vocab_size))
                : 0;
        emit_head_select(c, rows, step_idx, h_final, stochastic, use_pruned_argmax,
                         lm_head_override, vocab_limit, batch_mode);
    }

    void on_pool_rebuilt(const MtpSlotPool& rebuilt) {
        pool = &rebuilt;
        max_ctx = rebuilt.slot(0).window.max_ctx;
        const int dim = rt.config().hidden;
        const int n_slots = rebuilt.slot_count();
        const weights::Dense* full_head = &rt.weights().lm_head;
        std::size_t bytes = 4096;

        for (bool sparse : {false, true}) {
            if (sparse && !weights->has_indexer) continue;
            for (bool stoch : {false, true}) {
                nn::Ctx m_s = nn::Ctx::measure();
                emit_layer_body(m_s, 1, 1, 0, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr,
                                false, false, sparse, max_ctx, dev_h_cur, stoch, false, full_head);
                bytes = std::max(bytes, m_s.total_bytes());
            }
        }
        for (int obs_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {
            nn::Ctx m_kv = nn::Ctx::measure();
            emit_layer_body(m_kv, obs_m, 1, 0, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr,
                            true, obs_m > k_max_decode_m, false, 0, nullptr, false, false, nullptr);
            bytes = std::max(bytes, m_kv.total_bytes());
        }
        if (n_slots > 1) {
            const int max_exec = bucket_mtp_batch_slots(std::min(n_slots, k_mtp_max_batch_slots));
            for (int exec_m : k_mtp_batch_slot_buckets) {
                if (exec_m > max_exec) continue;
                for (bool sparse : {false, true}) {
                    if (sparse && !weights->has_indexer) continue;
                    for (bool stoch : {false, true}) {
                        nn::Ctx m_b = nn::Ctx::measure();
                        auto sc = m_b.scope();
                        auto first_h = m_b.alloc<__nv_bfloat16>(exec_m, dim);
                        emit_layer_body(m_b, exec_m, exec_m, 0, nullptr, nullptr, first_h.data, 0,
                                        0, nullptr,
                                        reinterpret_cast<const kernels::SlotInput*>(1), false,
                                        false, sparse, max_ctx, dev_h_cur, stoch, false, full_head);
                        bytes = std::max(bytes, m_b.total_bytes());
                    }
                }
            }
            const int obs_slots = std::min(n_slots, k_mtp_max_batch_slots);
            for (int obs_m : spec::mtp_kv_scratch_probe_tokens(k_mtp_max_batch_observe_rows)) {
                nn::Ctx m_obs = nn::Ctx::measure();
                auto sc = m_obs.scope();
                auto h_in = m_obs.alloc<__nv_bfloat16>(obs_m, dim);
                emit_layer_body(m_obs, obs_m, obs_slots, 0, nullptr, nullptr, h_in.data, 0, 0,
                                nullptr, reinterpret_cast<const kernels::SlotInput*>(1), true,
                                false, false, 0, nullptr, false, false, nullptr);
                bytes = std::max(bytes, m_obs.total_bytes());
            }
        }
        scratch_arena.resize(bytes, rt.stream());
    }

    spec::MtpOps make_ops() noexcept {
        spec::MtpOps ops{};
        ops.self = this;
        ops.config = [](const void* self) noexcept -> spec::MtpConfig {
            const auto& b = *static_cast<const MtpBackend*>(self);
            return spec::MtpConfig{
                .hidden_row_elems = b.rt.config().hidden,
                .max_steps = b.max_steps,
                .kv_chunk_tokens = 64,
                .max_decode_m = k_max_decode_m,
                .sanitize_placeholder_id = -1,
                .vocab_size = b.rt.config().vocab_size,
                .zero_kv_on_reset = true,
                .embed_on_host = b.rt.weights().embed_on_host,
                .graphs_enabled = b.rt.graphs_enabled(),
                .has_taps = true,
                .default_confidence = 0.75f,
                .display_name = "NemoChonk MTP drafter",
                .family_tag = "nemochonk::mtp",
                .fingerprint_hash = b.fingerprint_hash,
            };
        };
        ops.make_pool_spec = [](const void* self, int ctx_tokens, std::size_t usable_vram_bytes,
                                int target_slots) -> MtpSlotPoolSpec {
            return static_cast<const MtpBackend*>(self)->make_pool_spec(
                ctx_tokens, usable_vram_bytes, target_slots);
        };
        ops.vram_floor_bytes = [](const void* self) noexcept -> std::size_t {
            return static_cast<const MtpBackend*>(self)->rt.runtime_cfg().vram_floor_bytes;
        };
        ops.prev_chunk_last_h = [](const void* self, int32_t slot_id,
                                   int expected_pos) noexcept -> const uint16_t* {
            const auto& b = *static_cast<const MtpBackend*>(self);
            const State& st = b.rt.state();
            if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= st.prev_chunk_last_pos.size() ||
                st.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] != expected_pos ||
                st.prev_chunk_last_h == nullptr) {
                return nullptr;
            }
            return reinterpret_cast<const uint16_t*>(
                st.prev_chunk_last_h + static_cast<std::size_t>(slot_id) *
                                           static_cast<std::size_t>(b.rt.config().hidden));
        };
        ops.on_pool_rebuilt = [](void* self, const MtpSlotPool& rebuilt) {
            static_cast<MtpBackend*>(self)->on_pool_rebuilt(rebuilt);
        };
        ops.observe_tokens_hook = [](void* self, std::span<const int32_t> tokens) noexcept {
            static_cast<MtpBackend*>(self)->observe_shortlist_tokens(tokens);
        };
        ops.can_batch_observe = [](const void* self) noexcept -> bool {
            const auto& b = *static_cast<const MtpBackend*>(self);
            const int idx_d = b.weights->cfg.dsa_head_dim > 0 ? b.weights->cfg.dsa_head_dim
                                                              : b.rt.config().indexer_head_dim;
            return (b.weights->cfg.n_layers == 1) && (b.scratch_arena.capacity_bytes() > 0) &&
                   (!b.weights->has_indexer || idx_d == kernels::attn::k_qsa_head_dim);
        };
        ops.graph_flags_for = [](void* self, int steps, bool stochastic, int max_end_cell,
                                 int& out_draft_vocab, uint8_t& out_extra_bucket) -> uint64_t {
            return static_cast<MtpBackend*>(self)->select_graph_flags(
                steps, stochastic, max_end_cell, out_draft_vocab, out_extra_bucket);
        };
        ops.emit_kv_only_slot = [](void* self, nn::Ctx& c, int32_t slot_id, int tokens,
                                   const int32_t* tok_dev, std::span<const int32_t> host_tokens,
                                   nn::Tensor<const nn::TapScalar> h_in, int cell0, int,
                                   const int64_t* pos_dev) {
            auto& b = *static_cast<MtpBackend*>(self);
            const __nv_bfloat16* emb_ov = nullptr;
            if (b.rt.weights().embed_on_host && !host_tokens.empty()) {
                const ModelConfig& m = b.rt.config();
                nn::Embedding{b.rt.weights().embed, nullptr, &b.rt.paths(), m.rms_norm_eps}
                    .forward_host(c, host_tokens,
                                  nn::Tensor<__nv_bfloat16>{b.rt.state().dev_embed_stage, tokens,
                                                            m.hidden});
                emb_ov = b.rt.state().dev_embed_stage;
            }
            b.emit_layer_body(c, tokens, 1, 0, tok_dev, emb_ov,
                              reinterpret_cast<const __nv_bfloat16*>(h_in.data), slot_id, cell0,
                              pos_dev, nullptr, true, tokens > k_max_decode_m, false, 0, nullptr,
                              false, false, nullptr);
        };
        ops.emit_kv_only_slots = [](void* self, nn::Ctx& c, int total_rows, int bucket_slots,
                                    const int32_t* tok_dev, nn::Tensor<const nn::TapScalar> h_in,
                                    const kernels::SlotInput* slots_dev, const int64_t*) {
            auto& b = *static_cast<MtpBackend*>(self);
            b.emit_layer_body(c, total_rows, bucket_slots, 0, tok_dev, nullptr,
                              reinterpret_cast<const __nv_bfloat16*>(h_in.data), 0, 0, nullptr,
                              slots_dev, true, false, false, 0, nullptr, false, false, nullptr);
        };
        ops.emit_step = [](void* self, nn::Ctx& c, int exec_slots, int step_idx,
                           const int32_t* tok_dev, const nn::TapScalar* host_embed_dev,
                           nn::Tensor<const nn::TapScalar> h_in, const int64_t* solo_pos_dev,
                           const kernels::SlotInput* slots_dev, const int64_t*, int,
                           bool stochastic, uint64_t graph_flags) {
            auto& b = *static_cast<MtpBackend*>(self);
            const bool sparse = (graph_flags & k_gf_sparse) != 0;
            const uint8_t h_bucket = unpack_horizon_bucket(graph_flags);
            const int dsa_horizon = sparse ? dsa_horizon_from_bucket(h_bucket, b.max_ctx) : 0;
            bool step_pruned = false;
            const weights::Dense* step_head = b.head_for_step(step_idx, graph_flags, step_pruned);
            b.emit_layer_body(c, exec_slots, exec_slots, step_idx, tok_dev,
                              reinterpret_cast<const __nv_bfloat16*>(host_embed_dev),
                              reinterpret_cast<const __nv_bfloat16*>(h_in.data), 0, 0,
                              solo_pos_dev, slots_dev, false, false, sparse, dsa_horizon,
                              b.dev_h_cur, stochastic, step_pruned, step_head);
        };
        ops.scratch_ctx = [](void* self, Stream s) -> nn::Ctx {
            auto& b = *static_cast<MtpBackend*>(self);
            return nn::Ctx::over(b.scratch_arena.data(), b.scratch_arena.capacity_bytes(), s);
        };
        ops.stage_host_embed = [](void* self, nn::Ctx& c, std::span<const int32_t> toks,
                                  nn::TapScalar* dst_dev) {
            auto& b = *static_cast<MtpBackend*>(self);
            const ModelConfig& m = b.rt.config();
            nn::Embedding{b.rt.weights().embed, nullptr, &b.rt.paths(), m.rms_norm_eps}
                .forward_host(
                    c, toks,
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(dst_dev),
                                              static_cast<int>(toks.size()), m.hidden});
        };
        ops.dev_draft_tokens = [](void* self) noexcept -> int32_t* {
            return static_cast<MtpBackend*>(self)->dev_prop_tokens;
        };
        ops.dev_h_cur = [](void* self) noexcept -> nn::TapScalar* {
            return reinterpret_cast<nn::TapScalar*>(static_cast<MtpBackend*>(self)->dev_h_cur);
        };
        ops.dev_embed_stage = [](void* self) noexcept -> nn::TapScalar* {
            return reinterpret_cast<nn::TapScalar*>(
                static_cast<MtpBackend*>(self)->rt.state().dev_embed_stage);
        };
        ops.stable_taps_ptr = [](const void* self) noexcept -> const void* {
            return static_cast<const MtpBackend*>(self)->rt.state().dev_y_final;
        };
        ops.stage_solo_sampling = [](void* self, float temperature, uint64_t seed, int, Stream s) {
            auto& b = *static_cast<MtpBackend*>(self);
            if (b.sampling_in_flight && b.ev_sampling_done) {
                cuda::sync_stage(b.ev_sampling_done);
                b.sampling_in_flight = false;
            }
            *b.host_solo_sampling = SoloSamplingDev{
                .temperature = temperature,
                .top_k = b.sampling_top_k,
                .top_p = b.sampling_top_p,
                .seed = seed,
            };
            CUDA_CHECK(cudaMemcpyAsync(b.dev_solo_sampling, b.host_solo_sampling,
                                       sizeof(SoloSamplingDev), cudaMemcpyHostToDevice, s));
            b.ev_sampling_done.record(s);
            b.sampling_in_flight = true;
        };
        ops.set_sampling = [](void* self, int32_t top_k, float top_p) noexcept {
            auto& b = *static_cast<MtpBackend*>(self);
            b.sampling_top_k = top_k;
            b.sampling_top_p = top_p;
        };
        ops.extra_workspace_bytes = [](const void* self) noexcept -> std::size_t {
            const auto& b = *static_cast<const MtpBackend*>(self);
            return b.scratch_arena.capacity_bytes() + b.draft_head_q4_bytes +
                   b.io_arena.capacity_bytes();
        };
        ops.on_reset = [](void* self, Stream) noexcept {
            auto& b = *static_cast<MtpBackend*>(self);
            b.shortlist_high_mask = 0;
            b.shortlist_obs = 0;
            b.shortlist_win_pos = 0;
            b.shortlist_escalated_128k = false;
        };
        ops.destroy_self = [](void* self) noexcept { delete static_cast<MtpBackend*>(self); };
        ops.spill_moe = [](void* self) noexcept -> models::SpillMoe* {
            const auto& b = *static_cast<const MtpBackend*>(self);
            return (b.weights != nullptr && b.weights->moe.spill_index >= 0)
                       ? b.rt.weights().spill_moe.get()
                       : nullptr;
        };
        return ops;
    }
};
static_assert(!std::is_polymorphic_v<MtpBackend>);

}  // namespace

std::unique_ptr<draft::Drafter> make_mtp_drafter(Model& rt, const draft::Settings& settings,
                                                 int max_ctx_tokens) {
    auto backend = std::make_unique<MtpBackend>(rt, settings, max_ctx_tokens);
    MtpBackend* raw = backend.get();
    spec::MtpOps ops = raw->make_ops();
    const auto destroy_fn = ops.destroy_self;
    ops.destroy_self = nullptr;
    auto host = std::make_unique<spec::MtpHost>(ops, std::max(max_ctx_tokens, 64), rt.stream());
    host->ops().destroy_self = destroy_fn;
    backend.release();
    raw->bind_host(host.get());
    return host;
}

std::unique_ptr<draft::Drafter> make_mtp_hybrid_drafter(Model& rt, const draft::Settings& settings,
                                                        int max_ctx_tokens) {
    constexpr spec::HybridConfig k_hybrid_cfg{
        .use_cost_bypass = true,
        .suffix_max_tokens = k_max_decode_m - 1,
    };
    auto backend = std::make_unique<MtpBackend>(rt, settings, max_ctx_tokens);
    MtpBackend* raw = backend.get();
    spec::MtpOps ops = raw->make_ops();
    const auto destroy_fn = ops.destroy_self;
    ops.destroy_self = nullptr;
    auto drafter = std::make_unique<spec::SuffixHybridDrafter<spec::MtpHost>>(
        "NemoChonk MTP+Suffix hybrid drafter", "nemochonk_mtp_hybrid", k_hybrid_cfg, settings,
        std::max(max_ctx_tokens, 64), 0, ops, std::max(max_ctx_tokens, 64), rt.stream());
    drafter->inner().ops().destroy_self = destroy_fn;
    backend.release();
    raw->bind_host(&drafter->inner());
    return drafter;
}

}  // namespace seppia::models::nemochonk
