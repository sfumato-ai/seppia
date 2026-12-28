#include "models/common/spec/verify.h"

#include "mem/admission.h"
#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/math.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "models/common/hybrid.h"
#include "models/common/sampler.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::spec {
namespace {

struct Slot0SamplerHooks {
    static void begin_modifiers(const Target& tgt, const Sampling& sampling,
                                std::span<const int32_t> prompt_ids) {
        SEPPIA_CHECK(tgt.sampler != nullptr, "spec::bind_sampler_slot0: missing sampler");
        const std::span<const int32_t> seed_hist =
            (sampling.repeat_last_n == -1) ? prompt_ids : std::span<const int32_t>{};
        tgt.sampler->set_slot_modifiers(0, sampling, seed_hist, tgt.stream);
    }

    static bool has_active_modifiers(const Target& tgt) noexcept {
        return tgt.sampler != nullptr && tgt.sampler->slot_has_modifiers(0);
    }

    static void commit_modifiers(const Target& tgt, std::span<const int32_t> tokens) {
        if (tgt.sampler == nullptr || tokens.empty()) return;
        tgt.sampler->commit_slot_tokens(0, tokens, tgt.stream);
    }

    static int32_t sample_single(const Target& tgt, const float* logits_dev,
                                 const kernels::head::SamplingParams& sp,
                                 kernels::head::SamplerRng& rng, TokenConstraint* constraint,
                                 bool has_modifiers) {
        SEPPIA_CHECK(tgt.sampler != nullptr, "spec::bind_sampler_slot0: missing sampler");
        models::Sampler& sampler = *tgt.sampler;
        std::vector<uint32_t> mask_words;
        const uint32_t* mask_ptr = nullptr;
        int stride_words = 0;
        if (constraint != nullptr && constraint->is_active()) {
            stride_words = sampler.bitmask_stride_words();
            mask_words.assign(static_cast<std::size_t>(stride_words), 0u);
            if (models::fill_constrained_bitmasks(constraint, {}, mask_words.data(),
                                                  sampler.bitmask_words(), stride_words)) {
                mask_ptr = mask_words.data();
            }
        }
        SlotSampling ss{};
        ss.params = sp;
        ss.rng_seed = rng.seed;
        ss.rng_counter = rng.counter;
        ss.has_bitmask = (mask_ptr != nullptr);
        ss.has_modifiers = has_modifiers;
        const int64_t stride = tgt.logits_stride_elems > 0 ? tgt.logits_stride_elems
                                                           : static_cast<int64_t>(tgt.vocab_size);
        const SlotSampleResult sr =
            sampler.sample_single_logits(0, logits_dev, stride, ss, mask_ptr, stride_words,
                                         tgt.stream);
        if (sp.temperature > 0.0f) rng.counter += 1ULL;
        if (sr.error != SlotError::none) throw std::runtime_error("invalid_logits");
        return sr.token_id;
    }
};

}  // namespace

void bind_sampler_slot0(Target& target, models::Sampler& sampler, int64_t logits_stride_elems) {
    target.sampler = &sampler;
    target.logits_stride_elems = logits_stride_elems;
    target.sample_single_commits_modifiers = true;
    target.begin_modifiers = &Slot0SamplerHooks::begin_modifiers;
    target.has_active_modifiers = &Slot0SamplerHooks::has_active_modifiers;
    target.commit_modifiers = &Slot0SamplerHooks::commit_modifiers;
    target.sample_single = &Slot0SamplerHooks::sample_single;
}

void commit_gqa_solo(const GqaCommitTarget& tgt, int64_t pos0, const int64_t* pos_dev,
                     int keep_rows, bool compact_tree, bool seal_step,
                     const kernels::TreeCommit* tc_dev, const int32_t* bt_dev, int max_pages,
                     Stream stream) {
    if (tgt.num_full_layers <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "spec::commit_gqa_solo: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (compact_tree && tc_dev != nullptr) {
        kernels::attn::GqaCompactKv ck{};
        ck.format = tgt.format;
        ck.pos0 = pos0;
        ck.pos_dev = pos_dev;
        ck.layers = n;
        ck.block_table = bt_dev;
        ck.max_pages = max_pages;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, ck.k_sink);
        if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, ck.v_sink);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ck.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ck.v_win);
        kernels::attn::gqa_compact_kv(ck, tc_dev, stream);
    }
    if ((seal_step || compact_tree) && kv::is_sealed(tgt.format) && keep_rows > 0) {
        kernels::attn::GqaSealStep ss{};
        ss.format = tgt.format;
        ss.pos = pos_dev;
        ss.m = keep_rows;
        ss.layers = n;
        ss.block_table = bt_dev;
        ss.max_pages = max_pages;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win);
        kernels::attn::gqa_seal_step(ss, stream);
    }
}

void commit_gqa_batch(const GqaCommitTarget& tgt, const kernels::SlotInput* slots_dev,
                      const int32_t* accepted_dev, const kernels::SlotTreeCommit* commits_dev,
                      int bucket_slots, bool use_batch_tree, const int32_t* bt_dev, int max_pages,
                      Stream stream) {
    if (tgt.num_full_layers <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(tgt.num_full_layers <= kv::k_max_full_visits,
                 "spec::commit_gqa_batch: num_full_layers exceeds k_max_full_visits");
    const int n = tgt.num_full_layers;
    if (use_batch_tree && !kv::is_sealed(tgt.format) && commits_dev != nullptr) {
        kernels::attn::GqaCompactKvSlots ck{};
        ck.format = tgt.format;
        ck.layers = n;
        ck.slots_dev = slots_dev;
        ck.slot_commits_dev = commits_dev;
        ck.bucket_slots = bucket_slots;
        ck.block_tables = bt_dev;
        ck.max_pages_per_slot = max_pages;
        ck.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ck.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ck.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ck.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ck.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ck.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ck.aux_cache);
        kernels::attn::gqa_compact_kv_slots(ck, stream);
    }
    if (kv::is_sealed(tgt.format) && accepted_dev != nullptr) {
        kernels::attn::GqaSealStepSlots ss{};
        ss.format = tgt.format;
        ss.layers = n;
        ss.slots_dev = slots_dev;
        ss.slot_accepted_dev = accepted_dev;
        ss.bucket_slots = bucket_slots;
        ss.block_tables = bt_dev;
        ss.max_pages_per_slot = max_pages;
        ss.k_page_stride_bytes = tgt.k_page_stride_bytes;
        ss.v_page_stride_bytes = tgt.v_page_stride_bytes;
        ss.aux_page_stride_bytes = tgt.aux_page_stride_bytes;
        ss.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
        ss.shape = tgt.shape;
        if (tgt.kv_k != nullptr) std::copy_n(tgt.kv_k, n, ss.k_cache);
        if (tgt.kv_v != nullptr) std::copy_n(tgt.kv_v, n, ss.v_cache);
        if (tgt.kv_aux != nullptr) std::copy_n(tgt.kv_aux, n, ss.aux_cache);
        if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, ss.k_win_base);
        if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, ss.v_win_base);
        kernels::attn::gqa_seal_step_slots(ss, stream);

        if (tgt.seal_kv_stash != nullptr) {
            kernels::attn::GqaSealCommitSlots sc{};
            sc.layers = n;
            sc.slots_dev = slots_dev;
            sc.slot_accepted_dev = accepted_dev;
            sc.slot_commits_dev = use_batch_tree ? commits_dev : nullptr;
            sc.bucket_slots = bucket_slots;
            sc.sink_slot_stride_bytes = tgt.sink_slot_stride_bytes;
            sc.win_slot_stride_bytes = tgt.win_slot_stride_bytes;
            sc.shape = tgt.shape;
            std::copy_n(tgt.seal_kv_stash, n, sc.seal_kv_stash);
            if (tgt.kv_k_sink != nullptr) std::copy_n(tgt.kv_k_sink, n, sc.k_sink_base);
            if (tgt.kv_v_sink != nullptr) std::copy_n(tgt.kv_v_sink, n, sc.v_sink_base);
            if (tgt.kv_k_win != nullptr) std::copy_n(tgt.kv_k_win, n, sc.k_win_base);
            if (tgt.kv_v_win != nullptr) std::copy_n(tgt.kv_v_win, n, sc.v_win_base);
            kernels::attn::gqa_seal_commit_slots(sc, stream);
        }
    }
}

int init_wide_verify(const WideVerifyPlan& plan, Stream stream, cuda::DeviceBuffer& out_buf,
                     const std::function<void(nn::Ctx&, int)>& measure_fn,
                     const std::function<void(int, nn::Ctx&)>& bind_fn) {
    SEPPIA_CHECK(measure_fn && bind_fn, "spec::init_wide_verify: measure_fn and bind_fn required");
    const std::size_t avail_bytes = cuda::available_vram_above_floor(-1, plan.vram_floor_bytes);
    const std::size_t align_bytes = std::max<std::size_t>(256u, plan.align_bytes);

    for (int cand : {128, 64, 32, 16}) {
        if (cand > plan.chunk_cap) continue;
        nn::Ctx measure_ctx = nn::Ctx::measure();
        {
            auto scope = measure_ctx.scope();
            measure_fn(measure_ctx, cand);
        }
        const std::size_t need = math::align_up(measure_ctx.total_bytes(), align_bytes);
        if (need == 0 || avail_bytes < vram::sat_add(need, plan.headroom_bytes)) continue;

        cuda::DeviceBuffer next_buf;
        try {
            next_buf = cuda::DeviceBuffer(need);
            next_buf.zero_async(stream);
            nn::Ctx bind_ctx = nn::Ctx::over(next_buf.data(), need, stream);
            {
                auto scope = bind_ctx.scope();
                bind_fn(cand, bind_ctx);
            }
        } catch (const admission::Exhausted&) {
            next_buf.reset();
            continue;
        }
        out_buf = std::move(next_buf);
        return cand;
    }

    out_buf.reset();
    perf::state().note("wide_verify_oom", plan.oom_note_detail);
    return 0;
}

void stage_batch_step_inputs(const BatchStepPlan& plan, const BatchStepStage& stage) {
    auto s = static_cast<cudaStream_t>(stage.stream);
    const bool upload_trees = fill_batch_step_host_inputs(
        plan, stage.host_tokens_pinned, stage.host_trees_pinned, stage.max_tree_nodes);
    if (stage.host_tokens_pinned != nullptr && stage.dev_tokens != nullptr && plan.exec_rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(stage.dev_tokens, stage.host_tokens_pinned,
                                   static_cast<std::size_t>(plan.exec_rows) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
    }
    if (upload_trees && stage.host_trees_pinned != nullptr && stage.dev_trees != nullptr &&
        plan.capture_slots > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            stage.dev_trees, stage.host_trees_pinned,
            static_cast<std::size_t>(plan.capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, s));
    }
}

void emit_batch_step_patch(const BatchStepPlan& plan, const BatchStepStage& stage) {
    SEPPIA_CHECK(stage.sampler != nullptr, "spec::emit_batch_step_patch: missing sampler");
    auto s = static_cast<cudaStream_t>(stage.stream);
    if (plan.use_device_trees && stage.dev_tokens != nullptr && stage.dev_trees != nullptr &&
        stage.dev_src_trees_ptr != nullptr && stage.dev_src_slot_idx != nullptr) {
        hybrid_ops::patch_batch_tree_specs(stage.dev_tokens, stage.dev_trees,
                                           stage.sampler->slot_inputs_dev(), plan.capture_slots,
                                           stage.dev_src_trees_ptr, stage.dev_src_slot_idx,
                                           plan.exec_rows, s);
    } else if (plan.use_device_drafts && stage.dev_tokens != nullptr &&
               stage.dev_src_tokens_ptr != nullptr && stage.dev_src_stride != nullptr &&
               stage.dev_src_slot_idx != nullptr) {
        hybrid_ops::patch_batch_draft_tokens(
            stage.dev_tokens, stage.sampler->draft_token_ids_dev_mut(),
            stage.sampler->slot_inputs_dev(), plan.capture_slots, stage.dev_src_tokens_ptr,
            stage.dev_src_stride, stage.dev_src_slot_idx, plan.exec_rows, s);
    }
}

BatchResult finalize_batch_step(const BatchStepPlan& plan, models::Sampler& sampler,
                                HeadPath head_path, const int32_t* argmax_dev,
                                const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                                float* logits_dev, int64_t logits_stride_elems, bool has_modifiers,
                                const kernels::TreeSpec* slot_trees_dev, Stream stream) {
    const kernels::TreeSpec* const trees = plan.use_batch_tree ? slot_trees_dev : nullptr;
    switch (head_path) {
        case HeadPath::pruned_argmax:
            sampler.emit_sample_argmax(argmax_dev, plan.effective_req, stream, trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case HeadPath::pruned_topk:
        case HeadPath::s8tc_q6k_topk:
        case HeadPath::exl3_gemv_topk:
        case HeadPath::gemv_topk:
            sampler.emit_sample_topk(topk_ids_dev, topk_vals_dev, top_k, plan.effective_req, stream,
                                     trees);
            return sampler.download_and_commit(plan.effective_req, stream);
        case HeadPath::dense_logits:
            sampler.emit_apply_and_sample(logits_dev, logits_stride_elems, plan.effective_req,
                                          stream, has_modifiers, trees);
            return sampler.download_and_commit(plan.effective_req, stream, logits_dev,
                                               logits_stride_elems);
    }
    SEPPIA_CHECK(false, "spec::finalize_batch_step: unhandled HeadPath");
    return {};
}

}  // namespace seppia::models::spec
