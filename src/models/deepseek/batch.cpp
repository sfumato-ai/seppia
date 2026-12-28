#include "models/deepseek/internal.h"

#include "core/check.h"
#include "core/math.h"
#include "cuda/check.h"
#include "kernels/blas/blas.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/forward.h"
#include "nn/dispatch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models::deepseek {

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    if (!cfg_.use_cuda_graphs || !batch_pool_initialized_) return;
    ensure_state();
    std::vector<int> valid_buckets;
    for (int bucket : slot_buckets) {
        if (bucket >= 1 && bucket <= state_->max_slots && bucket <= state_->mapped_kv_pages &&
            std::find(valid_buckets.begin(), valid_buckets.end(), bucket) == valid_buckets.end()) {
            valid_buckets.push_back(bucket);
        }
    }
    const bool decode1 =
        std::find(valid_buckets.begin(), valid_buckets.end(), 1) != valid_buckets.end();
    if (valid_buckets.empty() && verify_row_buckets.empty()) return;
    seppia::kernels::blas::prewarm(device_index_, stream_.get());
    if (!weights_->supports_in_graph_experts) {
        if (decode1) prepare_batch(*this, {.slots = 1, .rows = 1, .allow_graph = false});
        return;
    }

    const models::WarmGraphPlan warm_plan{
        .graphs_enabled = cfg_.use_cuda_graphs,
        .pool_initialized = batch_pool_initialized_,
        .fast_head = false,
        .record_taps = false,
        .supports_batch_trees = false,
        .warm_second_slot_decode = true,
        .warm_topk_verify = false,
        .max_slots = std::min(state_->max_slots, state_->mapped_kv_pages),
        .max_verify_rows = 0,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };

    try {
        models::warm_runtime_graphs(
            *this, step_graphs_, warm_plan, valid_buckets, verify_row_buckets, [&] {
                const int max_r = max_compress_ratio();
                for (int width : verify_widths_) {
                    const bool requested =
                        std::ranges::find(verify_row_buckets, width) != verify_row_buckets.end();
                    if (width == 1 ? !decode1 : !requested && !drafter_) continue;

                    const int pos_start = (width == 1) ? 1 : 0;
                    for (int pos = pos_start; pos < max_r; ++pos) {
                        prepare_solo(*this, pos + width, [&](std::span<const int32_t> tokens) {
                            if (pos > 0) {
                                set_inputs(tokens.first(static_cast<std::size_t>(pos)), 0);
                                (void)run_step_eager(pos);
                                cuda::sync_setup(stream_.get());
                            }
                            set_inputs(tokens.subspan(static_cast<std::size_t>(pos)), pos);
                            (void)run_step_impl(width, true, width > 1);
                        });
                    }
                }
            });
    } catch (...) {
        state_->engram_worker.cancel_noexcept();
        if (state_->engram_copy_stream) cuda::drain_teardown(state_->engram_copy_stream.get());
        throw;
    }
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    ensure_state();
    const auto* logits = static_cast<const float*>(state_->logits_dev.data());
    return models::sample_slot_logits(sampler_, slot_id, state_->max_slots, logits,
                                      state_->step_rows_cap, logits, weights_->cfg.vocab_size,
                                      sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    ensure_state();
    return models::sample_logits_row(sampler_, slot_id, state_->max_slots, logits_dev, nullptr,
                                     logits_stride_elems, weights_->cfg.vocab_size, row_idx,
                                     sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

bool Model::prepare_batch_step_state(const spec::BatchStepPlan& plan, Stream s) {
    const BatchRequest& req = plan.effective_req;
    const int bucket = plan.capture_slots;
    const auto bu = static_cast<std::size_t>(bucket);

    state_->step_io.wait_in_consumed();
    StepIn& h_in = *state_->step_io.in_host();
    for (int i = 0; i < bucket; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        h_in.tokens[iu] = k_pad_token_id;
        h_in.image_mask[iu] = 0u;
        h_in.pos[iu] = 0;
        h_in.pos64[iu] = 0;
        h_in.batch_slot_ids[iu] = -1;
        if (iu < req.slots.size() && req.slots[iu].slot_id >= 0) {
            const SlotInput& si = req.slots[iu];
            SEPPIA_CHECK(si.slot_id < state_->max_slots,
                         "deepseek::step_batch: slot_id out of range");
            SEPPIA_CHECK(si.draft_tokens == 0,
                         "deepseek::step_batch: draft_tokens not supported in multi-slot decode");
            const int needed = si.seq_tokens + 1;
            const int needed_pages = math::ceil_div(needed, state_->page_tokens);
            if (static_cast<int>(
                    state_->slots.host_slot_pages[static_cast<std::size_t>(si.slot_id)].size()) <
                needed_pages) {
                if (needed_pages > state_->mapped_kv_pages) {
                    (void)grow_kv_pages(needed_pages, needed_pages);
                }
                state_->ensure_default_pages(si.slot_id, needed, s);
            }
            const int32_t tok = si.token_id;
            if (tok < 0 || tok == k_image_token_id) {
                h_in.image_mask[iu] = 1u;
                h_in.tokens[iu] = k_pad_token_id;
            } else {
                h_in.tokens[iu] = tok;
            }
            h_in.pos[iu] = si.seq_tokens;
            h_in.pos64[iu] = static_cast<int64_t>(si.seq_tokens);
            h_in.batch_slot_ids[iu] = si.slot_id;
            h_in.slots[iu] = si;
        } else {
            h_in.slots[iu] = seppia::kernels::SlotInput{
                .slot_id = -1,
                .token_id = k_pad_token_id,
                .seq_tokens = 0,
                .draft_tokens = 0,
                .offset_rows = i,
            };
        }
    }

    const auto slot_count = static_cast<std::size_t>(state_->max_slots);
    h_comp_len_stage_.resize(state_->kv_sources.size() * slot_count);
    for (std::size_t k = 0; k < state_->kv_sources.size(); ++k) {
        auto& src = state_->kv_sources[k];
        int32_t* const stage_ptr = h_comp_len_stage_.data() + k * slot_count;
        for (std::size_t si = 0; si < slot_count; ++si) {
            stage_ptr[si] = static_cast<int32_t>(src.compress_lens[si]);
        }
        CUDA_CHECK(cudaMemcpyAsync(src.compress_len_dev.data(), stage_ptr,
                                   slot_count * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    }

    bool use_preuploaded_engram = false;
    std::vector<uint64_t> row_ids(static_cast<std::size_t>(k_engram_total_heads), 0u);
    for (std::size_t i = 0; i < schedule_.engram_layer_ids.size(); ++i) {
        const int lid = schedule_.engram_layer_ids[i];
        if (lid < 0 || static_cast<std::size_t>(lid) >= weights_->layers.size()) continue;
        const auto& lw = weights_->layers[static_cast<std::size_t>(lid)];
        if (!lw.has_engram || !lw.engram.table.loaded()) continue;
        use_preuploaded_engram = true;
        const std::size_t rb = lw.engram.table.row_bytes();
        const std::size_t stage_bytes = bu * static_cast<std::size_t>(k_engram_total_heads) * rb;
        auto& stage = state_->engram_stages[i];
        SEPPIA_CHECK(stage.capacity_bytes() >= stage_bytes,
                     "deepseek::step_batch: unbound Engram staging");
        stage.wait_host_ready();
        auto* hdst = static_cast<std::byte*>(stage.host_data());
        std::memset(hdst, 0, stage_bytes);
        for (std::size_t iu = 0; iu < req.slots.size() && iu < bu; ++iu) {
            const SlotInput& si = req.slots[iu];
            if (si.slot_id < 0) continue;
            const std::array<int32_t, 1> tok_one{si.token_id};
            hash_engram_tokens(lw.engram.params, tok_one,
                               state_->slot_recent_tokens[static_cast<std::size_t>(si.slot_id)],
                               row_ids);
            lw.engram.table.gather_rows_u64(
                row_ids, hdst + iu * static_cast<std::size_t>(k_engram_total_heads) * rb);
        }
        stage.upload_async(stage_bytes, s);
    }
    return use_preuploaded_engram;
}

BatchResult Model::step_batch(const BatchRequest& req) {
    ensure_state();
    if (req.active_slots <= 0) return BatchResult{};
    SEPPIA_CHECK(sampler_.is_initialized() && !req.slots.empty(),
                 "deepseek::step_batch: invalid request");
    SEPPIA_CHECK(!req.is_spec_verify(),
                 "deepseek::step_batch: multi-slot spec verify is not supported");

    const spec::BatchStepPlan plan =
        spec::plan_batch_step(req, state_->max_slots, state_->max_batch, false, false);
    const int bucket = plan.capture_slots;
    SEPPIA_CHECK(bucket <= state_->max_slots && bucket <= state_->max_batch &&
                     bucket <= k_max_step_rows,
                 "deepseek::step_batch: bucket_slots exceeds pool capacity");

    Stream s = stream_.get();
    for (const SlotInput& si : plan.effective_req.slots) {
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0) {
            if (si.new_page_id + 1 > state_->mapped_kv_pages) {
                (void)grow_kv_pages(si.new_page_id + 1, si.new_page_id + 1);
            }
            state_->set_slot_page(si.slot_id, si.new_logical_page, si.new_page_id, s);
        }
    }

    sampler_.stage_request(plan.effective_req, s);
    const SamplerGraphKey sk = sampler_.select_graph_key(plan.effective_req, false, false);
    if (bucket == 1 && plan.effective_req.active_slots == 1 &&
        plan.effective_req.slots[0].slot_id == 0 && plan.effective_req.slots[0].draft_tokens == 0) {
        const SlotInput& s0 = plan.effective_req.slots[0];
        const int32_t tok = s0.token_id;
        set_inputs(std::span<const int32_t>(&tok, 1), s0.seq_tokens);
        const float* logits = plan.effective_req.allow_graph ? run_step(1) : run_step_eager(1);
        return spec::finalize_batch_step(plan, sampler_, nn::HeadSamplePath::dense_logits, nullptr,
                                         nullptr, nullptr, 0, const_cast<float*>(logits),
                                         weights_->cfg.vocab_size, sk.has_modifiers, nullptr, s);
    }

    const bool use_preuploaded_engram = prepare_batch_step_state(plan, s);
    const spec::BatchStepStage batch_stage{.sampler = &sampler_, .stream = s};
    spec::stage_batch_step_inputs(plan, batch_stage);

    StepIn* const step_in_dev = state_->step_in_ptr();
    const bool can_graph = plan.effective_req.allow_graph && cfg_.use_cuda_graphs &&
                           weights_->supports_in_graph_experts && !use_preuploaded_engram;
    const models::StepKey key = make_step_key(bucket, false, false, -1, bucket, true, true);
    const models::StepRunConfig run_cfg{
        .stream = s,
        .allow_graph = can_graph,
        .graphs_enabled = cfg_.use_cuda_graphs,
        .q8_workspace = q8_workspace_.data(),
        .q8_workspace_bytes = q8_workspace_.bytes(),
        .kv_resident = state_->kv_resident.get(),
        .fallback_note_tag = "decode_graph_fallback",
        .fallback_reason = "deepseek: batch step graph capture failed",
    };
    auto launch = [&]() {
        state_->step_io.emit_mapped_in(step_in_dev, s);
        spec::emit_batch_step_patch(plan, batch_stage);
        nn::Ctx c = nn::Ctx::over(state_->scratch.data(), state_->scratch.capacity_bytes(), s, {},
                                  {q8_workspace_.data(), q8_workspace_.bytes()});
        ForwardArgs fargs{};
        fargs.tokens = bucket;
        fargs.batch_bucket_slots = bucket;
        fargs.use_preuploaded_engram = use_preuploaded_engram;
        fargs.use_paged_block_table = true;
        fargs.pos_dev = step_in_dev->pos.data();
        fargs.pos_i64_dev = step_in_dev->pos64.data();
        fargs.tok_dev = step_in_dev->tokens.data();
        fargs.batch_slot_ids_dev = step_in_dev->batch_slot_ids.data();
        fargs.step_slots_dev = step_in_dev->slots.data();
        fargs.image_mask_dev = step_in_dev->image_mask.data();
        fargs.compute_logits = true;
        fargs.update_cache = true;
        fargs.logits_out_dev = static_cast<float*>(state_->logits_dev.data());
        run_forward(c, *weights_, *state_, edit_plan_, cfg_.facts, cfg_.profile.precision.paths,
                    fargs);
    };
    (void)models::run_step_graph(step_graphs_, key, run_cfg, state_->step_io, step_in_dev,
                                 state_->step_out_ptr(), launch);

    for (const SlotInput& si : plan.effective_req.slots) {
        if (si.slot_id < 0) continue;
        const auto su = static_cast<std::size_t>(si.slot_id);
        for (auto& src : state_->kv_sources) {
            const int r = std::max(1, src.ratio);
            src.compress_lens[su] += (si.seq_tokens + 1) / r - si.seq_tokens / r;
        }
        state_->slots.host_slot_pos[su] = si.seq_tokens + 1;
        auto& recent = state_->slot_recent_tokens[su];
        recent.push_back(si.token_id);
        if (recent.size() > 8u) recent.erase(recent.begin());
    }

    return spec::finalize_batch_step(plan, sampler_, nn::HeadSamplePath::dense_logits, nullptr,
                                     nullptr, nullptr, 0,
                                     static_cast<float*>(state_->logits_dev.data()),
                                     weights_->cfg.vocab_size, sk.has_modifiers, nullptr, s);
}

}  // namespace seppia::models::deepseek
