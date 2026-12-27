#include "core/admission.h"
#include "core/perf.h"
#include "engine/loop.h"
#include "engine/plan.h"
#include "pool_case.h"
#include "models/common/head_policy.h"
#include "models/common/registry.h"
#include "models/common/spec/round.h"
#include "seppia/vram.h"
#include "tier/disk.h"
#include "tier/slab.h"
#include "test_support.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <latch>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

class FakeBatchRuntime final : public models::ModelRuntime {
  public:
    std::size_t vision_encode_scratch_bytes(
        std::span<const PromptImage> images) const noexcept override {
        return images.empty() ? std::size_t{0} : vision_scratch_override_bytes;
    }
    std::vector<int32_t> pack_slot_metadata(models::SlotRef state_slot) const override {
        if (on_pack_slot_metadata) return on_pack_slot_metadata(state_slot);
        return {};
    }
    void unpack_slot_metadata(models::SlotRef state_slot,
                              std::span<const int32_t> metadata) override {
        if (on_unpack_slot_metadata) on_unpack_slot_metadata(state_slot, metadata);
    }
    explicit FakeBatchRuntime(models::BatchSpec spec, int max_ctx = 4096)
        : spec_(spec), max_ctx_(max_ctx) {
        cfg_ = ModelConfig::inkling2_mini();
        cfg_.vocab_size = 1024;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 0x12345678ULL; }
    std::string_view family_name() const noexcept override { return "fake_batch"; }
    std::string_view default_model_id() const noexcept override { return "fake-batch"; }
    int vocab_size() const noexcept override { return cfg_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    void clamp_max_ctx_tokens(int new_max_ctx_tokens) override {
        if (new_max_ctx_tokens > 0 && new_max_ctx_tokens < max_ctx_) {
            max_ctx_ = new_max_ctx_tokens;
            const int pt = spec_.page_tokens > 0 ? spec_.page_tokens : 16;
            spec_.max_kv_pages = std::min(spec_.max_kv_pages, math::ceil_div(max_ctx_, pt));
            spec_.mapped_kv_pages = std::min(spec_.mapped_kv_pages, spec_.max_kv_pages);
        }
    }
    kv::Format kv_format() const noexcept override { return kv_format_override; }
    bool has_vision() const noexcept override { return has_vision_override; }
    image::GridSpec vision_grid() const noexcept override {
        return has_vision_override ? image::GridSpec{.tile_px = 32} : image::GridSpec{};
    }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m == 1 || m == 4; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* d) override { drafter_ = d; }
    void sync_pending_draft_prompt() noexcept override {
        if (draft_prompt_pending) ++draft_prompt_joins;
        draft_prompt_pending = false;
    }
    models::BatchSpec batch_spec() const noexcept override { return spec_; }
    void warm_batch_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
    void clear_caches() override { clear_caches_calls.fetch_add(1, std::memory_order_relaxed); }
    models::KvMemoryStats kv_memory_stats() const noexcept override { return {}; }
    void init_batch_pool(const models::PoolConfig& cfg) override {
        ++init_batch_pool_calls;
        spec_.max_slots = cfg.max_slots;
        spec_.max_kv_pages = cfg.reserved_kv_pages;
        spec_.mapped_kv_pages = cfg.initial_kv_pages;
        spec_.checkpoint_slots = cfg.checkpoint_slots;
        spec_.max_spec_verify_rows = cfg.max_spec_verify_rows;
        slot_state_.assign(static_cast<std::size_t>(cfg.max_slots + cfg.checkpoint_slots), {});
    }

    int grow_kv_pages(int target_pages, int = 0) override {
        grow_kv_pages_calls.fetch_add(1, std::memory_order_relaxed);
        if (on_grow_kv) on_grow_kv(target_pages);
        if (allow_kv_growth && !allow_kv_growth(target_pages)) return spec_.mapped_kv_pages;
        const int cap = grow_kv_pages_cap > 0 ? std::min(spec_.max_kv_pages, grow_kv_pages_cap)
                                              : spec_.max_kv_pages;
        spec_.mapped_kv_pages = std::min(cap, std::max(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    int shrink_kv_pages(int target_pages, bool release_to_driver = false) override {
        shrink_kv_pages_calls.fetch_add(1, std::memory_order_relaxed);
        if (release_to_driver) {
            shrink_release_to_driver_calls.fetch_add(1, std::memory_order_relaxed);
        }
        if (on_shrink_kv) on_shrink_kv(target_pages);
        spec_.mapped_kv_pages = std::max(0, std::min(spec_.mapped_kv_pages, target_pages));
        return spec_.mapped_kv_pages;
    }
    models::ElasticCacheState elastic_cache_state() const noexcept override {
        if (elastic_state_override.max_slots > 0 || elastic_state_override.spill_lent_bytes > 0) {
            return elastic_state_override;
        }
        return {};
    }

    void reset_state() override {
        for (auto& s : slot_state_) s = {};
    }
    void set_slot_lora(int32_t slot_id, int32_t lora) override { slot_loras[slot_id] = lora; }
    bool set_loras(std::span<const std::pair<std::filesystem::path, float>>,
                   std::size_t reserved_bytes) override {
        reserved_vram_bytes = reserved_bytes;
        return can_set_loras;
    }
    bool can_set_loras = false;
    std::size_t reserved_vram_bytes = 0;
    void reset_slot(int32_t slot_id) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)] = {};
        }
    }
    void recover() override { ++recover_calls; }
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < slot_state_.size()) {
            slot_state_[static_cast<std::size_t>(slot_id)].pages.assign(page_ids.begin(), page_ids.end());
        }
    }
    void copy_slot(models::SlotRef dst, models::SlotRef src) override {
        if (on_copy_slot) on_copy_slot(dst, src);
        const int di = dst.kind == models::SlotKind::active ? dst.id : spec_.max_slots + dst.id;
        const int si = src.kind == models::SlotKind::active ? src.id : spec_.max_slots + src.id;
        slot_state_[static_cast<std::size_t>(di)] = slot_state_[static_cast<std::size_t>(si)];
        ++copy_slot_calls;
    }
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history) override {
        if (on_set_slot_modifiers) on_set_slot_modifiers(slot_id, sampling, history);
    }
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override {
        SEPPIA_TEST_EQ(dst_pages.size(), src_pages.size());
        if (fail_page_copy) throw std::runtime_error("injected tail copy failure");
        if (on_copy_kv_pages) on_copy_kv_pages(dst_pages, src_pages);
        ++copy_kv_pages_calls;
        copied_kv_page_count += static_cast<int>(dst_pages.size());
    }
    void invalidate_kv_pages(std::span<const int32_t> page_ids) override {
        if (on_invalidate_kv_pages) on_invalidate_kv_pages(page_ids);
    }
    int slot_pos(models::SlotRef ref) const {
        const int idx = ref.kind == models::SlotKind::active ? ref.id : spec_.max_slots + ref.id;
        return slot_state_[static_cast<std::size_t>(idx)].pos;
    }

    struct RecordedPrefillItem {
        int32_t slot_id = -1;
        int start_pos = 0;
        int tokens = 0;
        bool wants_logits = false;
        bool record_taps = false;
    };

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        ++prefill_calls;
        draft_prompt_pending = false;
        if (on_prefill) on_prefill(req);
        if (prefill_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(prefill_delay_ms));
        }
        if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
            auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
            if (!req.tokens.empty()) {
                if (req.start_pos == 0) st.tag = req.tokens[0];
                st.last_tok = req.tokens.back();
                st.pos = req.start_pos + static_cast<int>(req.tokens.size());
                if (drafter != nullptr) {
                    drafter->observe_slot(req.slot_id, req.start_pos, req.tokens, nullptr, nullptr);
                    draft_prompt_pending = (req.slot_id == 0);
                }
            }
        }
        return models::PrefillResult{
            .last_logits_dev =
                (req.wants_logits && allow_solo_logits_override) ? &dummy_logit_ : nullptr,
            .processed_tokens = static_cast<int>(req.tokens.size()),
            .cancelled = false,
        };
    }

    std::vector<models::PrefillResult> prefill_batch(std::span<const models::PrefillRequest> reqs,
                                                     draft::Drafter* drafter) override {
        ++prefill_batch_calls;
        std::vector<RecordedPrefillItem> rec;
        rec.reserve(reqs.size());
        std::vector<models::PrefillResult> out;
        out.reserve(reqs.size());
        for (const models::PrefillRequest& req : reqs) {
            rec.push_back(RecordedPrefillItem{
                .slot_id = req.slot_id,
                .start_pos = req.start_pos,
                .tokens = static_cast<int>(req.tokens.size()),
                .wants_logits = req.wants_logits,
                .record_taps = req.record_taps,
            });
            if (req.slot_id >= 0 && static_cast<std::size_t>(req.slot_id) < slot_state_.size()) {
                auto& st = slot_state_[static_cast<std::size_t>(req.slot_id)];
                if (!req.tokens.empty()) {
                    if (req.start_pos == 0) st.tag = req.tokens[0];
                    st.last_tok = req.tokens.back();
                    st.pos = req.start_pos + static_cast<int>(req.tokens.size());
                    if (drafter != nullptr) {
                        drafter->observe_slot(req.slot_id, req.start_pos, req.tokens, nullptr,
                                              nullptr);
                    }
                }
            }
            out.push_back(models::PrefillResult{
                .last_logits_dev = req.wants_logits ? &dummy_logit_ : nullptr,
                .processed_tokens = static_cast<int>(req.tokens.size()),
                .cancelled = false,
            });
        }
        {
            std::lock_guard<std::mutex> lock(record_mu_);
            recorded_batches.push_back(std::move(rec));
        }
        if (on_prefill_batch) on_prefill_batch(reqs, out);
        return out;
    }

    models::SlotSampleResult sample_slot_logits(int32_t slot_id,
                                                const models::SlotSampling& sampling,
                                                const uint32_t* /*bitmask_host*/,
                                                int /*bitmask_stride_words*/) override {
        draft_prompt_pending = false;
        if (on_sample_slot_logits) on_sample_slot_logits(slot_id, sampling);
        {
            std::lock_guard<std::mutex> lock(record_mu_);
            sampled_slots.push_back(slot_id);
        }
        const auto& st = slot_state_[static_cast<std::size_t>(slot_id)];
        if (poison_tag != 0 && st.tag == poison_tag) {
            return models::SlotSampleResult{-1, models::SlotError::invalid_logits, std::nullopt};
        }
        int32_t tok = sampling.forced_token_id >= 0 ? sampling.forced_token_id
                                                    : ((st.tag * 10 + st.pos) % 900 + 1);
        std::optional<TokenLogprob> lp;
        if (sampling.want_logprobs || sampling.logprobs_top_k > 0) {
            lp = TokenLogprob{.token_id = tok, .logprob = -0.25f, .top = {}};
        }
        return models::SlotSampleResult{tok, models::SlotError::none, std::move(lp)};
    }

    models::SlotSampleResult sample_logits_row(int32_t slot_id, const float* /*logits_dev*/,
                                               int64_t /*logits_stride_elems*/, int row_idx,
                                               const models::SlotSampling& sampling,
                                               const uint32_t* bitmask_host,
                                               int bitmask_stride_words) override {
        ++sample_logits_row_calls;
        models::SlotSampleResult res{1, models::SlotError::none, std::nullopt};
        if (on_sample_logits_row) {
            res = on_sample_logits_row(slot_id, row_idx, sampling, bitmask_host,
                                       bitmask_stride_words);
        } else if (bitmask_host != nullptr && bitmask_stride_words > 0) {
            for (int w = 0; w < bitmask_stride_words; ++w) {
                const uint32_t word = bitmask_host[w];
                if (word != 0u) {
                    for (int b = 0; b < 32; ++b) {
                        if ((word & (uint32_t{1} << b)) != 0u) {
                            res.token_id = w * 32 + b;
                            w = bitmask_stride_words;
                            break;
                        }
                    }
                }
            }
        }
        if (!sampled_out_.empty()) sampled_out_[0] = res.token_id;
        logprobs_out_.clear();
        return res;
    }

    models::BatchResult step_batch(const models::BatchRequest& req) override {
        ++batch_steps;
        draft_prompt_pending = false;
        const int batch_rows =
            req.verify_bucket_rows > 0 ? req.verify_bucket_rows : req.bucket_slots;
        const int max_rows = std::max(spec_.max_slots, spec_.max_spec_verify_rows);
        SEPPIA_TEST_CHECK(req.bucket_slots >= 1 && req.bucket_slots <= spec_.max_slots &&
                          req.active_slots >= 0 && req.active_slots <= req.bucket_slots &&
                          batch_rows >= req.bucket_slots && batch_rows <= max_rows);
        if (req.active_slots > max_observed_active_slots) {
            max_observed_active_slots = req.active_slots;
        }
        if (on_step_batch) on_step_batch(req);
        if (req.is_spec_verify()) ++spec_verify_steps;
        sampled_out_.assign(static_cast<std::size_t>(req.total_rows), 0);
        accepted_out_.assign(static_cast<std::size_t>(req.active_slots), 0);
        errors_out_.assign(static_cast<std::size_t>(req.active_slots), models::SlotError::none);
        logprobs_out_.clear();
        bool any_lp = false;
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& ss = req.sampling[static_cast<std::size_t>(b)];
            if (ss.want_logprobs || ss.logprobs_top_k > 0) {
                any_lp = true;
                break;
            }
        }
        if (any_lp) logprobs_out_.resize(static_cast<std::size_t>(req.active_slots));

        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            auto& st = slot_state_[static_cast<std::size_t>(si.slot_id)];
            if (poison_tag != 0 && st.tag == poison_tag && si.seq_tokens >= poison_at_pos) {
                errors_out_[static_cast<std::size_t>(b)] = models::SlotError::invalid_logits;
                accepted_out_[static_cast<std::size_t>(b)] = 0;
                continue;
            }
            const int n_rows = 1 + si.draft_tokens;
            const int draft_base = si.offset_rows - b;
            const auto& slot_samp = req.sampling[static_cast<std::size_t>(b)];
            int emitted = 0;
            for (int r = 0; r < n_rows; ++r) {
                int32_t next_tok = (st.tag * 10 + si.seq_tokens + 1 + r) % 900 + 1;
                if (r == 0 && slot_samp.forced_token_id >= 0) {
                    next_tok = slot_samp.forced_token_id;
                } else if (r == 0 && slot_samp.has_bitmask && req.bitmasks_host != nullptr &&
                           req.bitmask_stride_words > 0) {
                    const uint32_t* row_bm =
                        req.bitmasks_host +
                        static_cast<std::size_t>(b) *
                            static_cast<std::size_t>(req.bitmask_stride_words);
                    for (int w = 0; w < req.bitmask_stride_words; ++w) {
                        if (row_bm[w] != 0u) {
                            for (int bit = 0; bit < 32; ++bit) {
                                if ((row_bm[w] & (uint32_t{1} << bit)) != 0u) {
                                    next_tok = w * 32 + bit;
                                    w = req.bitmask_stride_words;
                                    break;
                                }
                            }
                        }
                    }
                }
                sampled_out_[static_cast<std::size_t>(si.offset_rows + r)] = next_tok;
                emitted = r + 1;
                if (r < si.draft_tokens) {
                    const bool dev_match =
                        req.dev_drafts.tokens_dev != nullptr &&
                        req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)] >= 0;
                    if (!dev_match) {
                        const int32_t draft_tok =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + r)];
                        if (draft_tok != next_tok) break;
                    }
                }
            }
            accepted_out_[static_cast<std::size_t>(b)] = emitted;
            if (any_lp && emitted > 0) {
                const auto& ss = req.sampling[static_cast<std::size_t>(b)];
                if (ss.want_logprobs || ss.logprobs_top_k > 0) {
                    logprobs_out_[static_cast<std::size_t>(b)] = TokenLogprob{
                        .token_id = sampled_out_[static_cast<std::size_t>(si.offset_rows)],
                        .logprob = -0.25f,
                        .top = {},
                    };
                }
            }
            st.pos = si.seq_tokens + 1 + emitted;
        }

        return models::BatchResult{
            .sampled_tokens = sampled_out_,
            .slot_accepted_tokens = accepted_out_,
            .slot_errors = errors_out_,
            .logprobs = logprobs_out_,
            .verified_taps_bf16_dev = nullptr,
            .tap_row_stride_elems = 0,
            .logits_dev = &dummy_logit_,
            .logits_row_stride_elems = cfg_.vocab_size,
            .was_graph_capture = false,
        };
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logit_; }
    const float* run_step_eager(int) override { return &dummy_logit_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t, int) override { return &dummy_logit_; }
    models::SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t> prompt_ids,
                                      const models::SpecRoundHook* hook) override {
        ++solo_spec_calls;
        if (on_run_spec_decode) {
            return on_run_spec_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                      stop_ids, drafter, on_tokens, cancel, prompt_ids, hook);
        }
        models::SpecStats st{};
        auto& s0 = slot_state_[0];
        int pos = start_pos;
        int gen = 0;
        bool hit_stop = false;
        while (gen < max_new_tokens) {
            if (cancel.is_requested()) {
                st.finish = FinishReason::cancelled;
                break;
            }
            if (poison_tag != 0 && s0.tag == poison_tag && pos >= poison_at_pos) {
                throw std::runtime_error("FakeBatchRuntime: poisoned solo spec decode");
            }
            const int step = std::min(3, max_new_tokens - gen);
            const int capacity = std::max(step, solo_verify_capacity);
            if (hook != nullptr && hook->before_round && !hook->before_round(pos, capacity)) {
                st.finish = FinishReason::length;
                break;
            }
            std::vector<int32_t> batch;
            for (int k = 0; k < step; ++k) {
                int32_t tok = (gen + k < static_cast<int>(sampling.forced.size()))
                                  ? sampling.forced[static_cast<std::size_t>(gen + k)]
                                  : ((s0.tag * 10 + pos + k) % 900 + 1);
                if (sampling.constraint != nullptr) {
                    if (sampling.constraint->is_active()) {
                        std::vector<uint32_t> bm(
                            static_cast<std::size_t>(kernels::head::bitmask_words(cfg_.vocab_size)),
                            0u);
                        if (sampling.constraint->fill_bitmask(bm.data(),
                                                              static_cast<int>(bm.size()))) {
                            for (std::size_t w = 0; w < bm.size(); ++w) {
                                if (bm[w] != 0u) {
                                    for (int b = 0; b < 32; ++b) {
                                        if ((bm[w] & (uint32_t{1} << b)) != 0u) {
                                            tok = static_cast<int32_t>(w * 32u +
                                                                       static_cast<std::size_t>(b));
                                            w = bm.size();
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    sampling.constraint->accept(tok);
                    sampling.constraint->commit();
                }
                batch.push_back(tok);
                if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) {
                    hit_stop = true;
                    break;
                }
            }
            const int emitted = static_cast<int>(batch.size());
            const bool keep = on_tokens(batch);
            pos += emitted;
            gen += emitted;
            s0.pos = pos;
            st.generated_tokens = gen;
            st.accepted_tokens += std::max(0, emitted - 1);
            ++st.rounds;
            if (hit_stop) {
                st.finish = FinishReason::stop;
                break;
            }
            if (hook != nullptr && hook->after_round && !hook->after_round(pos, batch)) {
                st.finish = FinishReason::cancelled;
                break;
            }
            if (!keep) {
                st.finish = FinishReason::cancelled;
                break;
            }
        }
        if (!hit_stop && gen >= max_new_tokens && st.finish == FinishReason::stop) {
            st.finish = FinishReason::length;
        }
        return st;
    }
    void copy_logits_to_host(const float*, std::span<float> out) const override {
        std::fill(out.begin(), out.end(), 0.0f);
    }

    bool supports_logprobs() const noexcept override { return supports_logprobs_override; }
    bool supports_sliced_vision() const noexcept override {
        return supports_sliced_vision_override;
    }
    SpillStats spill_stats() const noexcept override { return spill_stats_override; }
    bool supports_paged_solo_spec() const noexcept override {
        return supports_paged_solo_spec_override;
    }
    bool has_vision_override = false;
    bool supports_sliced_vision_override = true;
    SpillStats spill_stats_override{};
    bool allow_solo_logits_override = true;
    bool supports_paged_solo_spec_override = false;
    int solo_spec_calls = 0;
    int solo_verify_capacity = 0;
    std::function<models::SpecStats(const float*, int, int, const Sampling&,
                                    std::span<const int32_t>, draft::Drafter&,
                                    const std::function<bool(std::span<const int32_t>)>&,
                                    CancelToken, std::span<const int32_t>,
                                    const models::SpecRoundHook*)>
        on_run_spec_decode;
    bool supports_logprobs_override = false;
    bool draft_prompt_pending = false;
    int draft_prompt_joins = 0;
    int32_t poison_tag = 0;
    int poison_at_pos = 0;
    int prefill_delay_ms = 0;
    int prefill_calls = 0;
    int prefill_batch_calls = 0;
    int batch_steps = 0;
    int spec_verify_steps = 0;
    int copy_slot_calls = 0;
    int copy_kv_pages_calls = 0;
    bool fail_page_copy = false;
    int copied_kv_page_count = 0;
    kv::Format kv_format_override = kv::Format::fp8;
    int max_observed_active_slots = 0;
    int init_batch_pool_calls = 0;
    std::atomic<int> recover_calls{0};
    std::atomic<int> sample_logits_row_calls{0};
    std::function<models::SlotSampleResult(int32_t, int, const models::SlotSampling&,
                                           const uint32_t*, int)>
        on_sample_logits_row;
    std::size_t finalize_reserve_override = 0;
    std::function<void(const models::PrefillRequest&)> on_prefill;
    std::map<int32_t, int32_t> slot_loras;
    std::function<void(std::span<const models::PrefillRequest>, std::span<models::PrefillResult>)>
        on_prefill_batch;
    std::function<void(int32_t, const models::SlotSampling&)> on_sample_slot_logits;
    std::function<void(const models::BatchRequest&)> on_step_batch;
    std::function<void(int)> on_grow_kv;
    std::function<void(int)> on_shrink_kv;
    int grow_kv_pages_cap = 0;
    std::function<bool(int)> allow_kv_growth;
    std::atomic<int> grow_kv_pages_calls{0};
    std::atomic<int> shrink_kv_pages_calls{0};
    std::atomic<int> shrink_release_to_driver_calls{0};
    std::atomic<int> clear_caches_calls{0};
    models::ElasticCacheState elastic_state_override{};
    std::size_t vision_scratch_override_bytes = 0;
    std::function<std::vector<int32_t>(models::SlotRef)> on_pack_slot_metadata;
    std::function<void(models::SlotRef, std::span<const int32_t>)> on_unpack_slot_metadata;
    std::function<void(models::SlotRef, models::SlotRef)> on_copy_slot;
    std::function<void(std::span<const int32_t>, std::span<const int32_t>)> on_copy_kv_pages;
    std::function<void(std::span<const int32_t>)> on_invalidate_kv_pages;
    std::function<void(int32_t, const Sampling&, std::span<const int32_t>)> on_set_slot_modifiers;
    std::mutex record_mu_;
    std::vector<std::vector<RecordedPrefillItem>> recorded_batches;
    std::vector<int32_t> sampled_slots;

  private:
    struct SlotState {
        int32_t tag = 0;
        int32_t last_tok = 0;
        int pos = 0;
        std::vector<int32_t> pages;
    };

    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    models::BatchSpec spec_{};
    int max_ctx_ = 4096;
    draft::Drafter* drafter_ = nullptr;
    std::array<int, 2> widths_{1, 4};
    std::vector<SlotState> slot_state_;
    std::vector<int32_t> sampled_out_;
    std::vector<int32_t> accepted_out_;
    std::vector<models::SlotError> errors_out_;
    std::vector<TokenLogprob> logprobs_out_;
    float dummy_logit_ = 0.0f;
};

class FakeMultiSlotDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xABCDULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    draft::SlotCaps slot_caps() const noexcept override { return caps_override; }
    void init_slots(int neural_slots, int suffix_slots, Stream) override {
        ++init_slots_calls;
        last_neural_slots = neural_slots;
        last_suffix_slots = suffix_slots;
        tags_.assign(static_cast<std::size_t>(std::max(1, neural_slots)), 0);
    }
    void reset_slot(int32_t slot_id, Stream) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = 0;
        }
    }
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        if (start_pos == 0 && !tokens.empty() && slot_id >= 0 &&
            static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = tokens[0];
        }
    }
    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        if (on_propose) on_propose(source);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& ps = slots[i];
            const int32_t tag =
                (ps.slot_id >= 0 && static_cast<std::size_t>(ps.slot_id) < tags_.size())
                    ? tags_[static_cast<std::size_t>(ps.slot_id)]
                    : 0;
            const int k = std::min(ps.max_draft_tokens, 2);
            out_counts[i] = k;
            for (int j = 0; j < k; ++j) {
                out_tokens[i * static_cast<std::size_t>(slot_stride_tokens) +
                           static_cast<std::size_t>(j)] = (tag * 10 + ps.token_pos + 1 + j) % 900 + 1;
                out_confs[i * static_cast<std::size_t>(slot_stride_tokens) +
                          static_cast<std::size_t>(j)] = 1.0f;
            }
        }
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

    draft::SlotCaps caps_override{32, 64, 3};
    std::function<void(draft::Source)> on_propose;
    int init_slots_calls = 0;
    int last_neural_slots = 0;
    int last_suffix_slots = 0;

  private:
    std::vector<int32_t> tags_;
};

void test_select_head_path_crossover() {
    using namespace seppia::models;
    HeadQuery q{};
    q.m = 1;
    q.top_k = 1;
    q.pruned_max_m = 8;
    q.pruned_max_k = 64;
    q.has_pruned = true;
    q.has_s8tc_q6k = true;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::pruned_argmax);

    q.m = 16;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::s8tc_q6k_topk);

    q.has_s8tc_q6k = false;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::dense_logits);

    q.m = 1;
    q.top_k = 32;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::pruned_topk);

    q.top_k = 0;
    SEPPIA_TEST_CHECK(select_head_path(q) == HeadPath::dense_logits);
}

void test_plan_pure_functions() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.max_slots = 64;
    spec.recommended_max_slots = 32;
    spec.kv_page_bytes = 64u * 1024u;
    spec.slot_state_bytes = 4u * 1024u * 1024u;
    spec.checkpoint_bytes = 4u * 1024u * 1024u;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;
    spec.spec_verify_row_bytes = 2u * 1024u * 1024u;

    testing::PoolCase in{};
    in.spec = spec;
    in.draft_caps = draft::SlotCaps{32, 64, 3};
    in.requested_max_batch_slots = 32;
    in.target_ctx_tokens = 4096;
    in.free_vram_bytes = std::size_t{4} << 30;
    in.host_ram_available_bytes = std::size_t{8} << 30;
    in.use_multi_slot_spec = true;

    const auto res = testing::resolve(in);
    SEPPIA_TEST_EQ(res.max_slots, 32);
    SEPPIA_TEST_CHECK(res.reserved_kv_pages >= 256);
    SEPPIA_TEST_CHECK(res.max_spec_verify_rows > 0);
    SEPPIA_TEST_CHECK(res.neural_slots > 0);
    SEPPIA_TEST_CHECK(res.suffix_slots == 32);

    in.free_vram_bytes = std::size_t{340} << 20;
    const auto tight = testing::resolve(in);
    SEPPIA_TEST_CHECK(tight.max_slots <= 8);

    plan::ChunkInput ci{};
    ci.start_pos = 0;
    ci.prompt_tokens = 4096;
    ci.prefill_chunk_tokens = 2048;
    ci.active_decode_slots = 2;
    ci.itl_target_ms = 20;
    ci.measured_prefill_tok_s = 20000.0;
    const int chunk = plan::chunk_tokens(ci);
    SEPPIA_TEST_CHECK(chunk >= 128 && chunk <= 512);

    SEPPIA_TEST_CHECK(plan::should_yield(4096, 128, 0));
    SEPPIA_TEST_CHECK(plan::should_yield(4096, 128, 1));
    SEPPIA_TEST_CHECK(!plan::should_yield(4096, 128, 2));
    SEPPIA_TEST_CHECK(!plan::should_yield(256, 128, 0));

    const std::array<KvSlotSnapshot, 3> snaps{{
        {0, 10, 1, 8},
        {1, 11, 5, 4},
        {2, 12, 3, 6},
    }};
    SEPPIA_TEST_EQ(plan::victim(snaps), 1);

    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    const std::vector<int32_t> gen = {5, 6, 7};
    SEPPIA_TEST_CHECK((plan::resume_penalties(prompt, gen, 2) == std::vector<int32_t>{6, 7}));
    SEPPIA_TEST_CHECK((plan::resume_penalties(prompt, gen, 0) == std::vector<int32_t>{5, 6, 7}));
    SEPPIA_TEST_CHECK(
        (plan::resume_penalties(prompt, gen, -1) == std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}));

    std::array<bool, 8> occ{};
    SEPPIA_TEST_EQ(plan::slot(8, occ), 0);
    occ[0] = true;
    SEPPIA_TEST_EQ(plan::slot(8, occ), 1);
    occ[0] = false;
    occ[1] = true;
    SEPPIA_TEST_EQ(plan::slot(8, occ), 0);
    occ.fill(true);
    SEPPIA_TEST_EQ(plan::slot(8, occ), -1);
}

void test_loop_concurrent_c8_and_spec_verify() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({8, 256, 256, 0, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;

    engine::Loop loop(runtime, &drafter, nullptr, cfg);

    constexpr int k_clients = 8;
    constexpr int k_gen = 24;
    std::vector<std::thread> threads;
    std::vector<std::vector<int32_t>> outputs(k_clients);
    std::vector<GenerateStats> stats(k_clients);

    for (int i = 0; i < k_clients; ++i) {
        threads.emplace_back([&, i] {
            std::vector<int32_t> ids(32);
            for (int k = 0; k < 32; ++k) ids[static_cast<std::size_t>(k)] = (i + 1) * 10 + k;
            Prompt p{};
            p.ids = ids;
            Sampling s{};
            s.temperature = 0.0f;
            stats[static_cast<std::size_t>(i)] = loop.generate(
                p, k_gen, s, {},
                [&, i](std::span<const int32_t> toks) {
                    outputs[static_cast<std::size_t>(i)].insert(
                        outputs[static_cast<std::size_t>(i)].end(), toks.begin(), toks.end());
                    return true;
                });
        });
    }
    for (auto& t : threads) t.join();

    for (int i = 0; i < k_clients; ++i) {
        const auto& out = outputs[static_cast<std::size_t>(i)];
        SEPPIA_TEST_EQ(static_cast<int>(out.size()), k_gen);
        const int32_t tag = (i + 1) * 10;
        for (int k = 0; k < k_gen; ++k) {
            const int32_t expected = (tag * 10 + 32 + k) % 900 + 1;
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(k)], expected);
        }
    }
    SEPPIA_TEST_CHECK(runtime.batch_steps > 0);
    SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
}

void test_loop_slot_error_isolation_and_preemption() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 64, 64, 0, 0});
    runtime.poison_tag = 22;
    runtime.poison_at_pos = 34;

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = false;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::atomic<bool> poison_threw{false};
    std::vector<int32_t> healthy_out;

    std::thread t_poison([&] {
        try {
            std::vector<int32_t> ids(32, 22);
            Prompt p{};
            p.ids = ids;
            (void)loop.generate(p, 16, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
        } catch (const std::exception&) {
            poison_threw.store(true);
        }
    });

    std::thread t_healthy([&] {
        std::vector<int32_t> ids(32, 33);
        Prompt p{};
        p.ids = ids;
        (void)loop.generate(p, 16, Sampling{}, {}, [&](std::span<const int32_t> toks) {
            healthy_out.insert(healthy_out.end(), toks.begin(), toks.end());
            return true;
        });
    });

    t_poison.join();
    t_healthy.join();
    SEPPIA_TEST_CHECK(poison_threw.load());
    SEPPIA_TEST_EQ(healthy_out.size(), std::size_t{16});
}

void test_loop_checkpoint_warm_and_clear_caches() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 64, 64, 2, 0});

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::vector<int32_t> prefix(32);
    for (int i = 0; i < 32; ++i) prefix[static_cast<std::size_t>(i)] = 50 + i;
    const WarmStats ws = loop.warm_prefix(prefix);
    SEPPIA_TEST_EQ(ws.prefix_tokens, 32);

    std::vector<int32_t> q = prefix;
    q.push_back(99);
    Prompt p{};
    p.ids = q;
    int reused = -1;
    (void)loop.generate(
        p, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, {},
        [&](int r, int) { reused = r; });
    SEPPIA_TEST_EQ(reused, 32);
    SEPPIA_TEST_CHECK(runtime.copy_slot_calls >= 2);

    loop.clear_caches();
    reused = -1;
    (void)loop.generate(
        p, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; }, {},
        [&](int r, int) { reused = r; });
    SEPPIA_TEST_EQ(reused, 0);
}

models::BatchSpec make_qwen4_capability_spec() noexcept {
    constexpr std::size_t k_kib = std::size_t{1} << 10;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 64;
    spec.recommended_max_slots = 32;
    spec.max_kv_pages = 0;
    spec.mapped_kv_pages = 0;
    spec.checkpoint_slots = 32;
    spec.kv_page_bytes = 165u * k_kib;
    spec.slot_state_bytes = 64u * k_mib;
    spec.checkpoint_bytes = 63u * k_mib;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;
    spec.spec_verify_row_bytes = 2200u * k_kib;
    return spec;
}

void test_plan_pool_24g_and_32g_qwen4_footprints() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr int k_ctx_140k = 140000;
    constexpr int k_pages_140k = (k_ctx_140k + 15) / 16;

    const models::BatchSpec q4_spec = make_qwen4_capability_spec();
    const draft::SlotCaps dflash2_caps{8, 0, 10u * k_mib};
    const std::size_t vram_floor = 550u * k_mib;
    const std::size_t finalize_reserve = 384u * k_mib;

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 3584u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const auto r4090 = testing::resolve(in);
        SEPPIA_TEST_CHECK(r4090.max_slots >= 8);
        SEPPIA_TEST_EQ(r4090.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(r4090.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(r4090.checkpoint_slots >= 1);
        SEPPIA_TEST_CHECK(r4090.max_spec_verify_rows >= 48);
        SEPPIA_TEST_CHECK(r4090.max_spec_verify_rows <= draft::k_batch_max_verify_rows);
        SEPPIA_TEST_EQ(r4090.neural_slots, 8);

        const std::size_t used =
            static_cast<std::size_t>(r4090.initial_kv_pages) * q4_spec.kv_page_bytes +
            static_cast<std::size_t>(r4090.max_slots - 1) * q4_spec.slot_state_bytes +
            static_cast<std::size_t>(r4090.checkpoint_slots) * q4_spec.checkpoint_bytes +
            static_cast<std::size_t>(r4090.max_spec_verify_rows) * q4_spec.spec_verify_row_bytes +
            static_cast<std::size_t>(r4090.neural_slots - 1) * dflash2_caps.neural_slot_bytes;
        SEPPIA_TEST_CHECK(used <= in.free_vram_bytes - in.vram_reserve_bytes);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 4378u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const auto r3090 = testing::resolve(in);
        SEPPIA_TEST_CHECK(r3090.max_slots >= 12);
        SEPPIA_TEST_CHECK(r3090.max_spec_verify_rows >= 48);
        SEPPIA_TEST_CHECK(r3090.max_spec_verify_rows <= draft::k_batch_max_verify_rows);
        SEPPIA_TEST_EQ(r3090.neural_slots, 8);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 11776u * k_mib;
        in.vram_reserve_bytes = 700u * k_mib + finalize_reserve;
        in.host_ram_available_bytes = std::size_t{64} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const auto r5090 = testing::resolve(in);
        SEPPIA_TEST_EQ(r5090.max_slots, 32);
        SEPPIA_TEST_EQ(r5090.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(r5090.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(r5090.checkpoint_slots >= 8);
        SEPPIA_TEST_EQ(r5090.max_spec_verify_rows, draft::k_batch_max_verify_rows);
        SEPPIA_TEST_EQ(r5090.neural_slots, 8);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 32;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = 2500u * k_mib;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.kv_grow = false;
        in.use_multi_slot_spec = true;

        const auto fixed = testing::resolve(in);
        SEPPIA_TEST_EQ(fixed.reserved_kv_pages, k_pages_140k);
        SEPPIA_TEST_EQ(fixed.initial_kv_pages, k_pages_140k);
        SEPPIA_TEST_CHECK(fixed.max_slots >= 2 && fixed.max_slots < 32);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = dflash2_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx_140k;
        in.free_vram_bytes = vram_floor + finalize_reserve;
        in.vram_reserve_bytes = vram_floor + finalize_reserve;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const auto zero_avail = testing::resolve(in);
        SEPPIA_TEST_EQ(zero_avail.max_slots, 0);
        SEPPIA_TEST_EQ(zero_avail.checkpoint_slots, 0);
        SEPPIA_TEST_EQ(zero_avail.max_spec_verify_rows, 0);
        SEPPIA_TEST_EQ(zero_avail.reserved_kv_pages, 0);
        SEPPIA_TEST_EQ(zero_avail.initial_kv_pages, 0);

        in.kv_grow = false;
        const auto zero_fixed = testing::resolve(in);
        SEPPIA_TEST_EQ(zero_fixed.max_slots, 0);
        SEPPIA_TEST_EQ(zero_fixed.reserved_kv_pages, 0);
        SEPPIA_TEST_EQ(zero_fixed.initial_kv_pages, 0);
    }
}

void test_tight_vram_checkpoint_slots_bind_pool_never_throws() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr int k_ctx_tokens = 16384;

    for (const models::ArchFamily fam :
         {models::ArchFamily::qwen4, models::ArchFamily::qwen35, models::ArchFamily::nemochonk,
          models::ArchFamily::inkling2}) {
        const models::Family* f = models::find_family(fam);
        SEPPIA_TEST_CHECK(f != nullptr);
        SEPPIA_TEST_EQ(f->caps.batch.checkpoint_slots, models::k_max_checkpoint_slots);
        SEPPIA_TEST_EQ(f->caps.batch.max_spec_verify_rows, models::k_max_spec_verify_rows);
    }

    models::BatchSpec spec = make_qwen4_capability_spec();
    spec.checkpoint_slots = models::k_max_checkpoint_slots;
    spec.checkpoint_bytes = 64u * k_mib;
    spec.slot_state_bytes = 64u * k_mib;
    spec.kv_page_bytes = 128u * std::size_t{1024};
    spec.spec_verify_row_bytes = 2u * k_mib;

    const std::size_t reserve = 512u * k_mib;
    const std::size_t kv_bytes = static_cast<std::size_t>(k_ctx_tokens / 16) * spec.kv_page_bytes;

    auto run_tier = [&](std::size_t extra_vram_bytes, int min_ckpt, int max_ckpt) {
        testing::PoolCase in{};
        in.spec = spec;
        in.requested_max_batch_slots = 1;
        in.requested_checkpoint_slots = models::k_max_checkpoint_slots;
        in.target_ctx_tokens = k_ctx_tokens;
        in.free_vram_bytes = reserve + kv_bytes + extra_vram_bytes;
        in.vram_reserve_bytes = reserve;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = false;
        in.use_multi_slot_spec = false;

        const models::PoolConfig planned = testing::resolve(in);
        SEPPIA_TEST_EQ(planned.max_slots, 1);
        SEPPIA_TEST_CHECK(planned.checkpoint_slots >= min_ckpt &&
                          planned.checkpoint_slots <= max_ckpt);

        FakeBatchRuntime runtime(spec, k_ctx_tokens);
        plan::bind_pool(runtime, nullptr, planned);
        plan::validate_bound_pool(runtime, nullptr, planned);
        SEPPIA_TEST_EQ(runtime.batch_spec().checkpoint_slots, planned.checkpoint_slots);
    };

    run_tier(std::size_t{8} << 30, models::k_max_checkpoint_slots, models::k_max_checkpoint_slots);
    run_tier(4u * spec.checkpoint_bytes, 1, 4);
    run_tier(32u * k_mib, 0, 0);
}

void test_init_runtime_pool_single_shot_no_poison() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr int k_ctx_140k = 140000;
    constexpr int k_pages_140k = (k_ctx_140k + 15) / 16;

    FakeBatchRuntime runtime(make_qwen4_capability_spec(), k_ctx_140k);
    runtime.finalize_reserve_override = 384u * k_mib;
    FakeMultiSlotDrafter drafter;
    drafter.caps_override = draft::SlotCaps{8, 0, 10u * k_mib};
    runtime.bind_drafter(&drafter);

    gpu::MemoryPlan layout{};
    layout.fitted_ctx_tokens = k_ctx_140k;
    layout.kv_reserved_pages = k_pages_140k;
    layout.kv_initial_mapped_pages = 512;
    Options options{};
    const auto choose = [&] {
        return plan::target_pool(make_qwen4_capability_spec(), drafter.slot_caps(), layout,
                                 options, 4096);
    };
    const auto first = choose();
    SEPPIA_TEST_EQ(first.max_slots, 2);
    SEPPIA_TEST_EQ(first.checkpoint_slots, 1);
    SEPPIA_TEST_EQ(first.max_spec_verify_rows, draft::k_batch_max_verify_rows);
    SEPPIA_TEST_EQ(first.neural_slots, 2);
    SEPPIA_TEST_EQ(first.prefill_chunk_tokens, 4096);
    options.max_batch_slots = 8;
    const auto pool = choose();
    plan::bind_pool(runtime, &drafter, pool);
    SEPPIA_TEST_EQ(runtime.init_batch_pool_calls, 1);
    SEPPIA_TEST_EQ(runtime.batch_spec().max_slots, 8);
    SEPPIA_TEST_EQ(runtime.batch_spec().checkpoint_slots, 1);
    SEPPIA_TEST_EQ(runtime.batch_spec().max_spec_verify_rows, draft::k_batch_max_verify_rows);
    SEPPIA_TEST_EQ(runtime.batch_spec().max_kv_pages, k_pages_140k);
    SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 512);
    SEPPIA_TEST_EQ(drafter.init_slots_calls, 1);
    SEPPIA_TEST_EQ(drafter.last_neural_slots, 8);

    options.checkpoint_slots = 0;
    SEPPIA_TEST_EQ(choose().checkpoint_slots, 0);
    options.checkpoint_slots = 8;
    options.cache_isolation = tier::CacheIsolation::off;
    SEPPIA_TEST_EQ(choose().checkpoint_slots, 0);
    FakeBatchRuntime poisoned(make_qwen4_capability_spec(), k_ctx_140k);
    models::PoolConfig single_pool{};
    single_pool.max_slots = 1;
    single_pool.reserved_kv_pages = k_pages_140k;
    single_pool.initial_kv_pages = k_pages_140k;
    poisoned.init_batch_pool(single_pool);
    SEPPIA_TEST_THROWS(plan::bind_pool(poisoned, &drafter, pool), std::logic_error);
    SEPPIA_TEST_EQ(poisoned.init_batch_pool_calls, 1);
    runtime.grow_kv_pages(pool.initial_kv_pages + 1);
    {
        bool threw = false;
        try {
            plan::validate_bound_pool(runtime, &drafter, pool);
        } catch (const std::logic_error& e) {
            threw = true;
            const std::string msg(e.what());
            SEPPIA_TEST_CHECK(msg.find("bound capacity differs from selected pool") !=
                              std::string::npos);
            SEPPIA_TEST_CHECK(
                msg.find("mapped_kv=" + std::to_string(pool.initial_kv_pages + 1) + "/" +
                         std::to_string(pool.initial_kv_pages)) != std::string::npos);
            SEPPIA_TEST_CHECK(msg.find("verify_rows=") != std::string::npos);
            SEPPIA_TEST_CHECK(msg.find("neural=") != std::string::npos);
        }
        SEPPIA_TEST_CHECK(threw);
    }
}

void test_loop_sequential_shared_prefix_solo_and_paged_spec() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 8;
    spec.recommended_max_slots = 8;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 2;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({8, 256, 256, 2, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(8, 8, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    std::vector<int32_t> p1(35);
    for (int i = 0; i < 35; ++i) p1[static_cast<std::size_t>(i)] = 100 + i;
    std::vector<int32_t> out1;
    const GenerateStats st1 = loop.generate(
        Prompt{.ids = p1}, 64, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            out1.insert(out1.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st1.generated_tokens, 64);
    SEPPIA_TEST_EQ(out1.size(), std::size_t{64});

    std::vector<int32_t> p2(42);
    for (int i = 0; i < 16; ++i) p2[static_cast<std::size_t>(i)] = p1[static_cast<std::size_t>(i)];
    for (int i = 16; i < 42; ++i) p2[static_cast<std::size_t>(i)] = 500 + i;
    std::vector<int32_t> out2;
    const GenerateStats st2 = loop.generate(
        Prompt{.ids = p2}, 128, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            out2.insert(out2.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st2.generated_tokens, 128);
    SEPPIA_TEST_EQ(out2.size(), std::size_t{128});
    SEPPIA_TEST_CHECK(runtime.batch_steps > 0);
}

struct DormantThresholdConstraint final : TokenConstraint {
    int activate_after = 3;
    int forced_tok = 77;
    int seen_accept = 0;
    int seen_commit = 0;
    bool active = false;
    int bitmask_calls = 0;

    bool is_active() const noexcept override { return active; }
    bool may_activate_mid_round() const noexcept override { return !active; }
    bool fill_bitmask(uint32_t* words, int n_words) override {
        ++bitmask_calls;
        if (!active || words == nullptr || n_words <= 0) return false;
        std::fill_n(words, n_words, 0u);
        const int wi = forced_tok / 32;
        if (wi < n_words) words[wi] = 1u << (forced_tok % 32);
        return true;
    }
    bool try_accept(int32_t /*token_id*/) override {
        ++seen_accept;
        if (seen_accept >= activate_after) active = true;
        return true;
    }
    void accept(int32_t token_id) override { (void)try_accept(token_id); }
    int checkpoint() const override { return seen_accept; }
    void rollback_to(int mark) override {
        seen_accept = mark;
        active = (seen_accept >= activate_after);
    }
    void commit() override { ++seen_commit; }
};

void test_loop_dormant_constraint_and_idle_slot0_extend() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.checkpoint_slots = 2;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 16;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 128, 128, 2, 16});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    auto tc = std::make_shared<DormantThresholdConstraint>();
    Sampling samp{};
    samp.temperature = 0.0f;
    samp.constraint = tc;

    std::vector<int32_t> p1(24);
    for (int i = 0; i < 24; ++i) p1[static_cast<std::size_t>(i)] = 10 + i;
    std::vector<int32_t> out1;
    const GenerateStats st1 = loop.generate(
        Prompt{.ids = p1}, 8, samp, {},
        [&](std::span<const int32_t> toks) {
            out1.insert(out1.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st1.generated_tokens, 8);
    SEPPIA_TEST_EQ(tc->seen_accept, 8);
    SEPPIA_TEST_EQ(tc->seen_commit, 8);
    SEPPIA_TEST_CHECK(tc->active);
    SEPPIA_TEST_CHECK(tc->bitmask_calls >= 1);
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);

    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), out1.begin(), out1.end() - 1);
    p2.push_back(901);
    p2.push_back(902);
    const GenerateStats st2 = loop.generate(
        Prompt{.ids = p2}, 4, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(st2.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(st2.reused_tokens, static_cast<int>(p1.size() + out1.size() - 1));
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);

    std::vector<int32_t> p3(20, 404);
    const GenerateStats st3 = loop.generate(
        Prompt{.ids = p3}, 4, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(st3.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(st3.reused_tokens, 0);
    loop.clear_caches();
    SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
}

void test_loop_3tier_warm_bg_park_force_park_and_restart() {
    test::TempDir tmp("engine_loop_3tier");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 64,
                                 .checkpoint_slots = 2};

    std::vector<int32_t> warm_pfx(32), turn_prompt(64);
    for (int i = 0; i < 32; ++i) warm_pfx[static_cast<std::size_t>(i)] = 200 + i;
    for (int i = 0; i < 64; ++i) turn_prompt[static_cast<std::size_t>(i)] = 500 + i;

    auto make_ops = [](tier::Store& st, std::atomic<int>& snaps, std::atomic<int>& restores) {
        engine::LoopHostOps ops{};
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                          std::optional<models::SlotRef>,
                                          std::vector<std::byte>& out) {
            ++snaps;
            out.assign(pids.size() * 64u, std::byte{0x5A});
            return !out.empty();
        };
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x5A});
            const auto id = st.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            ++restores;
            std::vector<std::byte> blob(pids.size() * 64u);
            return st.restore_bytes(id, blob);
        };
        return ops;
    };
    const engine::LoopConfig cfg{.prefill_chunk_tokens = 64,
                                 .min_park_tokens = 32,
                                 .cache_isolation = tier::CacheIsolation::tenant};
    const auto sink = [](std::span<const int32_t>) { return true; };

    {
        auto store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        runtime.supports_paged_solo_spec_override = true;
        FakeMultiSlotDrafter drafter;
        drafter.init_slots(4, 4, nullptr);
        runtime.bind_drafter(&drafter);
        std::atomic<int> snaps{0}, restores{0};
        auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, store.get(), cfg,
                                                         make_ops(*store, snaps, restores));
        engine::Loop& loop = *loop_owner;
        SEPPIA_TEST_CHECK(loop.warm_prefix(warm_pfx, 101).parked);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);

        const auto stats = loop.generate(
            Prompt{.ids = turn_prompt, .tenant_ns = 202}, 2, Sampling{}, {},
            [remaining = 2](std::span<const int32_t> tokens) mutable {
                remaining -= static_cast<int>(tokens.size());
                return remaining > 0;
            });
        SEPPIA_TEST_EQ(runtime.solo_spec_calls, 1);
        SEPPIA_TEST_EQ(stats.generated_tokens, 2);
        SEPPIA_TEST_EQ(name_of(stats.finish), "length");
        SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 2);
        SEPPIA_TEST_CHECK(snaps.load() >= 1);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
    }
    {
        auto reopened = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SEPPIA_TEST_EQ(reopened->list_entries().size(), std::size_t{2});
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        std::atomic<int> snaps{0}, restores{0};
        auto loop_owner = std::make_unique<engine::Loop>(runtime, nullptr, reopened.get(), cfg,
                                                         make_ops(*reopened, snaps, restores));
        engine::Loop& loop = *loop_owner;

        std::vector<int32_t> q_warm = warm_pfx;
        q_warm.push_back(999);
        const GenerateStats sw =
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 101}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(sw.reused_tokens, 32);
        SEPPIA_TEST_CHECK(sw.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(sw.reuse_location == tier::Location::disk);
        SEPPIA_TEST_CHECK(restores.load() >= 1);
        const GenerateStats smiss =
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 999}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(smiss.reused_tokens, 0);
        SEPPIA_TEST_CHECK(smiss.reuse == ReuseMode::none);

        std::vector<int32_t> q_turn = turn_prompt;
        q_turn.push_back(777);
        const GenerateStats st =
            loop.generate(Prompt{.ids = q_turn, .tenant_ns = 202}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st.reused_tokens, 64);
        SEPPIA_TEST_CHECK(st.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(st.reuse_location == tier::Location::disk);
    }
}

void test_loop_disk_park_slot_state_stands_at_parked_length() {
    test::TempDir tmp("engine_loop_park_state");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 64,
                                 .checkpoint_slots = 2};
    auto store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 64, 64, 2, 0});

    std::atomic<int> state_parks{0}, misplaced{0};
    const auto note_state = [&](std::span<const int32_t> pids, std::optional<models::SlotRef> slot) {
        if (!slot.has_value()) return;
        ++state_parks;
        if (runtime.slot_pos(*slot) != static_cast<int>(pids.size()) * spec.page_tokens) ++misplaced;
    };
    engine::LoopHostOps ops{};
    ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                      std::optional<models::SlotRef> slot,
                                      std::vector<std::byte>& out) {
        note_state(pids, slot);
        out.assign(pids.size() * 64u, std::byte{0x5A});
        return !out.empty();
    };
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef> slot, uint64_t prot, uint64_t& out_id) {
        note_state(pids, slot);
        std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x5A});
        const auto id = store->park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) {
        std::vector<std::byte> blob(pids.size() * 64u);
        return store->restore_bytes(id, blob);
    };
    const engine::LoopConfig cfg{.prefill_chunk_tokens = 64,
                                 .min_park_tokens = 32,
                                 .cache_isolation = tier::CacheIsolation::tenant};
    engine::Loop loop(runtime, nullptr, store.get(), cfg, ops);
    const auto sink = [](std::span<const int32_t>) { return true; };

    std::vector<int32_t> aligned_warm(32), off_page_prompt(530);
    for (int i = 0; i < 32; ++i) aligned_warm[static_cast<std::size_t>(i)] = 900 + i;
    for (int i = 0; i < 530; ++i) off_page_prompt[static_cast<std::size_t>(i)] = 100 + (i % 700);

    SEPPIA_TEST_CHECK(loop.warm_prefix(aligned_warm, 11).parked);
    SEPPIA_TEST_EQ(state_parks.load(), 1);
    (void)loop.generate(Prompt{.ids = off_page_prompt, .tenant_ns = 12}, 2, Sampling{}, {}, sink);
    (void)loop.force_park_to_disk();
    SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
    SEPPIA_TEST_CHECK(state_parks.load() >= 2);
    SEPPIA_TEST_EQ(misplaced.load(), 0);
}

void test_loop_min_checkpoint_gate() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 128, 128, 2, 0});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    std::vector<int32_t> short_a(32);
    for (int i = 0; i < 32; ++i) short_a[static_cast<std::size_t>(i)] = 200 + i;
    Prompt pa{};
    pa.ids = short_a;
    pa.checkpoint_splits = {16, 0, 0, 0};
    pa.checkpoint_split_count = 1;
    (void)loop.generate(pa, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });

    std::vector<int32_t> short_b = short_a;
    short_b[20] = 999;
    const GenerateStats sb = loop.generate(
        Prompt{.ids = short_b}, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(sb.reused_tokens, 0);

    std::vector<int32_t> long_a(80);
    for (int i = 0; i < 80; ++i) long_a[static_cast<std::size_t>(i)] = 300 + i;
    Prompt pla{};
    pla.ids = long_a;
    pla.checkpoint_splits = {64, 0, 0, 0};
    pla.checkpoint_split_count = 1;
    (void)loop.generate(pla, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });

    std::vector<int32_t> long_b = long_a;
    long_b[70] = 888;
    const GenerateStats slb = loop.generate(
        Prompt{.ids = long_b}, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(slb.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(slb.reused_tokens, 64);

    {
        models::BatchSpec hspec{};
        hspec.branch_mode = models::BranchMode::checkpointed;
        hspec.page_tokens = 16;
        hspec.min_prefix_align_tokens = 16;
        hspec.max_slots = 4;
        hspec.recommended_max_slots = 4;
        hspec.max_kv_pages = 8192;
        hspec.mapped_kv_pages = 8192;
        hspec.checkpoint_slots = 12;

        FakeBatchRuntime hrt(hspec, 131072);
        hrt.init_batch_pool({4, 8192, 8192, 12, 0});
        engine::LoopConfig hcfg{};
        hcfg.prefill_chunk_tokens = 2048;
        engine::Loop hloop(hrt, nullptr, nullptr, hcfg);

        std::vector<int32_t> p64k(65536);
        for (int i = 0; i < 65536; ++i) p64k[static_cast<std::size_t>(i)] = 1000 + i;
        (void)hloop.generate(Prompt{.ids = p64k}, 2, Sampling{}, {},
                             [](std::span<const int32_t>) { return true; });

        std::vector<int32_t> div12k(p64k.begin(), p64k.begin() + 12288);
        div12k.push_back(999999);
        const GenerateStats s12 = hloop.generate(
            Prompt{.ids = div12k}, 2, Sampling{}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(s12.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_CHECK(s12.reused_tokens >= 8192);
        SEPPIA_TEST_CHECK(static_cast<int>(div12k.size()) - s12.reused_tokens <= 4096);

        std::vector<int32_t> div50k(p64k.begin(), p64k.begin() + 50000);
        div50k.push_back(888888);
        const GenerateStats s50 = hloop.generate(
            Prompt{.ids = div50k}, 2, Sampling{}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(s50.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(s50.reused_tokens, 49152);

        const GenerateStats s_exact = hloop.generate(
            Prompt{.ids = p64k}, 2, Sampling{}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(s_exact.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_CHECK(static_cast<int>(p64k.size()) - s_exact.reused_tokens <= 16);
    }

    {
        models::BatchSpec c2_spec{};
        c2_spec.branch_mode = models::BranchMode::checkpointed;
        c2_spec.page_tokens = 16;
        c2_spec.min_prefix_align_tokens = 16;
        c2_spec.max_slots = 4;
        c2_spec.recommended_max_slots = 4;
        c2_spec.max_kv_pages = 4096;
        c2_spec.mapped_kv_pages = 4096;
        c2_spec.checkpoint_slots = 2;

        FakeBatchRuntime c2_rt(c2_spec, 65536);
        c2_rt.init_batch_pool({4, 4096, 4096, 2, 0});
        engine::LoopConfig c2_cfg{};
        c2_cfg.prefill_chunk_tokens = 2048;
        engine::Loop c2_loop(c2_rt, nullptr, nullptr, c2_cfg);

        std::vector<int32_t> p48k(49152);
        for (int i = 0; i < 49152; ++i) p48k[static_cast<std::size_t>(i)] = 3000 + i;
        (void)c2_loop.generate(Prompt{.ids = p48k}, 2, Sampling{}, {},
                               [](std::span<const int32_t>) { return true; });

        std::vector<int32_t> div36k(p48k.begin(), p48k.begin() + 36000);
        div36k.push_back(777777);
        const GenerateStats s36 = c2_loop.generate(
            Prompt{.ids = div36k}, 2, Sampling{}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(s36.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(s36.reused_tokens, 32768);
    }
}

class FakeHostRamStore final : public tier::Store {
  public:
    tier::Kind kind() const noexcept override { return tier::Kind::host_ram; }

    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t>, int, uint64_t, std::span<const tier::ImageDigest>) const override {
        return std::nullopt;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        auto it = entries_.find(id);
        return it == entries_.end() ? nullptr : it->second.meta;
    }

    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

    std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                       uint64_t = 0) override {
        const uint64_t id = next_id_++;
        auto m = std::make_shared<const tier::Meta>(
            tier::Meta{id, std::move(entry), blob.size(), tier::Location::host_ram});
        entries_[id] = Stored{std::move(m), std::vector<std::byte>(blob.begin(), blob.end())};
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        auto it = entries_.find(id);
        if (it == entries_.end() || it->second.blob.size() != out_blob.size()) return false;
        std::copy(it->second.blob.begin(), it->second.blob.end(), out_blob.begin());
        return true;
    }

    void remove(uint64_t id) override { entries_.erase(id); }
    void clear(tier::TierMask = tier::TierMask::all) override { entries_.clear(); }
    tier::Stats stats() const override { return {}; }

  private:
    struct Stored {
        std::shared_ptr<const tier::Meta> meta;
        std::vector<std::byte> blob;
    };
    uint64_t next_id_ = 1;
    std::unordered_map<uint64_t, Stored> entries_;
};

void test_loop_host_ram_demotion_and_no_periodic_thrash() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 1024,
                                 .mapped_kv_pages = 1024,
                                 .checkpoint_slots = 1};
    FakeBatchRuntime runtime(spec, 16384);
    runtime.init_batch_pool({4, 1024, 1024, 1, 0});
    FakeHostRamStore store;
    int park_calls = 0;
    int restore_calls = 0;

    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
        ++park_calls;
        std::vector<std::byte> blob(pids.size() * 16u, std::byte{0x3C});
        const auto id = store.park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) {
        ++restore_calls;
        std::vector<std::byte> blob(pids.size() * 16u);
        return store.restore_bytes(id, blob);
    };

    const engine::LoopConfig cfg{.prefill_chunk_tokens = 2048, .min_park_tokens = 256};
    engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));
    const auto sink = [](std::span<const int32_t>) { return true; };

    std::vector<int32_t> long_prompt(9000);
    for (int i = 0; i < 9000; ++i) long_prompt[static_cast<std::size_t>(i)] = 1000 + i;
    (void)loop.generate(Prompt{.ids = long_prompt}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 0);
    SEPPIA_TEST_EQ(runtime.copy_slot_calls, 1);

    std::vector<int32_t> prompt_b(512);
    for (int i = 0; i < 512; ++i) prompt_b[static_cast<std::size_t>(i)] = 20000 + i;
    (void)loop.generate(Prompt{.ids = prompt_b}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 1);

    std::vector<int32_t> prompt_c(512);
    for (int i = 0; i < 512; ++i) prompt_c[static_cast<std::size_t>(i)] = 30000 + i;
    (void)loop.generate(Prompt{.ids = prompt_c}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 2);

    std::vector<int32_t> long_followup = long_prompt;
    long_followup.back() = 99999;
    const GenerateStats restored_stats =
        loop.generate(Prompt{.ids = long_followup}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_CHECK(restored_stats.reuse == ReuseMode::parked);
    SEPPIA_TEST_EQ(restored_stats.reused_tokens, 8992);
    SEPPIA_TEST_EQ(restore_calls, 1);
    SEPPIA_TEST_EQ(park_calls, 2);

    (void)loop.force_park_to_disk();
    SEPPIA_TEST_EQ(park_calls, 3);

    std::vector<int32_t> prompt_d(512);
    for (int i = 0; i < 512; ++i) prompt_d[static_cast<std::size_t>(i)] = 40000 + i;
    (void)loop.generate(Prompt{.ids = prompt_d}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls, 3);

    std::vector<int32_t> warm_toks(256);
    for (int i = 0; i < 256; ++i) warm_toks[static_cast<std::size_t>(i)] = 50000 + i;
    SEPPIA_TEST_CHECK(loop.warm_prefix(warm_toks).parked);
    SEPPIA_TEST_EQ(park_calls, 5);
}

class OverlapTestDrafter final : public draft::Drafter {
  public:
    explicit OverlapTestDrafter(int max_neural_slots, int max_suffix_slots, int max_tokens = 7)
        : max_neural_slots_(max_neural_slots),
          max_suffix_slots_(max_suffix_slots),
          max_tokens_(max_tokens) {}

    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return 0xCAFEBABEULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

    draft::SlotCaps slot_caps() const noexcept override {
        return draft::SlotCaps{max_neural_slots_, max_suffix_slots_, 0};
    }

    void reset_slot(int32_t slot_id, Stream) override {
        std::lock_guard lock(mu_);
        reset_slot_calls.push_back(slot_id);
        if (slot_id >= 0 && slot_id < 64) slot_tag_[static_cast<std::size_t>(slot_id)] = 0;
    }

    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        std::lock_guard lock(mu_);
        if (slot_id >= 0 && slot_id < 64 && start_pos == 0 && !tokens.empty()) {
            slot_tag_[static_cast<std::size_t>(slot_id)] = tokens[0];
        }
    }

    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream) override {
        std::lock_guard lock(mu_);
        if (source != draft::Source::neural) return {};
        ++neural_begin_calls;
        last_neural_slot_count = static_cast<int>(slots.size());
        last_verify_row_cap = verify_row_cap;
        pending_slots_.assign(slots.begin(), slots.end());
        draft::BatchProposeHandle h{static_cast<int32_t>(slots.size()), max_tokens_, true};
        if (device_draft_ptr != nullptr) {
            h.draft_tokens_dev = device_draft_ptr;
            h.draft_stride_tokens = max_tokens_;
            for (std::size_t i = 0; i < slots.size() && i < draft::k_max_handle_slots; ++i) {
                h.request_to_batch_idx[i] = static_cast<int8_t>(i);
            }
        }
        return h;
    }

    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream) override {
        std::lock_guard lock(mu_);
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (!handle.pending) return;
        ++neural_end_calls;
        for (std::size_t i = 0; i < pending_slots_.size() && i < out_counts.size(); ++i) {
            const draft::ProposeSlot& req = pending_slots_[i];
            const int32_t tag = (req.slot_id >= 0 && req.slot_id < 64)
                                    ? slot_tag_[static_cast<std::size_t>(req.slot_id)]
                                    : 0;
            const int take = std::min({req.max_draft_tokens, max_tokens_, slot_stride_tokens});
            const std::size_t base = i * static_cast<std::size_t>(slot_stride_tokens);
            for (int k = 0; k < take; ++k) {
                out_tokens[base + static_cast<std::size_t>(k)] =
                    (tag * 10 + req.token_pos + 1 + k) % 900 + 1;
                out_confs[base + static_cast<std::size_t>(k)] = 0.92f;
            }
            out_counts[i] = take;
        }
        pending_slots_.clear();
    }

    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        std::lock_guard lock(mu_);
        std::fill(out_counts.begin(), out_counts.end(), 0);
        if (source != draft::Source::suffix) return;
        for (std::size_t i = 0; i < slots.size() && i < out_counts.size(); ++i) {
            const draft::ProposeSlot& req = slots[i];
            const int32_t tag = (req.slot_id >= 0 && req.slot_id < 64)
                                    ? slot_tag_[static_cast<std::size_t>(req.slot_id)]
                                    : 0;
            if (!strong_suffix_all && tag != strong_suffix_tag) continue;
            const int take = std::min({req.max_draft_tokens, max_tokens_, slot_stride_tokens});
            const std::size_t base = i * static_cast<std::size_t>(slot_stride_tokens);
            for (int k = 0; k < take; ++k) {
                out_tokens[base + static_cast<std::size_t>(k)] =
                    (tag * 10 + req.token_pos + 1 + k) % 900 + 1;
                out_confs[base + static_cast<std::size_t>(k)] = 0.90f;
            }
            out_counts[i] = take;
        }
    }

    std::mutex mu_;
    int max_neural_slots_ = 4;
    int max_suffix_slots_ = 4;
    int max_tokens_ = 7;
    int32_t strong_suffix_tag = -1;
    bool strong_suffix_all = false;
    int neural_begin_calls = 0;
    int neural_end_calls = 0;
    int last_neural_slot_count = 0;
    int last_verify_row_cap = 0;
    const int32_t* device_draft_ptr = nullptr;
    std::vector<int32_t> reset_slot_calls;
    std::array<int32_t, 64> slot_tag_{};
    std::vector<draft::ProposeSlot> pending_slots_;
};

void test_batch_draft_overlap_cancel_safety() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int count) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            out.push_back((tag * 10 + prompt_len + i) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 32});
        runtime.poison_tag = 44;
        runtime.poison_at_pos = 18;
        OverlapTestDrafter drafter(4, 4, 7);
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 128;
        cfg.use_multi_slot_spec = true;
        auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        constexpr int k_prompt_len = 16;
        constexpr int k_gen_tokens = 24;
        const std::array<int32_t, 4> tags = {11, 22, 33, 44};
        std::array<std::vector<int32_t>, 4> emitted{};
        std::array<GenerateStats, 4> stats{};
        std::array<bool, 4> threw{};
        std::atomic<int> ready{0};
        std::vector<std::thread> workers;

        for (int idx = 0; idx < 4; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(static_cast<std::size_t>(k_prompt_len), tags[static_cast<std::size_t>(idx)]);
                std::vector<int32_t> stop_ids;
                if (idx == 2) {
                    const auto ref = expected_tokens(tags[2], k_prompt_len, k_gen_tokens);
                    stop_ids.push_back(ref[5]);
                }
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 4) std::this_thread::yield();
                try {
                    stats[static_cast<std::size_t>(idx)] = loop.generate(
                        Prompt{.ids = prompt}, k_gen_tokens, Sampling{}, stop_ids,
                        [&, idx](std::span<const int32_t> chunk) -> bool {
                            auto& dst = emitted[static_cast<std::size_t>(idx)];
                            dst.insert(dst.end(), chunk.begin(), chunk.end());
                            if (idx == 1 && dst.size() >= 4) return false;
                            return true;
                        });
                } catch (...) {
                    threw[static_cast<std::size_t>(idx)] = true;
                }
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();

        SEPPIA_TEST_CHECK(!threw[0]);
        SEPPIA_TEST_CHECK(!threw[1]);
        SEPPIA_TEST_CHECK(!threw[2]);
        SEPPIA_TEST_CHECK(threw[3]);

        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(tags[0], k_prompt_len, k_gen_tokens));
        SEPPIA_TEST_EQ(stats[0].finish, FinishReason::length);
        SEPPIA_TEST_EQ(stats[1].finish, FinishReason::cancelled);
        SEPPIA_TEST_CHECK(emitted[1].size() >= 4 && emitted[1].size() < static_cast<std::size_t>(k_gen_tokens));
        SEPPIA_TEST_EQ(stats[2].finish, FinishReason::stop);
        SEPPIA_TEST_EQ(emitted[2].size(), std::size_t{6});
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(tags[2], k_prompt_len, 6));
        SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
        SEPPIA_TEST_CHECK(drafter.neural_begin_calls > 0);
        SEPPIA_TEST_CHECK(!drafter.reset_slot_calls.empty());
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 32});
        OverlapTestDrafter drafter(4, 4, 7);
        drafter.strong_suffix_all = true;
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 128;
        cfg.use_multi_slot_spec = true;
        auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        std::array<std::vector<int32_t>, 2> emitted{};
        std::atomic<int> ready{0};
        std::vector<std::thread> workers;
        for (int idx = 0; idx < 2; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(16, 60 + idx);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
                (void)loop.generate(Prompt{.ids = prompt}, 16, Sampling{}, {},
                                    [&, idx](std::span<const int32_t> chunk) {
                                        auto& dst = emitted[static_cast<std::size_t>(idx)];
                                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                                        return true;
                                    });
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();
        SEPPIA_TEST_EQ(drafter.neural_begin_calls, 0);
        SEPPIA_TEST_CHECK(runtime.spec_verify_steps > 0);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(60, 16, 16));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(61, 16, 16));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 6,
                                     .recommended_max_slots = 6,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 2,
                                     .max_neural_spec_slots = 6,
                                     .max_suffix_spec_slots = 0,
                                     .max_spec_verify_rows = 32,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool(models::PoolConfig{
            .max_slots = 6,
            .reserved_kv_pages = 256,
            .initial_kv_pages = 256,
            .checkpoint_slots = 2,
            .max_spec_verify_rows = 32,
        });
        OverlapTestDrafter drafter(6, 0, 5);
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 16;
        cfg.use_multi_slot_spec = true;
        auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        std::array<std::vector<int32_t>, 8> emitted{};
        std::array<FinishReason, 8> finishes{};
        std::atomic<int> ready{0};
        std::atomic<bool> burst_synced{false};
        std::vector<std::thread> workers;
        workers.reserve(8);
        for (int idx = 0; idx < 8; ++idx) {
            workers.emplace_back([&, idx] {
                std::vector<int32_t> prompt(16, 80 + idx);
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 8) std::this_thread::yield();
                const auto stats = loop.generate(
                    Prompt{.ids = prompt}, 64, Sampling{}, {},
                    [&, idx](std::span<const int32_t> chunk) {
                        if (!burst_synced.exchange(true, std::memory_order_acq_rel)) {
                            const auto deadline =
                                std::chrono::steady_clock::now() + std::chrono::seconds(2);
                            while (loop.stats().active_slots + loop.waiting_requests() < 8 &&
                                   std::chrono::steady_clock::now() < deadline) {
                                std::this_thread::yield();
                            }
                        }
                        auto& dst = emitted[static_cast<std::size_t>(idx)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
                finishes[static_cast<std::size_t>(idx)] = stats.finish;
            });
        }
        for (auto& worker : workers) worker.join();
        loop.stop();
        SEPPIA_TEST_EQ(runtime.max_observed_active_slots, 6);
        for (int idx = 0; idx < 8; ++idx) {
            SEPPIA_TEST_EQ(static_cast<int>(finishes[static_cast<std::size_t>(idx)]),
                           static_cast<int>(FinishReason::length));
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(idx)] ==
                              expected_tokens(80 + idx, 16, 64));
        }
    }
}

void test_batch_draft_waits_for_slot0_prompt_ingest() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.max_neural_spec_slots = 2;
    spec.max_spec_verify_rows = 8;

    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({2, 256, 256, 0, 8});
    FakeMultiSlotDrafter drafter;
    drafter.caps_override = {2, 0, 0};
    drafter.init_slots(2, 0, nullptr);
    runtime.bind_drafter(&drafter);

    std::atomic<bool> slot0_prefilling{false};
    std::atomic<bool> other_slot_decoding{false};
    std::atomic<int> unjoined_drafts{0};
    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        if (req.slot_id != 0) return;
        slot0_prefilling.store(true);
        if (!other_slot_decoding.load()) {
            std::this_thread::yield();
        }
    };
    runtime.on_step_batch = [&](const models::BatchRequest&) { other_slot_decoding.store(true); };
    drafter.on_propose = [&](draft::Source source) {
        if (source == draft::Source::neural && runtime.draft_prompt_pending) ++unjoined_drafts;
    };

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 16;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    std::thread long_prompt([&] {
        std::vector<int32_t> ids(1024);
        for (std::size_t k = 0; k < ids.size(); ++k) ids[k] = 100 + static_cast<int32_t>(k % 700);
        Prompt p{};
        p.ids = ids;
        (void)loop.generate(p, 4, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    });
    while (!slot0_prefilling.load()) std::this_thread::yield();

    std::vector<int32_t> ids(16, 7);
    Prompt p{};
    p.ids = ids;
    (void)loop.generate(p, 96, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    long_prompt.join();

    SEPPIA_TEST_EQ(unjoined_drafts.load(), 0);
    SEPPIA_TEST_CHECK(runtime.draft_prompt_joins > 0);
}

struct QueuedBurst {
    std::latch blocked{1}, release{1};
    bool first = true;
    std::unique_ptr<engine::Loop> loop;
    std::future<void> draining;

    QueuedBurst(FakeBatchRuntime& runtime, const engine::LoopConfig& cfg) {
        engine::LoopHostOps ops{};
        ops.drain_stream = [this] {
            if (std::exchange(first, false)) {
                blocked.count_down();
                release.wait();
            }
        };
        loop = std::make_unique<engine::Loop>(runtime, nullptr, nullptr, cfg, std::move(ops));
        draining = std::async(std::launch::async, [this] { loop->clear_caches(tier::TierMask::none); });
        blocked.wait();
    }

    void resume(int count) {
        while (loop->waiting_requests() != count) std::this_thread::yield();
        release.count_down();
        draining.get();
    }
};

void test_packed_burst_prefill_scheduling() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int gen_len) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(gen_len));
        for (int g = 0; g < gen_len; ++g) {
            out.push_back((tag * 10 + prompt_len + g) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 256});
        auto& loop = *gate.loop;

        std::vector<std::vector<int32_t>> prompts;
        for (int i = 0; i < 4; ++i) prompts.emplace_back(24, 10 + i);
        std::vector<std::vector<int32_t>> emitted(4);
        std::vector<GenerateStats> stats(4);
        std::vector<std::thread> workers;
        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&, i] {
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompts[static_cast<std::size_t>(i)]}, 8, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        gate.resume(4);
        for (auto& w : workers) w.join();
        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(runtime.prefill_calls, 0);
        SEPPIA_TEST_EQ(runtime.recorded_batches.size(), std::size_t{1});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0].size(), std::size_t{4});
        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(i)] ==
                              expected_tokens(10 + i, 24, 8));
        }
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 256});
        auto& loop = *gate.loop;

        std::vector<std::vector<int32_t>> prompts;
        prompts.emplace_back(90, 21);
        prompts.emplace_back(90, 22);
        std::vector<std::vector<int32_t>> emitted(2);
        std::vector<GenerateStats> stats(2);
        std::vector<std::thread> workers;
        for (int i = 0; i < 2; ++i) {
            workers.emplace_back([&, i] {
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompts[static_cast<std::size_t>(i)]}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        gate.resume(2);
        for (auto& w : workers) w.join();

        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(runtime.prefill_calls, 1);
        SEPPIA_TEST_EQ(runtime.recorded_batches.size(), std::size_t{1});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0].size(), std::size_t{2});
        SEPPIA_TEST_EQ(runtime.recorded_batches[0][0].tokens, 90);
        SEPPIA_TEST_CHECK(runtime.recorded_batches[0][0].wants_logits);
        SEPPIA_TEST_EQ(runtime.recorded_batches[0][1].tokens, 38);
        SEPPIA_TEST_CHECK(!runtime.recorded_batches[0][1].wants_logits);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(21, 90, 6));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(22, 90, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 4,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.has_vision_override = true;
        runtime.init_batch_pool({4, 256, 256, 4, 0});

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 256});
        auto& loop = *gate.loop;

        auto rgb = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, 128u);
        std::vector<std::vector<int32_t>> prompts;
        prompts.emplace_back(40, 31);
        prompts[0][8] = -1;
        prompts.emplace_back(80, 32);
        prompts.emplace_back(24, 33);
        std::vector<std::vector<PromptImage>> imgs(3);
        imgs[0].push_back(PromptImage{8, 32, 32, rgb});
        std::vector<std::array<int, 4>> splits(3, std::array<int, 4>{0, 0, 0, 0});
        splits[1][0] = 64;
        std::vector<int> split_counts{0, 1, 0};

        std::vector<std::vector<int32_t>> emitted(3);
        std::vector<GenerateStats> stats(3);
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                Prompt p{};
                p.ids = prompts[static_cast<std::size_t>(i)];
                p.images = imgs[static_cast<std::size_t>(i)];
                p.checkpoint_splits = splits[static_cast<std::size_t>(i)];
                p.checkpoint_split_count = split_counts[static_cast<std::size_t>(i)];
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    p, 6, Sampling{}, {}, [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        gate.resume(3);
        for (auto& w : workers) w.join();

        SEPPIA_TEST_CHECK(runtime.prefill_batch_calls >= 1);
        SEPPIA_TEST_CHECK(runtime.prefill_calls >= 1);
        SEPPIA_TEST_CHECK(runtime.copy_slot_calls >= 1);
        bool saw_truncated_split = false;
        for (const auto& batch : runtime.recorded_batches) {
            for (const auto& item : batch) {
                if (item.tokens == 64 && !item.wants_logits) saw_truncated_split = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_truncated_split);
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(31, 40, 6));
        SEPPIA_TEST_CHECK(emitted[1] == expected_tokens(32, 80, 6));
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(33, 24, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        std::atomic<bool> leader_decoding{false};
        std::mutex decode_mu;
        std::condition_variable decode_cv;
        bool release_decode = false;
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        cfg.itl_target_ms = 50;
        auto loop_owner = std::make_unique<engine::Loop>(runtime, nullptr, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        std::vector<int32_t> leader_out;
        std::thread t_leader([&] {
            std::vector<int32_t> prompt(32, 40);
            (void)loop.generate(Prompt{.ids = prompt}, 12, Sampling{}, {},
                                [&](std::span<const int32_t> chunk) {
                                    leader_out.insert(leader_out.end(), chunk.begin(), chunk.end());
                                    if (leader_out.size() == 1) {
                                        leader_decoding.store(true, std::memory_order_release);
                                        std::unique_lock<std::mutex> lk(decode_mu);
                                        decode_cv.wait(lk, [&] { return release_decode; });
                                    }
                                    return true;
                                });
        });
        while (!leader_decoding.load(std::memory_order_acquire)) std::this_thread::yield();

        std::vector<std::vector<int32_t>> arrival_prompts;
        arrival_prompts.emplace_back(32, 41);
        arrival_prompts.emplace_back(32, 42);
        std::vector<std::vector<int32_t>> arrival_out(2);
        std::vector<GenerateStats> arrival_stats(2);
        std::atomic<int> arrived{0};
        std::vector<std::thread> t_arrivals;
        for (int i = 0; i < 2; ++i) {
            t_arrivals.emplace_back([&, i] {
                arrived.fetch_add(1, std::memory_order_acq_rel);
                arrival_stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = arrival_prompts[static_cast<std::size_t>(i)]}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = arrival_out[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        while (arrived.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        const auto wait_queued_deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (loop.waiting_requests() < 2 &&
               std::chrono::steady_clock::now() < wait_queued_deadline) {
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lk(decode_mu);
            release_decode = true;
        }
        decode_cv.notify_all();
        t_leader.join();
        for (auto& t : t_arrivals) t.join();

        SEPPIA_TEST_CHECK(runtime.prefill_batch_calls >= 1);
        bool saw_non_zero_slot_pack = false;
        for (const auto& batch : runtime.recorded_batches) {
            if (batch.size() == 2 && batch[0].slot_id != 0 && batch[1].slot_id != 0) {
                saw_non_zero_slot_pack = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_non_zero_slot_pack);
        SEPPIA_TEST_CHECK(leader_out == expected_tokens(40, 32, 12));
        SEPPIA_TEST_CHECK(arrival_out[0] == expected_tokens(41, 32, 6));
        SEPPIA_TEST_CHECK(arrival_out[1] == expected_tokens(42, 32, 6));
    }
}

void test_packed_burst_midburst_cancel_and_kv_pressure() {
    auto expected_tokens = [](int32_t tag, int prompt_len, int gen_len) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(gen_len));
        for (int g = 0; g < gen_len; ++g) {
            out.push_back((tag * 10 + prompt_len + g) % 900 + 1);
        }
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 256,
                                     .mapped_kv_pages = 256,
                                     .checkpoint_slots = 4,
                                     .packed_prefill_cap_tokens = 128,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 4, 0});

        std::atomic<uint8_t> cancel_mid_flag{0};
        std::atomic<int32_t> cancelled_slot{-1};
        runtime.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                       std::span<models::PrefillResult>) {
            for (const models::PrefillRequest& req : reqs) {
                if (!req.tokens.empty() && req.tokens[0] == 52) {
                    cancelled_slot.store(req.slot_id, std::memory_order_release);
                    cancel_mid_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                          std::memory_order_release);
                }
            }
        };

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 256});
        auto& loop = *gate.loop;

        std::array<std::vector<int32_t>, 3> emitted{};
        std::array<GenerateStats, 3> stats{};
        std::atomic<int> on_prefill_mid_calls{0};
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                std::vector<int32_t> prompt(32, 51 + i);
                CancelToken tok = (i == 1) ? CancelToken{&cancel_mid_flag} : CancelToken{};
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompt}, 6, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    },
                    tok,
                    [&, i](int, int) {
                        if (i == 1) on_prefill_mid_calls.fetch_add(1, std::memory_order_acq_rel);
                    });
            });
        }
        gate.resume(3);
        for (auto& w : workers) w.join();

        SEPPIA_TEST_EQ(runtime.prefill_batch_calls, 1);
        SEPPIA_TEST_EQ(static_cast<int>(stats[1].finish), static_cast<int>(FinishReason::cancelled));
        SEPPIA_TEST_EQ(on_prefill_mid_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(emitted[1].empty());
        const int32_t cslot = cancelled_slot.load(std::memory_order_acquire);
        SEPPIA_TEST_CHECK(cslot >= 0);
        for (int32_t sampled_id : runtime.sampled_slots) {
            SEPPIA_TEST_CHECK(sampled_id != cslot);
        }
        SEPPIA_TEST_CHECK(emitted[0] == expected_tokens(51, 32, 6));
        SEPPIA_TEST_CHECK(emitted[2] == expected_tokens(53, 32, 6));
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 28,
                                     .mapped_kv_pages = 28,
                                     .checkpoint_slots = 0,
                                     .packed_prefill_cap_tokens = 512,
                                     .has_offloaded_experts = false};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 28, 28, 0, 0});

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 512});
        auto& loop = *gate.loop;

        std::array<std::vector<int32_t>, 3> emitted{};
        std::array<GenerateStats, 3> stats{};
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i] {
                std::vector<int32_t> prompt(160, 71 + i);
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompt}, 4, Sampling{}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
            });
        }
        gate.resume(3);
        for (auto& w : workers) w.join();

        SEPPIA_TEST_CHECK(runtime.prefill_calls >= 1);
        for (int i = 0; i < 3; ++i) {
            SEPPIA_TEST_EQ(static_cast<int>(stats[static_cast<std::size_t>(i)].finish),
                           static_cast<int>(FinishReason::length));
            SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(i)] ==
                              expected_tokens(71 + i, 160, 4));
        }
        loop.clear_caches();
        const KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks.active_slots, 0);
        SEPPIA_TEST_EQ(ks.free_pages, ks.mapped_pages);
    }
}

void test_loop_constrained_slot_disables_batch_draft() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 20;

    FakeBatchRuntime runtime(spec);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({4, 128, 128, 0, 20});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(4, 4, nullptr);
    runtime.bind_drafter(&drafter);

    std::atomic<int> bitmask_with_draft{0};
    std::atomic<int> bitmask_steps{0};
    std::atomic<int> unmasked_draft_steps{0};
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        for (int i = 0; i < req.active_slots; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (req.sampling[ui].has_bitmask) {
                bitmask_steps.fetch_add(1, std::memory_order_relaxed);
                if (req.slots[ui].draft_tokens > 0) {
                    bitmask_with_draft.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (req.slots[ui].draft_tokens > 0) {
                unmasked_draft_steps.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    auto tc = std::make_shared<DormantThresholdConstraint>();
    tc->active = true;

    std::thread t_constrained([&] {
        std::vector<int32_t> ids(32, 21);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = tc;
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 12, s, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 12);
    });
    std::thread t_free([&] {
        std::vector<int32_t> ids(32, 42);
        Sampling s{};
        s.temperature = 0.0f;
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 12, s, {}, [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 12);
    });
    t_constrained.join();
    t_free.join();

    SEPPIA_TEST_CHECK(bitmask_steps.load() >= 1);
    SEPPIA_TEST_EQ(bitmask_with_draft.load(), 0);
    SEPPIA_TEST_CHECK(unmasked_draft_steps.load() >= 1);
    SEPPIA_TEST_EQ(runtime.prefill_calls, 2);
}

class FakeForcedCloseConstraint final : public TokenConstraint {
  public:
    FakeForcedCloseConstraint(int budget_tokens, std::vector<int32_t> forced_seq)
        : budget_tokens_(budget_tokens), forced_seq_(std::move(forced_seq)) {}

    bool is_active() const noexcept override { return phase_ == 1; }
    bool may_activate_mid_round() const noexcept override {
        return phase_ == 0 && (budget_tokens_ - think_count_) <= 64;
    }
    int remaining_before_forced_close() const noexcept override {
        return phase_ == 0 ? std::max(0, budget_tokens_ - think_count_) : -1;
    }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        if (phase_ == 1 && force_pos_ < forced_seq_.size()) {
            return std::span<const int32_t>(forced_seq_.data() + force_pos_,
                                            forced_seq_.size() - force_pos_);
        }
        return {};
    }
    bool fill_bitmask(uint32_t* dst_words, int word_count) override {
        if (phase_ != 1) return false;
        std::fill_n(dst_words, word_count, 0u);
        const int32_t allowed = forced_seq_[force_pos_];
        dst_words[static_cast<std::size_t>(allowed >> 5)] |= (uint32_t{1} << (allowed & 31));
        return true;
    }
    bool try_accept(int32_t token) override {
        if (phase_ == 1) {
            if (token != forced_seq_[force_pos_]) return false;
            history_.push_back({phase_, think_count_, force_pos_});
            ++force_pos_;
            if (force_pos_ >= forced_seq_.size()) phase_ = 2;
            return true;
        }
        history_.push_back({phase_, think_count_, force_pos_});
        if (phase_ == 0) {
            ++think_count_;
            if (think_count_ >= budget_tokens_) {
                phase_ = 1;
                force_pos_ = 0;
            }
        }
        return true;
    }
    void accept(int32_t token) override {
        const bool ok = try_accept(token);
        SEPPIA_TEST_CHECK(ok);
    }
    int checkpoint() const override { return static_cast<int>(history_.size()); }
    void rollback_to(int mark) override {
        if (mark == static_cast<int>(history_.size())) return;
        const Step& s = history_[static_cast<std::size_t>(mark)];
        phase_ = s.phase;
        think_count_ = s.think_count;
        force_pos_ = s.force_pos;
        history_.resize(static_cast<std::size_t>(mark));
    }

  private:
    struct Step {
        int phase = 0;
        int think_count = 0;
        std::size_t force_pos = 0;
    };
    int budget_tokens_ = 0;
    std::vector<int32_t> forced_seq_;
    int phase_ = 0;
    int think_count_ = 0;
    std::size_t force_pos_ = 0;
    std::vector<Step> history_;
};

void test_thinking_budget_single_step_close_no_slot_nuke() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.max_neural_spec_slots = 4;
    spec.max_spec_verify_rows = 32;
    spec.packed_prefill_cap_tokens = 128;

    FakeBatchRuntime runtime(spec, 2048);
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({4, 256, 256, 0, 32});
    FakeMultiSlotDrafter drafter;
    drafter.init_slots(4, 4, nullptr);
    runtime.bind_drafter(&drafter);
    std::atomic<int> bitmask_decode_steps{0};
    std::atomic<int> zero_start_prefills{0};
    std::atomic<int> incremental_close_prefills{0};
    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        if (req.start_pos == 0) ++zero_start_prefills;
        else ++incremental_close_prefills;
    };
    runtime.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                   std::span<models::PrefillResult>) {
        for (const auto& req : reqs) {
            if (req.start_pos == 0) ++zero_start_prefills;
            else ++incremental_close_prefills;
        }
    };
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        if (req.bitmasks_host != nullptr) ++bitmask_decode_steps;
    };

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    const std::vector<int32_t> close_seq = {701, 702, 703, 704, 705};
    std::vector<int32_t> emitted_a;
    std::vector<int32_t> emitted_b;

    auto run_one = [&](int32_t tag, std::vector<int32_t>& out) {
        std::vector<int32_t> ids(24, tag);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = std::make_shared<FakeForcedCloseConstraint>(5, close_seq);
        const GenerateStats st = loop.generate(
            Prompt{.ids = ids}, 14, s, {}, [&](std::span<const int32_t> chunk) {
                out.insert(out.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 14);
    };

    std::thread ta([&] { run_one(11, emitted_a); });
    std::thread tb([&] { run_one(22, emitted_b); });
    ta.join();
    tb.join();

    SEPPIA_TEST_EQ(zero_start_prefills.load(), 2);
    SEPPIA_TEST_EQ(incremental_close_prefills.load(), 2);
    SEPPIA_TEST_EQ(bitmask_decode_steps.load(), 0);
    for (const auto& emitted : {emitted_a, emitted_b}) {
        SEPPIA_TEST_EQ(emitted.size(), std::size_t{14});
        for (std::size_t i = 0; i < close_seq.size(); ++i) {
            SEPPIA_TEST_EQ(emitted[5 + i], close_seq[i]);
        }
    }

    int32_t dummy_dev_tok = 0;
    models::BatchSpec dev_spec = spec;
    dev_spec.supports_device_drafts = true;
    FakeBatchRuntime dev_rt(dev_spec, 2048);
    dev_rt.prefill_delay_ms = 2;
    dev_rt.init_batch_pool({4, 256, 256, 0, 32});
    OverlapTestDrafter dev_drafter(4, 0, 4);
    dev_drafter.device_draft_ptr = &dummy_dev_tok;
    dev_rt.bind_drafter(&dev_drafter);
    std::atomic<int> dev_zero_prefills{0};
    std::atomic<int> dev_inc_prefills{0};
    std::atomic<int> dev_overshoot_drafts{0};
    dev_rt.on_prefill = [&](const models::PrefillRequest& req) {
        if (req.start_pos == 0) ++dev_zero_prefills;
        else ++dev_inc_prefills;
    };
    dev_rt.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                  std::span<models::PrefillResult>) {
        for (const auto& req : reqs) {
            if (req.start_pos == 0) ++dev_zero_prefills;
            else ++dev_inc_prefills;
        }
    };
    dev_rt.on_step_batch = [&](const models::BatchRequest& req) {
        for (int b = 0; b < req.active_slots; ++b) {
            const auto& si = req.slots[static_cast<std::size_t>(b)];
            const int gen_so_far = si.seq_tokens - 23;
            if (gen_so_far >= 1 && gen_so_far <= 5 && gen_so_far + 1 + si.draft_tokens > 6) {
                ++dev_overshoot_drafts;
            }
        }
    };
    auto dev_loop_owner = std::make_unique<engine::Loop>(dev_rt, &dev_drafter, nullptr, cfg);
    engine::Loop& dev_loop = *dev_loop_owner;
    std::vector<int32_t> dev_a;
    std::vector<int32_t> dev_b;
    auto run_dev = [&](int32_t tag, std::vector<int32_t>& out) {
        std::vector<int32_t> ids(24, tag);
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = std::make_shared<FakeForcedCloseConstraint>(5, close_seq);
        const GenerateStats st = dev_loop.generate(
            Prompt{.ids = ids}, 14, s, {}, [&](std::span<const int32_t> chunk) {
                out.insert(out.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 14);
    };
    std::thread dt_a([&] { run_dev(11, dev_a); });
    std::thread dt_b([&] { run_dev(22, dev_b); });
    dt_a.join();
    dt_b.join();
    SEPPIA_TEST_EQ(dev_zero_prefills.load(), 2);
    SEPPIA_TEST_EQ(dev_inc_prefills.load(), 2);
    SEPPIA_TEST_EQ(dev_overshoot_drafts.load(), 0);
    SEPPIA_TEST_CHECK(dev_rt.spec_verify_steps > 0);
    for (const auto& emitted : {dev_a, dev_b}) {
        SEPPIA_TEST_EQ(emitted.size(), std::size_t{14});
        for (std::size_t i = 0; i < close_seq.size(); ++i) {
            SEPPIA_TEST_EQ(emitted[5 + i], close_seq[i]);
        }
    }
}

void test_vram_budget_post_load_pool_cap_sweep() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_os_floor = 550u * k_mib;
    constexpr std::size_t k_finalize_reserve = 384u * k_mib;
    constexpr int k_ctx = 65536;

    const models::BatchSpec spec = make_qwen4_capability_spec();
    const draft::SlotCaps draft_caps{8, 0, 10u * k_mib};

    struct BudgetCase {
        std::size_t initial_free_mib;
        std::size_t weights_mib;
        std::size_t budget_gib;
    };
    const std::array<BudgetCase, 5> cases{{
        {13824, 9011, 11},
        {23552, 9011, 11},
        {23552, 12288, 16},
        {31744, 18432, 24},
        {96256, 20480, 32},
    }};
    for (const BudgetCase& c : cases) {
        const std::size_t initial_free = c.initial_free_mib * k_mib;
        const std::size_t weights = c.weights_mib * k_mib;
        const std::size_t budget = c.budget_gib * k_gib;
        const std::size_t free_before_pool = vram::usable_with_floor(
            vram::sat_sub(initial_free, weights), k_os_floor, budget, 0, weights);

        testing::PoolCase in{};
        in.spec = spec;
        in.draft_caps = draft_caps;
        in.requested_max_batch_slots = 0;
        in.target_ctx_tokens = k_ctx;
        in.free_vram_bytes = free_before_pool;
        in.vram_reserve_bytes = k_finalize_reserve;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;

        const auto res = testing::resolve(in);
        const std::size_t pool_kv =
            static_cast<std::size_t>(res.initial_kv_pages) * spec.kv_page_bytes;
        const std::size_t pool_slots =
            static_cast<std::size_t>(res.max_slots - 1) * spec.slot_state_bytes;
        const std::size_t pool_verify =
            static_cast<std::size_t>(res.max_spec_verify_rows) * spec.spec_verify_row_bytes;
        const std::size_t pool_ckpt =
            static_cast<std::size_t>(res.checkpoint_slots) * spec.checkpoint_bytes;
        const std::size_t pool_neural =
            res.neural_slots > 1
                ? static_cast<std::size_t>(res.neural_slots - 1) * draft_caps.neural_slot_bytes
                : 0;
        const std::size_t pool_total =
            pool_kv + pool_slots + pool_verify + pool_ckpt + pool_neural;
        const std::size_t total_process_vram =
            weights + pool_total + k_finalize_reserve;
        SEPPIA_TEST_CHECK(total_process_vram <= budget);
    }
}

void test_loop_namespace_isolation_matrix() {
    constexpr uint64_t k_ns_empty = 0ULL;
    constexpr uint64_t k_ns_alpha = 0x1111222233334444ULL;
    constexpr uint64_t k_ns_beta = 0x5555666677778888ULL;

    std::vector<int32_t> base_prompt(64);
    for (int i = 0; i < 64; ++i) base_prompt[static_cast<std::size_t>(i)] = 100 + i;
    std::vector<int32_t> follow_prompt = base_prompt;
    for (int i = 0; i < 16; ++i) follow_prompt.push_back(900 + i);
    std::vector<int32_t> second_prompt = follow_prompt;
    second_prompt.push_back(999);
    const auto sink = [](std::span<const int32_t>) { return true; };

    for (tier::CacheIsolation mode :
         {tier::CacheIsolation::global, tier::CacheIsolation::tenant, tier::CacheIsolation::off}) {
        test::TempDir tmp(std::string("loop_ns_matrix_") + std::string(tier::name_of(mode)));
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 64;
        spec.checkpoint_slots = 2;

        tier::Fingerprint fp{};
        fp.model_hash = 0x12345678ULL;
        fp.kv_format = kv::Format::fp8;
        auto store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 2, 0});
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& id_out) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x2A});
            const auto id = store->park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            id_out = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return store->restore_bytes(id, blob);
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 64,
                                     .min_park_tokens = 32,
                                     .cache_isolation = mode};
        engine::Loop loop(runtime, nullptr, store.get(), cfg, ops);
        const bool expect_reuse = (mode != tier::CacheIsolation::off);

        const GenerateStats s_a1 = loop.generate(
            Prompt{.ids = base_prompt, .tenant_ns = k_ns_alpha}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_a1.reused_tokens, 0);

        const GenerateStats s_b1 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_beta}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_b1.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s_b1.reuse == ReuseMode::none);

        const GenerateStats s_g1 = loop.generate(
            Prompt{.ids = follow_prompt, .tenant_ns = k_ns_empty}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_g1.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s_g1.reuse == ReuseMode::none);

        const GenerateStats s_a2 = loop.generate(
            Prompt{.ids = second_prompt, .tenant_ns = k_ns_alpha}, 2, Sampling{}, {}, sink);
        const GenerateStats s_b2 = loop.generate(
            Prompt{.ids = second_prompt, .tenant_ns = k_ns_beta}, 2, Sampling{}, {}, sink);
        const GenerateStats s_g2 = loop.generate(
            Prompt{.ids = second_prompt, .tenant_ns = k_ns_empty}, 2, Sampling{}, {}, sink);

        if (expect_reuse) {
            SEPPIA_TEST_CHECK(s_a2.reused_tokens >= 64);
            SEPPIA_TEST_CHECK(s_a2.reuse != ReuseMode::none);
            SEPPIA_TEST_CHECK(s_b2.reused_tokens >= 64);
            SEPPIA_TEST_CHECK(s_b2.reuse != ReuseMode::none);
            SEPPIA_TEST_CHECK(s_g2.reused_tokens >= 64);
            SEPPIA_TEST_CHECK(s_g2.reuse != ReuseMode::none);
        } else {
            SEPPIA_TEST_EQ(s_a2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_a2.reuse == ReuseMode::none);
            SEPPIA_TEST_EQ(s_b2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_b2.reuse == ReuseMode::none);
            SEPPIA_TEST_EQ(s_g2.reused_tokens, 0);
            SEPPIA_TEST_CHECK(s_g2.reuse == ReuseMode::none);
        }
    }
}

class SlabAndDiskStore final : public tier::Store {
  public:
    static constexpr uint64_t k_spill_bit = uint64_t{1} << 63;

    SlabAndDiskStore(std::size_t host_budget_bytes, std::unique_ptr<tier::Store> disk_store)
        : buf_(host_budget_bytes), slab_(host_budget_bytes), disk_(std::move(disk_store)) {}

    void restart_host() {
        std::lock_guard lock(mu_);
        slab_ = tier::Slab(buf_.size());
    }

    tier::Kind kind() const noexcept override {
        return disk_ ? tier::Kind::host_and_disk : tier::Kind::host_ram;
    }

    std::optional<tier::PrefixMatch> find_prefix(
        std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns = 0,
        std::span<const tier::ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        auto best = slab_.find_prefix(prompt, min_tokens, tenant_ns, images);
        if (disk_) {
            if (auto d = disk_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
                d->id |= k_spill_bit;
                if (!best || d->matched_tokens > best->matched_tokens) best = d;
            }
        }
        return best;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (!disk_) return nullptr;
            auto m = disk_->meta(id & ~k_spill_bit);
            if (!m) return nullptr;
            auto tagged = std::make_shared<tier::Meta>(*m);
            tagged->id = id;
            return tagged;
        }
        return slab_.meta(id);
    }

    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

    std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const uint64_t host_prot = (protected_id & k_spill_bit) != 0 ? 0 : protected_id;
        const uint64_t disk_prot =
            (protected_id & k_spill_bit) != 0 ? (protected_id & ~k_spill_bit) : 0;
        std::vector<tier::SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, host_prot);
        spill_locked(evicted, disk_prot);
        if (!alloc) {
            if (disk_) {
                if (auto did = disk_->park_bytes(std::move(entry), blob, disk_prot)) {
                    return *did | k_spill_bit;
                }
            }
            return std::nullopt;
        }
        if (!blob.empty()) std::memcpy(buf_.data() + alloc->offset_bytes, blob.data(), blob.size());
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (!disk_) return false;
            const uint64_t did = id & ~k_spill_bit;
            const auto dmeta = disk_->meta(did);
            if (!dmeta) return false;
            if (out_blob.size() != dmeta->payload_bytes) return false;
            if (!disk_->restore_bytes(did, out_blob)) return false;
            ++disk_restores_;
            tier::Entry promoted = dmeta->entry;
            std::vector<tier::SlabEvicted> evicted;
            auto alloc = slab_.alloc(promoted, out_blob.size(), &evicted, 0);
            spill_locked(evicted, did);
            if (alloc && !out_blob.empty()) {
                std::memcpy(buf_.data() + alloc->offset_bytes, out_blob.data(), out_blob.size());
            }
            return true;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc || alloc->payload_bytes != out_blob.size()) return false;
        if (!out_blob.empty()) {
            std::memcpy(out_blob.data(), buf_.data() + alloc->offset_bytes, out_blob.size());
        }
        slab_.touch(id);
        ++host_restores_;
        return true;
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        if ((id & k_spill_bit) != 0) {
            if (disk_) disk_->remove(id & ~k_spill_bit);
            return;
        }
        if (slab_.free(id).has_value()) evicted_ids_.push_back(id);
    }

    void clear(tier::TierMask mask = tier::TierMask::all) override {
        std::lock_guard lock(mu_);
        if (tier::has_tier(mask, tier::TierMask::l2_ram)) {
            for (const tier::SlabEvicted& ev : slab_.clear()) evicted_ids_.push_back(ev.id);
        }
        if (disk_ && tier::has_tier(mask, tier::TierMask::l3_disk)) disk_->clear(mask);
    }

    tier::Stats stats() const override {
        std::lock_guard lock(mu_);
        tier::Stats s{};
        s.host = slab_.usage();
        if (disk_) s.disk = disk_->stats().disk;
        return s;
    }

    std::vector<std::shared_ptr<const tier::Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<std::shared_ptr<const tier::Meta>> out;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        if (disk_) {
            for (const auto& m : disk_->list_entries()) {
                if (!m) continue;
                auto tagged = std::make_shared<tier::Meta>(*m);
                tagged->id |= k_spill_bit;
                out.push_back(std::move(tagged));
            }
        }
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        if (!disk_) return 0;
        std::size_t count = 0;
        for (const tier::SlabAllocation& a : slab_.list_mru()) {
            if (!a.meta) continue;
            const std::span<const std::byte> slice(buf_.data() + a.offset_bytes, a.payload_bytes);
            if (disk_->park_bytes(a.meta->entry, slice).has_value()) ++count;
        }
        return count;
    }

    void drain_evicted_ids(std::vector<uint64_t>& out) override {
        std::vector<uint64_t> disk_ev;
        {
            std::lock_guard lock(mu_);
            out.insert(out.end(), evicted_ids_.begin(), evicted_ids_.end());
            evicted_ids_.clear();
            if (disk_) disk_->drain_evicted_ids(disk_ev);
        }
        for (uint64_t did : disk_ev) out.push_back(did | k_spill_bit);
    }

    int host_restores() const noexcept {
        std::lock_guard lock(mu_);
        return host_restores_;
    }

    int disk_restores() const noexcept {
        std::lock_guard lock(mu_);
        return disk_restores_;
    }

  private:
    void spill_locked(const std::vector<tier::SlabEvicted>& evicted, uint64_t disk_prot) {
        for (const tier::SlabEvicted& ev : evicted) {
            evicted_ids_.push_back(ev.id);
            if (!ev.superseded && disk_ && ev.meta) {
                const std::span<const std::byte> slice(buf_.data() + ev.offset_bytes,
                                                       ev.payload_bytes);
                (void)disk_->park_bytes(ev.meta->entry, slice, disk_prot);
            }
        }
    }

    mutable std::mutex mu_;
    std::vector<std::byte> buf_;
    tier::Slab slab_;
    std::unique_ptr<tier::Store> disk_;
    std::vector<uint64_t> evicted_ids_;
    int host_restores_ = 0;
    int disk_restores_ = 0;
};

void test_loop_l123_host_spill_disk_restore_and_restart() {
    test::TempDir tmp("engine_loop_l123_spill");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;

    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 256,
                                 .mapped_kv_pages = 256,
                                 .checkpoint_slots = 1};

    auto make_prompt = [](int len, int32_t base) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    auto payload_byte_for = [](std::span<const int32_t> tokens) -> std::byte {
        uint32_t h = 2166136261u;
        for (int32_t t : tokens) h = (h ^ static_cast<uint32_t>(t)) * 16777619u;
        return static_cast<std::byte>((h & 0xFEu) | 1u);
    };

    const std::vector<int32_t> p_a = make_prompt(64, 1000);
    const std::vector<int32_t> p_b = make_prompt(64, 2000);
    const std::vector<int32_t> p_c = make_prompt(64, 3000);
    const std::vector<int32_t> p_d = make_prompt(64, 4000);
    const std::vector<int32_t> p_short = make_prompt(32, 5000);
    const std::vector<int32_t> p_warm_short = make_prompt(32, 6000);
    const auto sink = [](std::span<const int32_t>) { return true; };

    auto make_ops = [&](SlabAndDiskStore& st, std::atomic<int>& corrupt_mismatch) {
        engine::LoopHostOps ops{};
        ops.park_pages = [&, payload_byte_for](const tier::Entry& entry,
                                               std::span<const int32_t> pids,
                                               std::optional<models::SlotRef>, uint64_t prot,
                                               uint64_t& out_id) {
            const std::byte tag = payload_byte_for(entry.tokens);
            std::vector<std::byte> blob(pids.size() * 64u, tag);
            const auto id = st.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&, payload_byte_for](uint64_t id, std::span<const int32_t> pids,
                                                  std::optional<models::SlotRef>, CancelToken) {
            const auto meta = st.meta(id);
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0});
            if (!st.restore_bytes(id, blob)) return false;
            if (meta != nullptr) {
                const std::byte expected = payload_byte_for(meta->entry.tokens);
                for (std::byte b : blob) {
                    if (b != expected) {
                        corrupt_mismatch.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                }
            }
            return true;
        };
        return ops;
    };

    const engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                 .min_park_tokens = 64,
                                 .cache_isolation = tier::CacheIsolation::tenant};

    {
        auto disk = tier::disk::open(tmp.path(), 4096, fp);
        SlabAndDiskStore store(512, std::move(disk));
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 256, 256, 1, 0});
        std::atomic<int> corrupt_mismatch{0};
        auto loop_owner = std::make_unique<engine::Loop>(runtime, nullptr, &store, cfg,
                                                         make_ops(store, corrupt_mismatch));
        engine::Loop& loop = *loop_owner;

        (void)loop.generate(Prompt{.ids = p_a, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        auto p_a_l1 = p_a;
        p_a_l1.push_back(77);
        const GenerateStats l1_hit =
            loop.generate(Prompt{.ids = p_a_l1, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(l1_hit.reused_tokens, 64);
        SEPPIA_TEST_CHECK(l1_hit.reuse == ReuseMode::extend ||
                          l1_hit.reuse == ReuseMode::checkpoint);

        (void)loop.generate(Prompt{.ids = p_b, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 1);
        SEPPIA_TEST_EQ(store.stats().disk->slots_used, 0);

        auto p_a_l2 = p_a;
        p_a_l2.push_back(88);
        const GenerateStats l2_hit =
            loop.generate(Prompt{.ids = p_a_l2, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(l2_hit.reused_tokens, 64);
        SEPPIA_TEST_CHECK(l2_hit.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(l2_hit.reuse_location == tier::Location::host_ram);
        SEPPIA_TEST_EQ(store.host_restores(), 1);
        SEPPIA_TEST_EQ(store.disk_restores(), 0);

        (void)loop.generate(Prompt{.ids = p_c, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = p_d, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = make_prompt(64, 4500), .tenant_ns = 10}, 2, Sampling{},
                            {}, sink);
        SEPPIA_TEST_CHECK(store.stats().disk->slots_used >= 1);

        auto p_a_l3 = p_a;
        p_a_l3.push_back(99);
        const GenerateStats l3_hit =
            loop.generate(Prompt{.ids = p_a_l3, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(l3_hit.reused_tokens, 64);
        SEPPIA_TEST_CHECK(l3_hit.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(l3_hit.reuse_location == tier::Location::disk);
        SEPPIA_TEST_EQ(store.disk_restores(), 1);

        loop.clear_caches(tier::TierMask::l1_vram);
        auto p_a_promoted = p_a;
        p_a_promoted.push_back(101);
        const GenerateStats promoted_hit =
            loop.generate(Prompt{.ids = p_a_promoted, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(promoted_hit.reused_tokens, 64);
        SEPPIA_TEST_CHECK(promoted_hit.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(promoted_hit.reuse_location == tier::Location::host_ram);
        SEPPIA_TEST_EQ(store.host_restores(), 2);
        SEPPIA_TEST_EQ(store.disk_restores(), 1);

        (void)store.flush_to_disk();
        loop.clear_caches(tier::TierMask::l1_vram);
        const auto after_flush =
            loop.generate(Prompt{.ids = p_a_promoted, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(after_flush.reused_tokens, 64);
        SEPPIA_TEST_CHECK(after_flush.reuse_location == tier::Location::host_ram);

        (void)loop.generate(Prompt{.ids = p_short, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(loop.warm_prefix(p_warm_short, 10).parked);
        SEPPIA_TEST_EQ(corrupt_mismatch.load(), 0);
    }

    {
        auto reopened_disk = tier::disk::open(tmp.path(), 4096, fp);
        SlabAndDiskStore reopened_store(512, std::move(reopened_disk));
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 256, 256, 1, 0});
        std::atomic<int> corrupt_mismatch{0};
        auto loop_owner = std::make_unique<engine::Loop>(
            runtime, nullptr, &reopened_store, cfg, make_ops(reopened_store, corrupt_mismatch));
        engine::Loop& loop = *loop_owner;

        auto q_warm = p_warm_short;
        q_warm.push_back(555);
        const GenerateStats warm_hit =
            loop.generate(Prompt{.ids = q_warm, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(warm_hit.reused_tokens, 32);
        SEPPIA_TEST_CHECK(warm_hit.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(warm_hit.reuse_location == tier::Location::disk);

        auto q_short = p_short;
        q_short.push_back(556);
        const GenerateStats short_miss =
            loop.generate(Prompt{.ids = q_short, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(short_miss.reused_tokens, 0);
        SEPPIA_TEST_CHECK(short_miss.reuse == ReuseMode::none);

        auto q_a = p_a;
        q_a.push_back(557);
        const GenerateStats cross_tenant_miss =
            loop.generate(Prompt{.ids = q_a, .tenant_ns = 999}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(cross_tenant_miss.reused_tokens, 0);

        const GenerateStats cold_restart_hit =
            loop.generate(Prompt{.ids = q_a, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(cold_restart_hit.reused_tokens, 64);
        SEPPIA_TEST_CHECK(cold_restart_hit.reuse == ReuseMode::parked);
        SEPPIA_TEST_CHECK(cold_restart_hit.reuse_location == tier::Location::disk);

        for (const auto& it : std::filesystem::directory_iterator(tmp.path())) {
            if (it.is_regular_file() && it.path().extension() == ".kv") {
                std::filesystem::remove(it.path());
            }
        }
        loop.clear_caches(tier::TierMask::l1_vram | tier::TierMask::l2_ram);
        auto q_b = p_b;
        q_b.push_back(777);
        const GenerateStats missing_fallback =
            loop.generate(Prompt{.ids = q_b, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(missing_fallback.reused_tokens, 0);
        SEPPIA_TEST_CHECK(missing_fallback.reuse == ReuseMode::none);
        SEPPIA_TEST_EQ(corrupt_mismatch.load(), 0);
    }

    {
        test::TempDir zdr_tmp("engine_loop_zdr_bypass");
        auto disk = tier::disk::open(zdr_tmp.path(), 4096, fp);
        SlabAndDiskStore store(512, std::move(disk));
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 256, 256, 1, 0});
        std::atomic<int> corrupt_mismatch{0};
        const engine::LoopConfig zdr_cfg{.prefill_chunk_tokens = 128,
                                         .min_park_tokens = 32,
                                         .cache_isolation = tier::CacheIsolation::off};
        auto loop_owner = std::make_unique<engine::Loop>(runtime, nullptr, &store, zdr_cfg,
                                                         make_ops(store, corrupt_mismatch));
        engine::Loop& loop = *loop_owner;

        SEPPIA_TEST_CHECK(!loop.warm_prefix(p_a, 10).parked);
        (void)loop.generate(Prompt{.ids = p_a, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        auto q_a = p_a;
        q_a.push_back(42);
        const GenerateStats s2 =
            loop.generate(Prompt{.ids = q_a, .tenant_ns = 10}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s2.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s2.reuse == ReuseMode::none);
        SEPPIA_TEST_EQ(loop.force_park_to_disk(), std::size_t{0});
        SEPPIA_TEST_EQ(store.stats().host->slots_used, 0);
        SEPPIA_TEST_EQ(store.stats().disk->slots_used, 0);
    }
}

void test_loop_l123_concurrent_tsan() {
    test::TempDir tmp("engine_loop_l123_tsan");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;

    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 256,
                                 .mapped_kv_pages = 256,
                                 .checkpoint_slots = 2};

    auto disk = tier::disk::open(tmp.path(), 2048, fp);
    SlabAndDiskStore store(512, std::move(disk));
    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 256, 256, 2, 0});

    engine::LoopHostOps ops{};
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
        std::vector<std::byte> blob(pids.size() * 64u,
                                    static_cast<std::byte>((entry.tenant_ns & 0x7Fu) + 1u));
        const auto id = store.park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) {
        std::vector<std::byte> blob(pids.size() * 64u);
        return store.restore_bytes(id, blob);
    };

    const engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                 .min_park_tokens = 64,
                                 .cache_isolation = tier::CacheIsolation::tenant};
    engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

    constexpr int k_threads = 8;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> errors{0};
    std::vector<std::thread> clients;
    clients.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        clients.emplace_back([&, t] {
            try {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                const uint64_t tenant = static_cast<uint64_t>(1 + (t % 3));
                for (int i = 0; i < 6; ++i) {
                    std::vector<int32_t> prompt(65);
                    for (int k = 0; k < 64; ++k) {
                        prompt[static_cast<std::size_t>(k)] = 1000 * (t % 4) + k;
                    }
                    prompt[64] = 9000 + t * 32 + i;
                    const GenerateStats st = loop.generate(
                        Prompt{.ids = prompt, .tenant_ns = tenant}, 2, Sampling{}, {},
                        [](std::span<const int32_t>) { return true; });
                    if (st.generated_tokens != 2) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    const tier::Stats ts = store.stats();
                    if (ts.host->used_bytes > ts.host->budget_bytes ||
                        ts.disk->used_bytes > ts.disk->budget_bytes) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (t == 0 && i == 3) (void)loop.force_park_to_disk();
                }
            } catch (...) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < k_threads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (std::thread& c : clients) c.join();

    SEPPIA_TEST_EQ(errors.load(std::memory_order_acquire), 0);
    loop.kv_pool().verify_invariants();
}

void test_loop_terminal_finish_callback_false_matrix() {
    auto make_prompt = [](int32_t tag, int len) {
        std::vector<int32_t> p(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) p[static_cast<std::size_t>(i)] = tag + i;
        return p;
    };

    const auto make_spec = [] {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 128;
        spec.checkpoint_slots = 2;
        return spec;
    };

    struct Case {
        const char* name;
        int max_ctx;
        int prompt_len;
        int max_new;
        int stop_at_gen_idx;
        int return_false_at_gen_idx;
        FinishReason expect_reason;
        bool expect_extend;
        bool is_solo_spec = false;
        CancelReason cancel = CancelReason::none;
    };

    const std::array<Case, 15> cases{{
        {"prefill_stop_cb_false", 256, 24, 8, 1, 1, FinishReason::stop, true},
        {"prefill_length_cb_false", 256, 24, 1, 0, 1, FinishReason::length, true},
        {"prefill_cancel_cb_false", 256, 24, 8, 0, 1, FinishReason::cancelled, false},
        {"decode_stop_cb_false", 256, 24, 8, 4, 4, FinishReason::stop, true},
        {"decode_length_cb_false", 256, 24, 4, 0, 4, FinishReason::length, true},
        {"decode_ctx_limit_cb_false", 28, 24, 16, 0, 4, FinishReason::ctx_limit, true},
        {"decode_mid_cancel_cb_false", 256, 24, 8, 0, 3, FinishReason::cancelled, false},
        {"solo_length", 256, 24, 5, 0, 5, FinishReason::length, true, true},
        {"solo_stop", 256, 24, 4, 4, 4, FinishReason::stop, true, true},
        {"solo_parser_stop", 256, 24, 4, 4, 4, FinishReason::stop, true, true,
         CancelReason::stop_sequence},
        {"solo_ctx_limit", 28, 24, 16, 0, 4, FinishReason::ctx_limit, true, true},
        {"solo_mid_cancel", 256, 24, 8, 0, 3, FinishReason::cancelled, false, true},
        {"solo_cancel_at_limit", 256, 24, 5, 0, 5, FinishReason::cancelled, false, true,
         CancelReason::client_disconnect},
        {"decode_cancel_at_limit", 256, 24, 4, 0, 4, FinishReason::cancelled, false, false,
         CancelReason::admin_cancel},
        {"prefill_cancel_at_limit", 256, 24, 1, 0, 1, FinishReason::cancelled, false, false,
         CancelReason::timeout},
    }};

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& tc = cases[ci];
        FakeBatchRuntime runtime(make_spec(), tc.max_ctx);
        runtime.init_batch_pool({4, 128, 128, 2, 0});
        FakeMultiSlotDrafter drafter;
        if (tc.is_solo_spec) {
            drafter.init_slots(4, 4, nullptr);
            runtime.bind_drafter(&drafter);
        }
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 64;
        auto loop_owner = std::make_unique<engine::Loop>(
            runtime, tc.is_solo_spec ? &drafter : nullptr, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        const int32_t tag = 30 + static_cast<int32_t>(ci);
        const std::vector<int32_t> prompt = make_prompt(tag, tc.prompt_len);
        std::vector<int32_t> stop_ids;
        if (tc.stop_at_gen_idx >= 1) {
            stop_ids.push_back((tag * 10 + tc.prompt_len + (tc.stop_at_gen_idx - 1)) % 900 + 1);
        }

        std::atomic<uint8_t> cancel{0};
        std::vector<int32_t> out;
        const GenerateStats st = loop.generate(
            Prompt{.ids = prompt}, tc.max_new, Sampling{.temperature = 0.0f}, stop_ids,
            [&](std::span<const int32_t> toks) {
                out.insert(out.end(), toks.begin(), toks.end());
                if (static_cast<int>(out.size()) < tc.return_false_at_gen_idx) return true;
                cancel.store(static_cast<uint8_t>(tc.cancel));
                return false;
            }, CancelToken{&cancel});
        SEPPIA_TEST_EQ(runtime.solo_spec_calls, tc.is_solo_spec ? 1 : 0);
        SEPPIA_TEST_EQ(name_of(st.finish), name_of(tc.expect_reason));
        SEPPIA_TEST_EQ(st.generated_tokens, tc.return_false_at_gen_idx);
        SEPPIA_TEST_EQ(static_cast<int>(out.size()), st.generated_tokens);

        std::vector<int32_t> follow_up = prompt;
        if (out.size() > 1) {
            follow_up.insert(follow_up.end(), out.begin(), out.end() - 1);
        }
        follow_up.push_back(777);
        follow_up.push_back(778);
        if (static_cast<int>(follow_up.size()) < tc.max_ctx) {
            const GenerateStats st2 = loop.generate(
                Prompt{.ids = follow_up}, 1, Sampling{.temperature = 0.0f}, {},
                [](std::span<const int32_t>) { return true; });
            if (tc.expect_extend) {
                SEPPIA_TEST_CHECK(st2.reuse == ReuseMode::extend);
                SEPPIA_TEST_EQ(st2.reused_tokens, tc.prompt_len + st.generated_tokens - 1);
            } else {
                SEPPIA_TEST_CHECK(st2.reuse == ReuseMode::none);
                SEPPIA_TEST_EQ(st2.reused_tokens, 0);
            }
        }
        loop.kv_pool().verify_invariants();
    }

    FakeBatchRuntime batch_rt(make_spec(), 256);
    batch_rt.init_batch_pool({4, 128, 128, 2, 0});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    auto batch_loop_owner = std::make_unique<engine::Loop>(batch_rt, nullptr, nullptr, cfg);
    engine::Loop& batch_loop = *batch_loop_owner;

    const std::vector<int32_t> p_stop = make_prompt(50, 24);
    const std::vector<int32_t> p_len = make_prompt(60, 24);
    const std::vector<int32_t> p_cancel = make_prompt(70, 24);
    const std::array<int32_t, 1> stop_tok_3{(50 * 10 + 24 + 2) % 900 + 1};

    GenerateStats r_stop{}, r_len{}, r_cancel{};
    std::exception_ptr e_stop, e_len, e_cancel;
    std::thread t_stop([&] {
        try {
            int seen = 0;
            r_stop = batch_loop.generate(
                Prompt{.ids = p_stop}, 12, Sampling{.temperature = 0.0f}, stop_tok_3,
                [&](std::span<const int32_t> toks) {
                    seen += static_cast<int>(toks.size());
                    return seen < 3;
                });
        } catch (...) {
            e_stop = std::current_exception();
        }
    });
    std::thread t_len([&] {
        try {
            int seen = 0;
            r_len = batch_loop.generate(
                Prompt{.ids = p_len}, 4, Sampling{.temperature = 0.0f}, {},
                [&](std::span<const int32_t> toks) {
                    seen += static_cast<int>(toks.size());
                    return seen < 4;
                });
        } catch (...) {
            e_len = std::current_exception();
        }
    });
    std::thread t_cancel([&] {
        try {
            int seen = 0;
            r_cancel = batch_loop.generate(
                Prompt{.ids = p_cancel}, 12, Sampling{.temperature = 0.0f}, {},
                [&](std::span<const int32_t> toks) {
                    seen += static_cast<int>(toks.size());
                    return seen < 2;
                });
        } catch (...) {
            e_cancel = std::current_exception();
        }
    });
    t_stop.join();
    t_len.join();
    t_cancel.join();
    SEPPIA_TEST_CHECK(!e_stop && !e_len && !e_cancel);
    SEPPIA_TEST_CHECK(r_stop.finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(r_len.finish == FinishReason::length);
    SEPPIA_TEST_CHECK(r_cancel.finish == FinishReason::cancelled);
    batch_loop.kv_pool().verify_invariants();
}

void test_checkpoint_save_rollback() {
    const std::vector<int32_t> prefix(64, 7);
    const std::vector<int32_t> retry(65, 7);
    const std::vector<int32_t> other(64, 8);
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 512,
                                     .mapped_kv_pages = 512,
                                     .checkpoint_slots = 1};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.kv_format_override = fmt;
        runtime.init_batch_pool({2, 512, 512, 1, 0});
        FakeHostRamStore store;
        engine::LoopHostOps ops{};
        bool fail_park = false;
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t>,
                             std::optional<models::SlotRef> slot, uint64_t, uint64_t&) {
            if (fail_park && !entry.warmed_prefix && slot &&
                slot->kind == models::SlotKind::checkpoint) {
                throw std::runtime_error("injected victim park failure");
            }
            return false;
        };
        engine::Loop loop(runtime, nullptr, &store, {.min_park_tokens = 64}, std::move(ops));
        const auto check_failed_save = [&](const std::vector<int32_t>& tokens) {
            const auto& pool = loop.kv_pool();
            const auto after = pool.stats();
            SEPPIA_TEST_EQ(after.checkpoint_slots_used, 0);
            SEPPIA_TEST_EQ(after.active_slots, 0);
            SEPPIA_TEST_EQ(after.active_pages, 0);
            SEPPIA_TEST_EQ(after.free_pages + after.cached_unpinned_pages, after.mapped_pages);
            if (kv::is_sealed(fmt)) SEPPIA_TEST_EQ(after.free_pages, after.mapped_pages);
            SEPPIA_TEST_EQ(pool.find_checkpoint_slot(tokens, {}, 1), -1);
            pool.verify_invariants();
        };

        runtime.on_copy_slot = [](models::SlotRef dst, models::SlotRef) {
            if (dst.kind == models::SlotKind::checkpoint) {
                throw std::runtime_error("injected checkpoint save failure");
            }
        };
        SEPPIA_TEST_THROWS(loop.warm_prefix(prefix, 1), std::runtime_error);
        runtime.on_copy_slot = {};
        check_failed_save(prefix);
        if (kv::is_sealed(fmt)) {
            runtime.fail_page_copy = true;
            SEPPIA_TEST_THROWS(loop.warm_prefix(prefix, 1), std::runtime_error);
            runtime.fail_page_copy = false;
            check_failed_save(prefix);
        }
        SEPPIA_TEST_EQ(loop.warm_prefix(retry, 1).reused_tokens, 0);
        const int copies = runtime.copy_slot_calls;
        (void)loop.warm_prefix(prefix, 1);
        SEPPIA_TEST_EQ(runtime.copy_slot_calls, copies);
        if (kv::is_sealed(fmt)) {
            runtime.fail_page_copy = true;
            SEPPIA_TEST_THROWS(loop.warm_prefix(retry, 1), std::runtime_error);
            runtime.fail_page_copy = false;
            const auto after = loop.kv_pool().stats();
            SEPPIA_TEST_EQ(after.checkpoint_slots_used, 1);
            SEPPIA_TEST_EQ(after.active_slots, 0);
            SEPPIA_TEST_EQ(after.active_pages, 0);
            SEPPIA_TEST_EQ(after.free_pages, after.mapped_pages - 4);
            loop.kv_pool().verify_invariants();
        }
        SEPPIA_TEST_EQ(loop.warm_prefix(retry, 1).reused_tokens, 64);
        const int before_park = runtime.copy_slot_calls;
        fail_park = true;
        SEPPIA_TEST_THROWS(loop.warm_prefix(other, 1), std::runtime_error);
        fail_park = false;
        SEPPIA_TEST_EQ(runtime.copy_slot_calls, before_park);
        check_failed_save(other);
        SEPPIA_TEST_EQ(loop.warm_prefix(std::vector<int32_t>(65, 8), 1).reused_tokens, 0);
        loop.clear_caches();
        const auto cleared = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(cleared.free_pages, cleared.mapped_pages);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_checkpoint_all_kv_formats() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 512;
        spec.mapped_kv_pages = 512;
        spec.checkpoint_slots = 2;

        FakeBatchRuntime runtime(spec, 4096);
        runtime.kv_format_override = fmt;
        runtime.init_batch_pool({4, 512, 512, 2, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 2048;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        const int initial_free = loop.kv_pool().stats().free_pages;
        std::vector<int32_t> prompt_a(1033);
        for (int i = 0; i < 1033; ++i) prompt_a[static_cast<std::size_t>(i)] = 100 + (i % 700);
        std::vector<int32_t> prompt_b(520);
        for (int i = 0; i < 520; ++i) prompt_b[static_cast<std::size_t>(i)] = 850 + (i % 100);

        const GenerateStats st_a1 = loop.generate(
            Prompt{.ids = prompt_a}, 2, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(st_a1.reuse == ReuseMode::none);
        SEPPIA_TEST_EQ(st_a1.reused_tokens, 0);
        SEPPIA_TEST_CHECK(loop.kv_pool().stats().checkpoint_slots_used >= 1);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_CHECK(runtime.copy_kv_pages_calls >= 1);
        }

        const GenerateStats st_b = loop.generate(
            Prompt{.ids = prompt_b}, 2, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(st_b.reuse == ReuseMode::none);

        const int copies_before_restore = runtime.copy_kv_pages_calls;
        const GenerateStats st_a2 = loop.generate(
            Prompt{.ids = prompt_a}, 2, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(st_a2.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st_a2.reused_tokens, 1024);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_CHECK(runtime.copy_kv_pages_calls > copies_before_restore);
        }

        const GenerateStats st_b2 = loop.generate(
            Prompt{.ids = prompt_b}, 2, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(st_b2.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st_b2.reused_tokens, 512);

        std::vector<int32_t> prompt_a_ext = prompt_a;
        for (int i = 0; i < 40; ++i) prompt_a_ext.push_back(920 + (i % 50));
        const GenerateStats st_ext = loop.generate(
            Prompt{.ids = prompt_a_ext}, 2, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(st_ext.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st_ext.reused_tokens, 1024);

        SEPPIA_TEST_EQ(loop.kv_pool().stats().checkpoint_slots_used, 2);
        std::vector<int32_t> split_a(1100);
        for (int i = 0; i < 1100; ++i) split_a[static_cast<std::size_t>(i)] = 2000 + (i % 900);
        std::vector<int32_t> split_b = split_a;
        split_b[1050] = 3999;
        const auto generate_split = [&](const std::vector<int32_t>& ids) {
            Prompt prompt{.ids = ids};
            prompt.checkpoint_splits = {1024, 0, 0, 0};
            prompt.checkpoint_split_count = 1;
            return loop.generate(prompt, 2, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; });
        };
        (void)generate_split(split_a);
        const GenerateStats st_split = generate_split(split_b);
        SEPPIA_TEST_CHECK(st_split.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st_split.reused_tokens, 1024);

        loop.clear_caches();
        const KvPoolStats cleared = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(cleared.free_pages, initial_free);
        SEPPIA_TEST_EQ(cleared.active_pages, 0);
        SEPPIA_TEST_EQ(cleared.cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(cleared.checkpoint_slots_used, 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_want_logprobs_without_top_k() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;
    FakeBatchRuntime runtime(spec, 4096);
    runtime.supports_logprobs_override = true;
    runtime.init_batch_pool({4, 64, 64, 0, 0});
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 512;
    engine::Loop loop(runtime, nullptr, nullptr, cfg);
    const std::vector<int32_t> prompt = {11, 12, 13, 14};
    const std::vector<int32_t> prompt2 = {21, 22, 23, 24};

    int sample_calls = 0;
    int step_calls = 0;
    runtime.on_sample_slot_logits = [&](int32_t, const models::SlotSampling& ss) {
        ++sample_calls;
        SEPPIA_TEST_CHECK(ss.want_logprobs);
        SEPPIA_TEST_EQ(ss.logprobs_top_k, 0);
    };
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        ++step_calls;
        SEPPIA_TEST_EQ(req.active_slots, 1);
        SEPPIA_TEST_CHECK(req.sampling[0].want_logprobs);
        SEPPIA_TEST_EQ(req.sampling[0].logprobs_top_k, 0);
    };

    std::vector<TokenLogprob> seen_lp;
    Sampling lp_only{};
    lp_only.temperature = 0.0f;
    lp_only.logprobs = true;
    lp_only.logprobs_top_k = 0;
    const GenerateStats st = loop.generate(
        Prompt{.ids = prompt}, 4, lp_only, {},
        [](std::span<const int32_t>) { return true; }, {}, {},
        [&](std::span<const TokenLogprob> rows) {
            seen_lp.insert(seen_lp.end(), rows.begin(), rows.end());
        });
    SEPPIA_TEST_EQ(st.generated_tokens, 4);
    SEPPIA_TEST_EQ(sample_calls, 1);
    SEPPIA_TEST_EQ(step_calls, 3);
    SEPPIA_TEST_EQ(seen_lp.size(), std::size_t{4});
    for (const TokenLogprob& row : seen_lp) {
        SEPPIA_TEST_CHECK(row.token_id > 0);
        SEPPIA_TEST_CHECK(row.top.empty());
    }

    runtime.on_sample_slot_logits = [&](int32_t, const models::SlotSampling& ss) {
        SEPPIA_TEST_CHECK(!ss.want_logprobs);
        SEPPIA_TEST_EQ(ss.logprobs_top_k, 0);
    };
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        SEPPIA_TEST_CHECK(!req.sampling[0].want_logprobs);
        SEPPIA_TEST_EQ(req.sampling[0].logprobs_top_k, 0);
    };
    seen_lp.clear();
    Sampling no_lp{};
    no_lp.temperature = 0.0f;
    no_lp.logprobs = false;
    no_lp.logprobs_top_k = 5;
    (void)loop.generate(
        Prompt{.ids = prompt2}, 2, no_lp, {},
        [](std::span<const int32_t>) { return true; }, {}, {},
        [&](std::span<const TokenLogprob> rows) {
            seen_lp.insert(seen_lp.end(), rows.begin(), rows.end());
        });
    SEPPIA_TEST_CHECK(seen_lp.empty());
}

class PolicyTestDrafter final : public draft::Drafter {
  public:
    explicit PolicyTestDrafter(int max_draft_tokens = 4) : max_tokens_(max_draft_tokens) {}

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return 0xBEEFULL; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    draft::SlotCaps slot_caps() const noexcept override { return {8, 0, 0}; }
    void init_slots(int neural_slots, int, Stream) override {
        tags_.assign(static_cast<std::size_t>(std::max(1, neural_slots)), 0);
    }
    void reset_slot(int32_t slot_id, Stream) override {
        if (slot_id >= 0 && static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = 0;
        }
    }
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t*, Stream) override {
        if (start_pos == 0 && !tokens.empty() && slot_id >= 0 &&
            static_cast<std::size_t>(slot_id) < tags_.size()) {
            tags_[static_cast<std::size_t>(slot_id)] = tokens[0];
        }
    }
    void propose_slots(draft::Source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens, Stream) override {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& ps = slots[i];
            const int32_t tag =
                (ps.slot_id >= 0 && static_cast<std::size_t>(ps.slot_id) < tags_.size())
                    ? tags_[static_cast<std::size_t>(ps.slot_id)]
                    : 0;
            const bool should_match = match_tag_fn ? match_tag_fn(tag) : true;
            const int k = std::min(ps.max_draft_tokens, max_tokens_);
            out_counts[i] = k;
            for (int j = 0; j < k; ++j) {
                const int32_t expected = (tag * 10 + ps.token_pos + 1 + j) % 900 + 1;
                out_tokens[i * static_cast<std::size_t>(slot_stride_tokens) +
                           static_cast<std::size_t>(j)] = should_match ? expected : 999;
                const float conf =
                    (static_cast<std::size_t>(j) < step_confs.size()) ? step_confs[j] : 0.95f;
                out_confs[i * static_cast<std::size_t>(slot_stride_tokens) +
                          static_cast<std::size_t>(j)] = conf;
            }
        }
    }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

    std::function<bool(int32_t)> match_tag_fn;
    std::vector<float> step_confs;

  private:
    int max_tokens_ = 4;
    std::vector<int32_t> tags_;
};

void test_loop_spec_gate_warm_hysteresis_and_request_reset() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 0;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.allow_solo_logits_override = false;
    runtime.init_batch_pool({4, 128, 128, 0, 32});

    std::atomic<bool> allow_tag33{false};
    PolicyTestDrafter drafter(3);
    drafter.init_slots(4, 0, nullptr);
    drafter.match_tag_fn = [&allow_tag33](int32_t tag) noexcept {
        return tag != 11 && (tag != 33 || allow_tag33.load(std::memory_order_acquire));
    };
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    std::vector<int32_t> prompt_bad(20, 11);
    const GenerateStats st_bad = loop.generate(
        Prompt{.ids = prompt_bad}, 20, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(st_bad.generated_tokens, 20);
    SEPPIA_TEST_EQ(st_bad.spec_rounds, draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_EQ(st_bad.spec_accepted_tokens, 0);

    std::vector<int32_t> prompt_good(20, 22);
    const GenerateStats st_good = loop.generate(
        Prompt{.ids = prompt_good}, 20, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(st_good.generated_tokens, 20);
    SEPPIA_TEST_CHECK(st_good.spec_rounds > 0);
    SEPPIA_TEST_CHECK(st_good.spec_accepted_tokens > 0);

    std::vector<int32_t> prompt_bad2(20, 33);
    std::vector<int32_t> prompt_bad2_ext = prompt_bad2;
    const GenerateStats st_bad2 = loop.generate(
        Prompt{.ids = prompt_bad2}, 20, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            prompt_bad2_ext.insert(prompt_bad2_ext.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(st_bad2.spec_rounds, draft::k_spec_min_warm_rounds);

    allow_tag33.store(true, std::memory_order_release);
    prompt_bad2_ext.push_back(77);
    const GenerateStats st_idle_reuse = loop.generate(
        Prompt{.ids = prompt_bad2_ext}, 16, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(st_idle_reuse.generated_tokens, 16);
    SEPPIA_TEST_EQ(st_idle_reuse.reuse, ReuseMode::extend);
    SEPPIA_TEST_CHECK(st_idle_reuse.spec_rounds > 0);
    SEPPIA_TEST_CHECK(st_idle_reuse.spec_accepted_tokens > 0);
}

void test_loop_spec_gate_concurrent_slot_isolation() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 0;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime runtime(spec);
    runtime.allow_solo_logits_override = false;
    runtime.prefill_delay_ms = 2;
    runtime.init_batch_pool({4, 128, 128, 0, 32});

    PolicyTestDrafter drafter(3);
    drafter.init_slots(4, 0, nullptr);
    drafter.match_tag_fn = [](int32_t tag) noexcept { return tag == 30; };
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
    engine::Loop& loop = *loop_owner;

    GenerateStats st_bad{};
    GenerateStats st_good{};
    std::thread t_bad([&] {
        std::vector<int32_t> p(24, 10);
        st_bad = loop.generate(Prompt{.ids = p}, 24, Sampling{.temperature = 0.0f}, {},
                               [](std::span<const int32_t>) { return true; });
    });
    std::thread t_good([&] {
        std::vector<int32_t> p(24, 30);
        st_good = loop.generate(Prompt{.ids = p}, 24, Sampling{.temperature = 0.0f}, {},
                                [](std::span<const int32_t>) { return true; });
    });
    t_bad.join();
    t_good.join();

    SEPPIA_TEST_EQ(st_bad.generated_tokens, 24);
    SEPPIA_TEST_EQ(st_bad.spec_accepted_tokens, 0);
    SEPPIA_TEST_CHECK(st_bad.spec_rounds >= draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(st_bad.spec_rounds < 20);

    SEPPIA_TEST_EQ(st_good.generated_tokens, 24);
    SEPPIA_TEST_CHECK(st_good.spec_rounds > 0);
    SEPPIA_TEST_CHECK(st_good.spec_accepted_tokens > 0);
}

void test_loop_spec_gate_confidence_early_stop_cutoff() {
    auto run_with_min_conf = [](float min_conf) {
        models::BatchSpec spec{};
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 128;
        spec.max_neural_spec_slots = 4;
        spec.max_suffix_spec_slots = 0;
        spec.max_spec_verify_rows = 32;

        FakeBatchRuntime runtime(spec);
        runtime.allow_solo_logits_override = false;
        runtime.init_batch_pool({4, 128, 128, 0, 32});
        int max_drafts_seen = 0;
        runtime.on_step_batch = [&](const models::BatchRequest& req) {
            for (int i = 0; i < req.active_slots; ++i) {
                max_drafts_seen =
                    std::max(max_drafts_seen, req.slots[static_cast<std::size_t>(i)].draft_tokens);
            }
        };

        PolicyTestDrafter drafter(4);
        drafter.init_slots(4, 0, nullptr);
        drafter.step_confs = {0.95f, 0.90f, 0.10f, 0.05f};
        runtime.bind_drafter(&drafter);

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 64;
        cfg.use_multi_slot_spec = true;
        cfg.spec_policy.min_confidence = min_conf;
        auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg);
        engine::Loop& loop = *loop_owner;

        std::vector<int32_t> p(20, 44);
        const GenerateStats st = loop.generate(
            Prompt{.ids = p}, 16, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 16);
        return max_drafts_seen;
    };

    const int default_max = run_with_min_conf(0.0f);
    const int cutoff_max = run_with_min_conf(0.50f);
    SEPPIA_TEST_CHECK(default_max > 2);
    SEPPIA_TEST_EQ(cutoff_max, 2);
}

void test_loop_spec_gate_noisy_probe_confirm_with_clock() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 0;
    spec.max_spec_verify_rows = 32;

    std::atomic<int64_t> clock_us{1000000};
    const auto base_tp = std::chrono::steady_clock::now();
    engine::ClockFn mock_clock = [&clock_us, base_tp]() {
        return base_tp + std::chrono::microseconds(clock_us.load(std::memory_order_acquire));
    };

    FakeBatchRuntime runtime(spec);
    runtime.allow_solo_logits_override = false;
    runtime.init_batch_pool({4, 128, 128, 0, 32});

    int spec_step_idx = 0;
    int plain_step_idx = 0;
    runtime.on_step_batch = [&](const models::BatchRequest& req) {
        const bool is_spec = req.is_spec_verify();
        if (is_spec) {
            ++spec_step_idx;
            const int64_t step_us =
                (spec_step_idx <= 8) ? ((spec_step_idx % 2 == 1) ? 20000 : 10000) : 17000;
            clock_us.fetch_add(step_us, std::memory_order_acq_rel);
        } else {
            ++plain_step_idx;
            clock_us.fetch_add(9090, std::memory_order_acq_rel);
        }
    };

    PolicyTestDrafter drafter(1);
    drafter.init_slots(4, 0, nullptr);
    int propose_call = 0;
    drafter.match_tag_fn = [&propose_call](int32_t) noexcept {
        ++propose_call;
        if (propose_call <= 8) return (propose_call % 2 == 1);
        return true;
    };
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg,
                                                     engine::LoopHostOps{}, mock_clock);
    engine::Loop& loop = *loop_owner;

    std::vector<int32_t> p(20, 55);
    const GenerateStats st = loop.generate(
        Prompt{.ids = p}, 35, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(st.generated_tokens, 35);
    SEPPIA_TEST_EQ(plain_step_idx, draft::k_spec_default_plain_probe_rounds);
    SEPPIA_TEST_CHECK(st.spec_rounds >= draft::k_spec_min_warm_rounds +
                                            draft::k_spec_default_confirm_rounds);
    SEPPIA_TEST_CHECK(st.spec_accepted_tokens > 0);
}

void test_loop_solo_spec_policy_pause_and_paged_run2_renewal() {
    models::BatchSpec spec{};
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;
    spec.max_neural_spec_slots = 0;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 32;

    std::atomic<int64_t> clock_us{1000000};
    const auto base_tp = std::chrono::steady_clock::now();
    engine::ClockFn mock_clock = [&clock_us, base_tp]() {
        return base_tp + std::chrono::microseconds(clock_us.load(std::memory_order_acquire));
    };

    FakeBatchRuntime runtime(spec);
    runtime.supports_paged_solo_spec_override = true;
    runtime.init_batch_pool({4, 128, 128, 0, 32});

    std::atomic<int> accepted_drafts_per_round{1};
    std::atomic<int> last_run_plain_steps{0};
    std::atomic<bool> saw_non_identity_pages{false};

    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        for (std::size_t i = 0; i < req.page_ids.size(); ++i) {
            if (req.page_ids[i] != static_cast<int32_t>(i)) {
                saw_non_identity_pages.store(true, std::memory_order_release);
                break;
            }
        }
    };

    runtime.on_run_spec_decode =
        [&](const float*, int start_pos, int max_new_tokens, const Sampling&,
            std::span<const int32_t>, draft::Drafter&,
            const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
            std::span<const int32_t>, const models::SpecRoundHook* hook) -> models::SpecStats {
        SEPPIA_TEST_CHECK(hook != nullptr);
        SEPPIA_TEST_CHECK(hook->spec_policy != nullptr);
        SEPPIA_TEST_CHECK(hook->clock != nullptr);
        draft::SpecGate* policy = hook->spec_policy;

        models::SpecStats st{};
        int pos = start_pos;
        int plain_steps = 0;
        const int32_t first_tok = 100;
        (void)on_tokens(std::span<const int32_t>(&first_tok, 1));
        st.generated_tokens = 1;

        while (st.generated_tokens < max_new_tokens) {
            const int rem = max_new_tokens - st.generated_tokens;
            const int max_verify = std::min(4, rem);
            if (hook->before_round && !hook->before_round(pos, max_verify)) break;

            const bool want_spec = policy->should_speculate() && (max_verify > 1);
            const auto t0 = hook->clock();
            int emitted = 1;
            int accepted_drafts = 0;
            if (want_spec) {
                const int k_draft = policy->choose_draft_depth(std::min(3, max_verify - 1));
                accepted_drafts =
                    std::min(k_draft, accepted_drafts_per_round.load(std::memory_order_acquire));
                emitted = 1 + accepted_drafts;
                clock_us.fetch_add(18660, std::memory_order_acq_rel);
                const auto t1 = hook->clock();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                policy->observe_spec_round(k_draft, accepted_drafts, ms);
                ++st.rounds;
                st.accepted_tokens += accepted_drafts;
            } else {
                ++plain_steps;
                clock_us.fetch_add(5310, std::memory_order_acq_rel);
                const auto t1 = hook->clock();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                policy->observe_plain_round(1, ms);
            }

            std::array<int32_t, 4> toks{};
            for (int i = 0; i < emitted; ++i) {
                toks[static_cast<std::size_t>(i)] = 100 + ((pos + i) % 500);
            }
            const auto span =
                std::span<const int32_t>(toks.data(), static_cast<std::size_t>(emitted));
            (void)on_tokens(span);
            pos += emitted;
            st.generated_tokens += emitted;
            if (hook->after_round && !hook->after_round(pos, span)) break;
        }
        last_run_plain_steps.store(plain_steps, std::memory_order_release);
        st.finish = FinishReason::length;
        return st;
    };

    PolicyTestDrafter drafter(3);
    drafter.init_slots(0, 4, nullptr);
    runtime.bind_drafter(&drafter);

    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 64;
    cfg.use_multi_slot_spec = true;
    auto loop_owner = std::make_unique<engine::Loop>(runtime, &drafter, nullptr, cfg,
                                                     engine::LoopHostOps{}, mock_clock);
    engine::Loop& loop = *loop_owner;

    accepted_drafts_per_round.store(1, std::memory_order_release);
    std::vector<int32_t> prompt1(32, 11);
    const GenerateStats st1 = loop.generate(
        Prompt{.ids = prompt1}, 40, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(runtime.solo_spec_calls, 1);
    SEPPIA_TEST_EQ(st1.generated_tokens, 40);
    SEPPIA_TEST_EQ(st1.spec_rounds, draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(last_run_plain_steps.load(std::memory_order_acquire) >
                      draft::k_spec_default_plain_probe_rounds);
    SEPPIA_TEST_CHECK(!saw_non_identity_pages.load(std::memory_order_acquire));

    accepted_drafts_per_round.store(1, std::memory_order_release);
    std::vector<int32_t> prompt2(32, 22);
    const GenerateStats st2 = loop.generate(
        Prompt{.ids = prompt2}, 40, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_CHECK(saw_non_identity_pages.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(runtime.solo_spec_calls, 2);
    SEPPIA_TEST_EQ(st2.generated_tokens, 40);
    SEPPIA_TEST_EQ(st2.spec_rounds, draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(st2.spec_accepted_tokens == draft::k_spec_min_warm_rounds);

    accepted_drafts_per_round.store(3, std::memory_order_release);
    std::vector<int32_t> prompt3(32, 33);
    const GenerateStats st3 = loop.generate(
        Prompt{.ids = prompt3}, 41, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(runtime.solo_spec_calls, 3);
    SEPPIA_TEST_EQ(st3.generated_tokens, 41);
    SEPPIA_TEST_EQ(st3.spec_rounds, 10);
    SEPPIA_TEST_EQ(st3.spec_accepted_tokens, 30);
    SEPPIA_TEST_EQ(last_run_plain_steps.load(std::memory_order_acquire), 0);
}

void test_loop_admit_error_isolation_raii_and_tier_restore_fallback() {
    auto make_prompt = [](int len, int32_t base) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 128,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 1};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({2, 128, 128, 1, 0});
        SlabAndDiskStore store(4096, nullptr);
        const std::vector<int32_t> p_a = make_prompt(64, 1000);
        const std::vector<std::byte> blob(4u * 64u, std::byte{0x42});
        tier::Entry entry{};
        entry.tokens = p_a;
        entry.tenant_ns = 0;
        const auto source = store.park_bytes(entry, blob);
        SEPPIA_TEST_CHECK(source.has_value());

        std::atomic<int> restore_attempts{0};
        engine::LoopHostOps ops{};
        ops.restore_pages = [&](uint64_t, std::span<const int32_t>,
                                std::optional<models::SlotRef>, CancelToken) -> bool {
            if (++restore_attempts == 1) throw std::invalid_argument("payload size mismatch");
            return true;
        };
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

        auto query = p_a;
        query.push_back(77);
        SEPPIA_TEST_THROWS((void)loop.generate(Prompt{.ids = query}, 2, Sampling{}, {}, sink),
                           std::invalid_argument);
        SEPPIA_TEST_CHECK(store.meta(*source) != nullptr);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        const auto retry = loop.generate(Prompt{.ids = query}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(retry.reuse, ReuseMode::parked);
        SEPPIA_TEST_EQ(retry.reused_tokens, 64);
        SEPPIA_TEST_EQ(restore_attempts.load(std::memory_order_acquire), 2);
        loop.clear_caches();
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 128,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 2};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({2, 128, 128, 2, 0});
        std::atomic<bool> fail_restore_copy{false};
        runtime.on_copy_slot = [&](models::SlotRef dst, models::SlotRef src) {
            if (fail_restore_copy.load(std::memory_order_acquire) &&
                dst.kind == models::SlotKind::active && src.kind == models::SlotKind::checkpoint) {
                throw std::runtime_error("injected copy_slot failure");
            }
        };
        std::atomic<bool> fail_modifiers{false};
        runtime.on_set_slot_modifiers = [&](int32_t, const Sampling&, std::span<const int32_t>) {
            if (fail_modifiers.load(std::memory_order_acquire)) {
                throw std::runtime_error("injected set_slot_modifiers failure");
            }
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        const std::vector<int32_t> p_base = make_prompt(520, 100);
        (void)loop.generate(Prompt{.ids = p_base}, 2, Sampling{}, {}, sink);
        const std::vector<int32_t> p_other = make_prompt(520, 4000);
        (void)loop.generate(Prompt{.ids = p_other}, 2, Sampling{}, {}, sink);

        fail_restore_copy.store(true, std::memory_order_release);
        bool caught_copy = false;
        try {
            (void)loop.generate(Prompt{.ids = p_base}, 2, Sampling{}, {}, sink);
        } catch (const std::runtime_error& e) {
            caught_copy = std::string_view(e.what()).find("injected copy_slot failure") !=
                          std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(caught_copy);
        fail_restore_copy.store(false, std::memory_order_release);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        loop.kv_pool().verify_invariants();

        const GenerateStats recovered1 =
            loop.generate(Prompt{.ids = p_base}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(recovered1.generated_tokens, 2);
        SEPPIA_TEST_EQ(recovered1.reuse, ReuseMode::checkpoint);

        fail_modifiers.store(true, std::memory_order_release);
        bool caught_idle_mod = false;
        auto p_ext = p_base;
        p_ext.push_back(999);
        try {
            (void)loop.generate(Prompt{.ids = p_ext}, 2, Sampling{}, {}, sink);
        } catch (const std::runtime_error& e) {
            caught_idle_mod = std::string_view(e.what()).find("injected set_slot_modifiers") !=
                              std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(caught_idle_mod);
        bool caught_normal_mod = false;
        try {
            (void)loop.generate(Prompt{.ids = p_other}, 2, Sampling{}, {}, sink);
        } catch (const std::runtime_error& e) {
            caught_normal_mod = std::string_view(e.what()).find("injected set_slot_modifiers") !=
                                std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(caught_normal_mod);
        fail_modifiers.store(false, std::memory_order_release);

        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        loop.kv_pool().verify_invariants();

        const GenerateStats recovered2 =
            loop.generate(Prompt{.ids = p_other}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(recovered2.generated_tokens, 2);
        loop.clear_caches();
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 8,
                                     .mapped_kv_pages = 8,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({2, 8, 8, 0, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        bool caught_cap = false;
        try {
            (void)loop.generate(Prompt{.ids = make_prompt(256, 50)}, 2, Sampling{}, {}, sink);
        } catch (const std::invalid_argument& e) {
            caught_cap = std::string_view(e.what()).find("does not fit max_ctx 128") !=
                         std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(caught_cap);
        const GenerateStats ok =
            loop.generate(Prompt{.ids = make_prompt(32, 70)}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(ok.generated_tokens, 2);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 32,
                                     .mapped_kv_pages = 8,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({2, 32, 8, 0, 0});
        runtime.grow_kv_pages_cap = 8;
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        bool caught_grow_cap = false;
        try {
            (void)loop.generate(Prompt{.ids = make_prompt(256, 60)}, 2, Sampling{}, {}, sink);
        } catch (const std::runtime_error& e) {
            caught_grow_cap = std::string_view(e.what()).find("exceeds KV pool capacity") !=
                              std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(caught_grow_cap);
        const GenerateStats ok =
            loop.generate(Prompt{.ids = make_prompt(32, 80)}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(ok.generated_tokens, 2);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 128,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({2, 128, 128, 0, 0});
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool slot0_active = false;
        std::atomic<bool> sibling_threw{false};
        std::atomic<int> post_throw_tokens{0};
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (req.slot_id == 0) {
                {
                    std::lock_guard<std::mutex> lk(gate_mu);
                    slot0_active = true;
                }
                gate_cv.notify_all();
            }
        };
        runtime.on_step_batch = [&](const models::BatchRequest&) {
            if (!sibling_threw.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        };
        runtime.on_set_slot_modifiers = [&](int32_t slot_id, const Sampling&,
                                            std::span<const int32_t>) {
            if (slot_id == 1) {
                sibling_threw.store(true, std::memory_order_release);
                throw std::runtime_error("sibling admit failure");
            }
        };
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 64;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        GenerateStats innocent_stats{};
        std::exception_ptr innocent_err;
        std::thread innocent([&] {
            try {
                innocent_stats = loop.generate(
                    Prompt{.ids = make_prompt(32, 100)}, 1500, Sampling{}, {},
                    [&](std::span<const int32_t> toks) {
                        if (sibling_threw.load(std::memory_order_acquire)) {
                            return post_throw_tokens.fetch_add(static_cast<int>(toks.size()),
                                                               std::memory_order_acq_rel) +
                                       static_cast<int>(toks.size()) <
                                   2;
                        }
                        return true;
                    });
            } catch (...) {
                innocent_err = std::current_exception();
            }
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&] { return slot0_active; });
        }
        bool caught_sibling = false;
        try {
            (void)loop.generate(Prompt{.ids = make_prompt(32, 500)}, 2, Sampling{}, {}, sink);
        } catch (const std::runtime_error& e) {
            caught_sibling = std::string_view(e.what()).find("sibling admit failure") !=
                             std::string_view::npos;
        }
        innocent.join();

        SEPPIA_TEST_CHECK(caught_sibling);
        SEPPIA_TEST_CHECK(sibling_threw.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(innocent_err == nullptr);
        SEPPIA_TEST_CHECK(post_throw_tokens.load(std::memory_order_acquire) >= 2);
        SEPPIA_TEST_CHECK(innocent_stats.generated_tokens >= 2);
        loop.clear_caches();
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_required_pages_after_denial() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 2,
                                 .recommended_max_slots = 2,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 8};
    for (int cap : {8, 9, 10, 64}) {
        for (bool typed : {false, true}) {
            FakeBatchRuntime runtime(spec);
            runtime.init_batch_pool({2, 64, 8, 0, 0});
            std::vector<int> attempts;
            runtime.allow_kv_growth = [&](int target) {
                attempts.push_back(target);
                if (target <= cap) return true;
                if (typed) throw admission::Exhausted({}, "test KV pressure");
                return false;
            };
            std::vector<int32_t> pages;
            runtime.on_prefill = [&](const models::PrefillRequest& req) {
                pages.assign(req.page_ids.begin(), req.page_ids.end());
            };
            engine::Loop loop(runtime, nullptr, nullptr, {});
            const auto run = [&](int tokens) {
                const std::vector<int32_t> prompt(static_cast<std::size_t>(tokens), 13);
                return loop.generate(Prompt{.ids = prompt}, 1, Sampling{}, {},
                                     [](std::span<const int32_t>) { return true; });
            };
            if (cap == 8) {
                if (typed) SEPPIA_TEST_THROWS(run(144), admission::Exhausted);
                else SEPPIA_TEST_THROWS(run(144), std::runtime_error);
                SEPPIA_TEST_CHECK(pages.empty());
                SEPPIA_TEST_CHECK(attempts == std::vector<int>({64, 9, 9}));
                SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
                SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, 8);
                SEPPIA_TEST_EQ(run(32).generated_tokens, 1);
            } else {
                SEPPIA_TEST_EQ(run(144).generated_tokens, 1);
                const std::vector<int> expected = cap == 64 ? std::vector<int>{64}
                                                            : std::vector<int>{64, 9};
                SEPPIA_TEST_CHECK(attempts == expected);
                SEPPIA_TEST_EQ(pages.size(), 9u);
            }
            loop.kv_pool().verify_invariants();
        }
    }
}

void test_loop_tier_restore_kv_grow_budget() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 2,
                                 .recommended_max_slots = 2,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 20,
                                 .checkpoint_slots = 1};
    FakeBatchRuntime runtime(spec, 4096);
    runtime.init_batch_pool({2, 64, 20, 1, 0});
    SlabAndDiskStore store(4096, nullptr);

    std::vector<int32_t> prefix(384);
    for (int i = 0; i < 384; ++i) prefix[static_cast<std::size_t>(i)] = 200 + i;
    tier::Entry entry{};
    entry.tokens = prefix;
    entry.tenant_ns = 0;
    const std::vector<std::byte> blob(24u * 64u, std::byte{0x33});
    SEPPIA_TEST_CHECK(store.park_bytes(entry, blob).has_value());

    std::atomic<int> restore_calls{0};
    engine::LoopHostOps ops{};
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) {
        restore_calls.fetch_add(1, std::memory_order_acq_rel);
        std::vector<std::byte> out(pids.size() * 64u);
        return store.restore_bytes(id, out);
    };
    engine::LoopConfig cfg{};
    cfg.prefill_chunk_tokens = 512;
    engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

    std::vector<int32_t> prompt = prefix;
    for (int i = 0; i < 16; ++i) prompt.push_back(9000 + i);
    const GenerateStats st = loop.generate(Prompt{.ids = prompt}, 2, Sampling{}, {},
                                           [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(st.reuse, ReuseMode::parked);
    SEPPIA_TEST_EQ(st.reused_tokens, 384);
    SEPPIA_TEST_EQ(restore_calls.load(std::memory_order_acquire), 1);
    SEPPIA_TEST_CHECK(loop.kv_pool().stats().mapped_pages >= 25);
    loop.kv_pool().verify_invariants();
}

enum class RestoreEvent { complete, pressure, reprice, interrupted, cancel, late_cancel, fault, device };

struct TransferFault : std::runtime_error {
    TransferFault() : std::runtime_error("invalid copy after VRAM allocation") {}
};

struct RestoreCase {
    RestoreEvent event;
    std::size_t free_bytes;
    bool replace_source = false;
    SlabAndDiskStore* restart = nullptr;
};

struct RestoreProbe {
    static constexpr std::size_t k_chunk_bytes = std::size_t{16} << 20;
    static constexpr std::size_t k_tail_bytes = 256;
    static constexpr admission::Resource k_gpu{admission::ResourceKind::device};

    tier::Store& store;
    RestoreCase scenario;
    tier::Entry entry{};
    std::vector<std::byte> payload;
    std::vector<std::byte> staging;
    std::atomic<uint8_t> cancel{0};
    std::vector<uint64_t> attempts;
    uint64_t source = 0;
    int copies = 0;
    std::size_t shortfall_bytes = 0;

    RestoreProbe(tier::Store& target, RestoreCase input)
        : store(target), scenario(input), payload(k_chunk_bytes + k_tail_bytes, std::byte{0x42}),
          staging(payload.size()) {
        entry.tokens.assign(64, 61);
        entry.runtime_metadata = {7};
        payload[k_chunk_bytes - 1] = std::byte{0x18};
        payload[k_chunk_bytes] = std::byte{0x57};
        source = store.park_bytes(entry, payload).value();
    }

    void replace() {
        store.remove(source);
        if (scenario.restart != nullptr) scenario.restart->restart_host();
        payload.front() = std::byte{0x31};
        payload.back() = std::byte{0x97};
        entry.runtime_metadata = {11};
        source = store.park_bytes(entry, payload).value();
    }

    void interrupt() {
        cancel.store(static_cast<uint8_t>(CancelReason::client_disconnect), std::memory_order_release);
    }

    bool transfer(uint64_t id, CancelToken token) {
        attempts.push_back(id);
        admission::Ledger ledger({{k_gpu, admission::Account{.free_bytes = scenario.free_bytes}}});
        const auto read = [&](std::size_t offset, std::size_t bytes, const std::byte* data,
                              bool, Stream) {
            if (!data || offset > staging.size() || bytes > staging.size() - offset) {
                throw std::logic_error("restore range outside destination");
            }
            for (std::size_t pos = 0; pos < bytes; pos += k_chunk_bytes) {
                const auto count = std::min(k_chunk_bytes, bytes - pos);
                auto grant = ledger.reserve(std::array{admission::Amount{k_gpu, count}});
                grant.back([&] { std::memcpy(staging.data() + offset + pos, data + pos, count); });
                grant.release([] {});
                ++copies;
                if (copies != 1) continue;
                if (scenario.event == RestoreEvent::fault) throw TransferFault{};
                if (scenario.event == RestoreEvent::device) throw DeviceError(17, false, "transfer");
                if (scenario.event == RestoreEvent::reprice) {
                    ledger.refresh([](const admission::Limit&) {
                        return admission::Reading{.free_bytes = k_tail_bytes - 1};
                    });
                }
                if (scenario.event == RestoreEvent::cancel) interrupt();
                if (scenario.event == RestoreEvent::interrupted || token.is_requested()) return false;
            }
            return true;
        };
        bool ok = false;
        try {
            ok = store.restore_chunked(id, payload.size(), read, nullptr, token);
        } catch (const admission::Exhausted& e) {
            shortfall_bytes = e.shortfall_bytes.value_or(0);
            if (scenario.replace_source) replace();
            throw;
        }
        if (scenario.replace_source) replace();
        if (scenario.event == RestoreEvent::late_cancel) interrupt();
        return ok;
    }
};

struct RestoreTurn {
    GenerateStats stats{};
    std::vector<int32_t> tokens;
    bool has_fault = false;
};

RestoreTurn generate_turn(engine::Loop& loop, std::span<const int32_t> prompt,
                          CancelToken cancel = {}, RestoreEvent event = RestoreEvent::complete) {
    RestoreTurn turn;
    try {
        turn.stats = loop.generate(Prompt{.ids = prompt}, 3, Sampling{}, {},
                                   [&](std::span<const int32_t> tokens) {
                                       turn.tokens.insert(turn.tokens.end(), tokens.begin(), tokens.end());
                                       return true;
                                   }, cancel);
    } catch (const TransferFault&) {
        SEPPIA_TEST_EQ(event, RestoreEvent::fault);
        turn.has_fault = true;
    } catch (const DeviceError& e) {
        SEPPIA_TEST_EQ(event, RestoreEvent::device);
        SEPPIA_TEST_EQ(e.code(), 17);
        turn.has_fault = true;
    }
    return turn;
}

void check_restore(tier::Store& store, RestoreCase scenario) {
    RestoreProbe probe(store, scenario);
    const auto original = probe.source;
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 2,
                                 .recommended_max_slots = 2,
                                 .max_kv_pages = 64,
                                 .mapped_kv_pages = 64,
                                 .checkpoint_slots = 1};
    FakeBatchRuntime runtime(spec);
    FakeBatchRuntime reference(spec);
    runtime.init_batch_pool({2, 64, 64, 1, 0});
    reference.init_batch_pool({2, 64, 64, 1, 0});
    engine::Loop cold(reference, nullptr, nullptr, {});
    std::vector<int32_t> metadata;
    runtime.on_unpack_slot_metadata = [&](models::SlotRef, std::span<const int32_t> values) {
        metadata.insert(metadata.end(), values.begin(), values.end());
    };
    std::vector<int32_t> prefilled;
    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        prefilled.insert(prefilled.end(), req.tokens.begin(), req.tokens.end());
    };
    engine::LoopHostOps ops{};
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t>,
                            std::optional<models::SlotRef>, CancelToken token) {
        return probe.transfer(id, token);
    };
    engine::Loop loop(runtime, nullptr, &store, {}, std::move(ops));
    auto prompt = probe.entry.tokens;
    prompt.push_back(72);
    const auto event = scenario.event;
    const auto first = generate_turn(loop, prompt, CancelToken{&probe.cancel}, event);
    const bool is_cancelled = event == RestoreEvent::cancel || event == RestoreEvent::late_cancel;
    const bool is_complete = event == RestoreEvent::complete || event == RestoreEvent::late_cancel;
    const bool is_published = event == RestoreEvent::complete && !scenario.replace_source;
    SEPPIA_TEST_EQ(first.has_fault, event == RestoreEvent::fault || event == RestoreEvent::device);
    SEPPIA_TEST_CHECK(probe.attempts == std::vector{original});
    SEPPIA_TEST_EQ(probe.source != original, scenario.replace_source && !scenario.restart);
    SEPPIA_TEST_EQ(probe.copies, event == RestoreEvent::pressure ? 0 : is_complete ? 2 : 1);
    const auto deficit = event == RestoreEvent::pressure ? RestoreProbe::k_chunk_bytes - scenario.free_bytes
                         : event == RestoreEvent::reprice ? std::size_t{1} : std::size_t{0};
    SEPPIA_TEST_EQ(probe.shortfall_bytes, deficit);
    SEPPIA_TEST_EQ(first.stats.reused_tokens, is_published ? 64 : 0);
    if (!is_published) SEPPIA_TEST_CHECK(metadata.empty());
    if (is_cancelled) SEPPIA_TEST_EQ(first.stats.finish, FinishReason::cancelled);
    if (is_cancelled || first.has_fault) {
        SEPPIA_TEST_CHECK(first.tokens.empty());
        SEPPIA_TEST_CHECK(prefilled.empty());
    } else if (is_published) {
        SEPPIA_TEST_CHECK(metadata == probe.entry.runtime_metadata);
        SEPPIA_TEST_CHECK(prefilled == std::vector<int32_t>{72});
        SEPPIA_TEST_CHECK(probe.staging == probe.payload);
        SEPPIA_TEST_EQ(first.stats.reuse, ReuseMode::parked);
    } else {
        SEPPIA_TEST_CHECK(prefilled == prompt);
        SEPPIA_TEST_EQ(first.tokens.size(), 3u);
        SEPPIA_TEST_CHECK(first.tokens == generate_turn(cold, prompt).tokens);
    }
    loop.kv_pool().verify_invariants();
    SEPPIA_TEST_CHECK(store.meta(probe.source) != nullptr);
    const std::vector<int32_t> next(33, 99);
    const auto second = generate_turn(loop, next);
    SEPPIA_TEST_EQ(second.tokens.size(), 3u);
    SEPPIA_TEST_CHECK(second.tokens == generate_turn(cold, next).tokens);
    SEPPIA_TEST_EQ(probe.attempts.size(), 1u);
    loop.clear_caches(tier::TierMask::l1_vram);
    probe.scenario = {RestoreEvent::complete, RestoreProbe::k_chunk_bytes};
    std::fill(probe.staging.begin(), probe.staging.end(), std::byte{0});
    metadata.clear();
    const auto retry = generate_turn(loop, prompt);
    SEPPIA_TEST_EQ(retry.stats.reused_tokens, 64);
    SEPPIA_TEST_CHECK(probe.attempts == std::vector<uint64_t>({original, probe.source}));
    SEPPIA_TEST_CHECK(metadata == probe.entry.runtime_metadata);
    SEPPIA_TEST_CHECK(probe.staging == probe.payload);
    loop.kv_pool().verify_invariants();
}

void test_restore_target_epochs() {
    KvPool pool({.max_slots = 2, .reserved_max_pages = 16, .mapped_pages = 8});
    SEPPIA_TEST_CHECK(!pool.owns_restore({}));
    const auto slot = pool.admit_slot(1, {}, 4);
    const auto original = pool.capture_restore(slot);
    SEPPIA_TEST_CHECK(pool.owns_restore(original));
    const auto other = pool.admit_slot(2, {}, 4);
    pool.release_slot(other);
    SEPPIA_TEST_CHECK(pool.owns_restore(original));

    std::vector<int32_t> added;
    pool.trim_tail_pages(slot, 3);
    SEPPIA_TEST_CHECK(pool.reserve_slot_pages(slot, 1, added));
    SEPPIA_TEST_CHECK(pool.slot_pages(slot) == original.page_ids);
    SEPPIA_TEST_CHECK(!pool.owns_restore(original));
    const auto rebound = pool.capture_restore(slot);
    pool.rebind_slot_request(slot, 1);
    SEPPIA_TEST_CHECK(!pool.owns_restore(rebound));
    const auto prior = pool.capture_restore(slot);
    pool.release_slot(slot);
    SEPPIA_TEST_CHECK(!pool.owns_restore(prior));
    SEPPIA_TEST_EQ(pool.admit_slot(1, {}, 4), slot);
    SEPPIA_TEST_CHECK(pool.slot_pages(slot) == prior.page_ids);
    SEPPIA_TEST_CHECK(!pool.owns_restore(prior));
    SEPPIA_TEST_CHECK(!pool.release_admission(slot, prior.admit_order));
    const auto current = pool.capture_restore(slot);
    SEPPIA_TEST_CHECK(pool.owns_restore(current));
    SEPPIA_TEST_CHECK(pool.release_admission(slot, current.admit_order));
    SEPPIA_TEST_CHECK(!pool.release_admission(slot, current.admit_order));
    SEPPIA_TEST_EQ(pool.stats().active_slots, 0);
    pool.verify_invariants();
}

void test_loop_restore_boundaries() {
    constexpr auto k_chunk_bytes = RestoreProbe::k_chunk_bytes;
    SlabAndDiskStore restarted(2 * k_chunk_bytes, nullptr);
    check_restore(restarted, {RestoreEvent::complete, k_chunk_bytes, true, &restarted});
    for (const auto& scenario : {
             RestoreCase{RestoreEvent::complete, k_chunk_bytes},
             RestoreCase{RestoreEvent::complete, k_chunk_bytes + 1},
             RestoreCase{RestoreEvent::pressure, k_chunk_bytes - 1},
             RestoreCase{RestoreEvent::pressure, 1016832},
             RestoreCase{RestoreEvent::pressure, 1016832, true},
             RestoreCase{RestoreEvent::reprice, k_chunk_bytes, true},
             RestoreCase{RestoreEvent::interrupted, k_chunk_bytes, true},
             RestoreCase{RestoreEvent::complete, k_chunk_bytes, true},
             RestoreCase{RestoreEvent::cancel, k_chunk_bytes, true},
             RestoreCase{RestoreEvent::late_cancel, k_chunk_bytes},
             RestoreCase{RestoreEvent::fault, k_chunk_bytes},
             RestoreCase{RestoreEvent::device, k_chunk_bytes},
         }) {
        SlabAndDiskStore host(2 * k_chunk_bytes, nullptr);
        check_restore(host, scenario);
        test::TempDir tmp("loop_restore");
        auto disk = tier::disk::open(tmp.path(), 4 * k_chunk_bytes, {});
        check_restore(*disk, scenario);
    }
}

void test_loop_split_classification_dedup_mod16_and_mid_ladder() {
    const auto sink = [](std::span<const int32_t>) { return true; };

    for (const kv::Format fmt : {kv::Format::fp8, kv::Format::seal4}) {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 512;
        spec.mapped_kv_pages = 512;
        spec.checkpoint_slots = 2;

        FakeBatchRuntime runtime(spec, 4096);
        runtime.kv_format_override = fmt;
        runtime.init_batch_pool({4, 512, 512, 2, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 2048;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        std::vector<int32_t> mod16_prompt(1024);
        for (int i = 0; i < 1024; ++i) mod16_prompt[static_cast<std::size_t>(i)] = 100 + (i % 700);
        const GenerateStats st1 = loop.generate(Prompt{.ids = mod16_prompt}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st1.reuse, ReuseMode::none);

        const GenerateStats st2 = loop.generate(Prompt{.ids = mod16_prompt}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st2.reused_tokens, 1008);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 2048;
        spec.mapped_kv_pages = 2048;
        spec.checkpoint_slots = 3;

        FakeBatchRuntime runtime(spec, 32768);
        runtime.init_batch_pool({4, 2048, 2048, 3, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 4096;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        std::vector<int32_t> end_split_prompt(1033);
        for (int i = 0; i < 1033; ++i) end_split_prompt[static_cast<std::size_t>(i)] = 300 + (i % 600);
        Prompt p_end{.ids = end_split_prompt};
        p_end.checkpoint_splits = {1012, 0, 0, 0};
        p_end.checkpoint_split_count = 1;
        (void)loop.generate(p_end, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(runtime.copy_slot_calls, 1);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().checkpoint_slots_used, 1);

        std::vector<int32_t> ladder_prompt(9000);
        for (int i = 0; i < 9000; ++i) {
            ladder_prompt[static_cast<std::size_t>(i)] = 5000 + (i % 400);
        }
        (void)loop.generate(Prompt{.ids = ladder_prompt}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().checkpoint_slots_used, 3);

        std::vector<int32_t> third_prompt(1024);
        for (int i = 0; i < 1024; ++i) third_prompt[static_cast<std::size_t>(i)] = 8000 + (i % 400);
        (void)loop.generate(Prompt{.ids = third_prompt}, 2, Sampling{}, {}, sink);

        const GenerateStats hit_end =
            loop.generate(Prompt{.ids = end_split_prompt}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(hit_end.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(hit_end.reused_tokens, 1008);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 2048;
        spec.mapped_kv_pages = 2048;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 32768);
        runtime.init_batch_pool({4, 2048, 2048, 4, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 4096;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        std::vector<int32_t> long_prompt(16384);
        for (int i = 0; i < 16384; ++i) long_prompt[static_cast<std::size_t>(i)] = 100 + (i % 900);
        (void)loop.generate(Prompt{.ids = long_prompt}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(loop.kv_pool().stats().checkpoint_slots_used >= 3);

        std::vector<int32_t> mid_branch = long_prompt;
        mid_branch[9000] = 999999;
        const GenerateStats st_mid =
            loop.generate(Prompt{.ids = mid_branch}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st_mid.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st_mid.reused_tokens, 8192);
        loop.kv_pool().verify_invariants();
    }
}

class BlockingHostAndDiskStore final : public tier::Store {
  public:
    explicit BlockingHostAndDiskStore(tier::Kind kind = tier::Kind::disk) : kind_(kind) {}

    tier::Kind kind() const noexcept override { return kind_; }

    std::optional<tier::PrefixMatch> find_prefix(std::span<const int32_t>, int, uint64_t = 0,
                                                 std::span<const tier::ImageDigest> = {}) const override {
        return std::nullopt;
    }

    std::shared_ptr<const tier::Meta> meta(uint64_t) const override { return nullptr; }

    std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        return std::nullopt;
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

    std::optional<uint64_t> park_bytes(tier::Entry, std::span<const std::byte>,
                                       uint64_t = 0) override {
        const int call_idx = park_bytes_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (call_idx == 1) {
            std::unique_lock<std::mutex> lk(gate_mu);
            first_entered = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        return static_cast<uint64_t>(call_idx);
    }

    bool restore_bytes(uint64_t, std::span<std::byte>) override { return false; }
    void remove(uint64_t) override {}
    void clear(tier::TierMask = tier::TierMask::all) override {}
    tier::Stats stats() const override {
        tier::Stats s{};
        s.host.emplace();
        s.disk.emplace();
        return s;
    }

    void wait_first_park_entered() {
        std::unique_lock<std::mutex> lk(gate_mu);
        gate_cv.wait(lk, [&] { return first_entered; });
    }

    void unblock_first_park() {
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();
    }

    std::atomic<int> park_bytes_calls{0};
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool first_entered = false;
    bool release_first = false;
    tier::Kind kind_ = tier::Kind::disk;
};

void test_worker_ready_context() {
    struct StartFailure {
        int position;
    };
    struct Joined {
        std::atomic<int>& count;
        ~Joined() { ++count; }
    };
    const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 1,
                                 .recommended_max_slots = 1,
                                 .max_kv_pages = 8,
                                 .mapped_kv_pages = 8};
    for (const int fail_at : {1, 2, 0}) {
        FakeBatchRuntime runtime(spec, 128);
        runtime.init_batch_pool({1, 8, 8, 0, 0});
        BlockingHostAndDiskStore store(tier::Kind::disk);
        std::atomic<int> joined{0};
        std::vector<std::thread::id> started;
        std::thread::id prefilling, stopping;
        runtime.on_prefill = [&](const auto&) { prefilling = std::this_thread::get_id(); };
        engine::LoopHostOps ops{};
        ops.snapshot_pages_to_bytes = [](auto, auto, auto&) { return false; };
        ops.on_worker_start = [&](engine::WorkerRole role) {
            thread_local Joined witness{joined};
            SEPPIA_TEST_EQ(role, started.empty() ? engine::WorkerRole::parking
                                                 : engine::WorkerRole::serving);
            started.push_back(std::this_thread::get_id());
            if (static_cast<int>(started.size()) == fail_at) throw StartFailure{fail_at};
            if (role == engine::WorkerRole::serving) runtime.elastic_state_override = {9, 17, 0};
        };
        ops.on_worker_stop = [&] { stopping = std::this_thread::get_id(); };
        try {
            engine::Loop loop(runtime, nullptr, &store, {}, std::move(ops));
            SEPPIA_TEST_EQ(fail_at, 0);
            const auto stats = loop.stats();
            SEPPIA_TEST_EQ(stats.moe_cache_live_slots, 9);
            SEPPIA_TEST_EQ(stats.moe_cache_max_slots, 17);
            SEPPIA_TEST_EQ(started.size(), 2u);
            SEPPIA_TEST_CHECK(started[0] != started[1]);
            SEPPIA_TEST_CHECK(started[1] != std::this_thread::get_id());
            const std::vector<int32_t> ids(16, 5);
            (void)loop.generate(Prompt{.ids = ids}, 1, Sampling{}, {}, [](auto) { return true; });
            loop.stop();
            SEPPIA_TEST_CHECK(prefilling == started[1]);
            SEPPIA_TEST_CHECK(stopping == started[1]);
        } catch (const StartFailure& error) {
            SEPPIA_TEST_EQ(error.position, fail_at);
            SEPPIA_TEST_EQ(static_cast<int>(started.size()), fail_at);
            SEPPIA_TEST_CHECK(stopping == std::thread::id{});
        }
        SEPPIA_TEST_EQ(joined.load(), static_cast<int>(started.size()));
    }
}

void test_loop_host_and_disk_async_bg_park_and_fast_stop() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 256,
                                 .mapped_kv_pages = 256,
                                 .checkpoint_slots = 1};
    const auto sink = [](std::span<const int32_t>) { return true; };
    auto make_prompt = [](int32_t base) {
        std::vector<int32_t> out(64);
        for (int i = 0; i < 64; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };

    {
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 1, 0});
        BlockingHostAndDiskStore store(tier::Kind::disk);

        std::atomic<int> sync_park_calls{0};
        std::atomic<int> snapshot_calls{0};
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry&, std::span<const int32_t>,
                             std::optional<models::SlotRef>, uint64_t, uint64_t&) {
            sync_park_calls.fetch_add(1, std::memory_order_acq_rel);
            return false;
        };
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                          std::optional<models::SlotRef>,
                                          std::vector<std::byte>& out_blob) {
            snapshot_calls.fetch_add(1, std::memory_order_acq_rel);
            out_blob.assign(pids.size() * 64u, std::byte{0x77});
            return !out_blob.empty();
        };
        ops.restore_pages = [](uint64_t, std::span<const int32_t>, std::optional<models::SlotRef>, CancelToken) {
            return false;
        };
        ops.on_worker_stop = [&] { store.unblock_first_park(); };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 64};
        auto loop_owner =
            std::make_unique<engine::Loop>(runtime, nullptr, &store, cfg, std::move(ops));
        engine::Loop& loop = *loop_owner;

        (void)loop.generate(Prompt{.ids = make_prompt(1000)}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = make_prompt(2000)}, 2, Sampling{}, {}, sink);
        store.wait_first_park_entered();

        for (int k = 0; k < 4; ++k) {
            const GenerateStats st =
                loop.generate(Prompt{.ids = make_prompt(3000 + k * 200)}, 2, Sampling{}, {}, sink);
            SEPPIA_TEST_EQ(st.generated_tokens, 2);
        }
        loop.clear_caches(tier::TierMask::none);
        SEPPIA_TEST_EQ(sync_park_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(snapshot_calls.load(std::memory_order_acquire), 6);
        SEPPIA_TEST_EQ(store.park_bytes_calls.load(std::memory_order_acquire), 1);

        loop.stop();

        SEPPIA_TEST_EQ(store.park_bytes_calls.load(std::memory_order_acquire), 1);
        SEPPIA_TEST_EQ(sync_park_calls.load(std::memory_order_acquire), 0);
    }

    {
        FakeBatchRuntime runtime(spec, 4096);
        runtime.init_batch_pool({4, 256, 256, 1, 0});
        BlockingHostAndDiskStore store(tier::Kind::host_and_disk);
        store.unblock_first_park();

        std::atomic<int> direct_park_calls{0};
        std::atomic<int> snapshot_calls{0};
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry&, std::span<const int32_t>,
                             std::optional<models::SlotRef>, uint64_t, uint64_t& out_id) {
            out_id = static_cast<uint64_t>(direct_park_calls.fetch_add(1, std::memory_order_acq_rel) + 1);
            return true;
        };
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t>, std::optional<models::SlotRef>,
                                          std::vector<std::byte>&) {
            snapshot_calls.fetch_add(1, std::memory_order_acq_rel);
            return false;
        };
        ops.restore_pages = [](uint64_t, std::span<const int32_t>, std::optional<models::SlotRef>, CancelToken) {
            return false;
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 64};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));
        (void)loop.generate(Prompt{.ids = make_prompt(6000)}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = make_prompt(7000)}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(snapshot_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(direct_park_calls.load(std::memory_order_acquire) >= 1);
    }
}

void test_one_active_slot_checkpoint_reuse() {
    const auto sink = [](std::span<const int32_t>) { return true; };
    for (const int requested : {1, 2, 4}) {
        FakeBatchRuntime runtime(make_qwen4_capability_spec(), 32768);
        models::PoolConfig committed{.max_slots = 1,
                                     .reserved_kv_pages = 2048,
                                     .initial_kv_pages = 2048,
                                     .checkpoint_slots = requested,
                                     .ctx_tokens = 32768,
                                     .prefill_chunk_tokens = 4096};
        plan::bind_pool(runtime, nullptr, committed);
        SEPPIA_TEST_EQ(runtime.batch_spec().max_slots, 1);
        SEPPIA_TEST_EQ(runtime.batch_spec().checkpoint_slots, requested);
        engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 4096});
        std::vector<int32_t> tokens(18174, 7);
        const Prompt prompt{.ids = tokens};
        (void)loop.generate(prompt, 2, Sampling{}, {}, sink);
        tokens[8976] = 8;
        const auto edit = loop.generate(prompt, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(edit.reused_tokens, requested == 4 ? 8192 : 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_suffix_ram_clamp_preserves_checkpoint_budget() {
    constexpr std::size_t mib = std::size_t{1} << 20;
    testing::PoolCase in{};
    in.spec.branch_mode = models::BranchMode::checkpointed;
    in.spec.page_tokens = 16;
    in.spec.max_slots = 2;
    in.spec.checkpoint_slots = 4;
    in.spec.kv_page_bytes = mib;
    in.spec.slot_state_bytes = mib;
    in.spec.checkpoint_bytes = mib;
    in.spec.spec_verify_row_bytes = mib;
    in.spec.max_spec_verify_rows = 4;
    in.spec.max_suffix_spec_slots = 2;
    in.draft_caps.max_suffix_slots = 2;
    in.requested_max_batch_slots = 2;
    in.target_ctx_tokens = 160;
    in.kv_initial_mapped_pages = 1;
    in.returned_at_growth = 9 * mib;
    in.free_vram_bytes = in.vram_reserve_bytes + 13 * mib;
    in.host_ram_available_bytes = 1;

    const auto check = [&] {
        const auto fitted = testing::resolve(in);
        SEPPIA_TEST_CHECK(fitted.suffix_slots < in.draft_caps.max_suffix_slots);
        SEPPIA_TEST_EQ(fitted.max_slots, 2);
        SEPPIA_TEST_EQ(fitted.max_spec_verify_rows, 0);
        SEPPIA_TEST_EQ(fitted.suffix_slots, 0);
        SEPPIA_TEST_EQ(fitted.checkpoint_slots, 2);
    };
    check();
    in.requested_checkpoint_slots = 4;
    check();
}

void test_plan_pool_kv_grow_batch_slots_and_solo_checkpoints() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    const models::BatchSpec q4_spec = make_qwen4_capability_spec();

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = draft::SlotCaps{8, 0, 10u * k_mib};
        in.requested_max_batch_slots = 3;
        in.target_ctx_tokens = 524288;
        in.free_vram_bytes = 1800u * k_mib;
        in.vram_reserve_bytes = 900u * k_mib;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;
        in.kv_initial_mapped_pages = 128;
        in.returned_at_growth = std::size_t{6} << 30;

        const auto res = testing::resolve(in);
        SEPPIA_TEST_EQ(res.max_slots, 3);
        SEPPIA_TEST_EQ(res.initial_kv_pages, 128);
        SEPPIA_TEST_EQ(res.reserved_kv_pages, 524288 / 16);
        SEPPIA_TEST_CHECK(res.checkpoint_slots >= 1);

        in.returned_at_growth = 0;
        const auto unbacked = testing::resolve(in);
        SEPPIA_TEST_EQ(unbacked.max_slots, 0);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.requested_max_batch_slots = 3;
        in.target_ctx_tokens = 524288;
        in.free_vram_bytes = 1800u * k_mib;
        in.vram_reserve_bytes = 900u * k_mib;
        in.kv_grow = true;
        in.use_multi_slot_spec = false;
        in.returned_at_growth = std::size_t{6} << 30;

        const auto res = testing::resolve(in);
        SEPPIA_TEST_EQ(res.max_slots, 3);
        SEPPIA_TEST_EQ(res.initial_kv_pages, gpu::k_kv_grow_steady_tokens / q4_spec.page_tokens);
        SEPPIA_TEST_CHECK(res.checkpoint_slots >= 1);
    }

    {
        models::BatchSpec solo_spec = q4_spec;
        solo_spec.recommended_max_slots = 1;
        testing::PoolCase in{};
        in.spec = solo_spec;
        in.requested_max_batch_slots = 1;
        in.target_ctx_tokens = 65536;
        in.free_vram_bytes = 1200u * k_mib;
        in.vram_reserve_bytes = 900u * k_mib;
        in.kv_grow = true;
        in.kv_initial_mapped_pages = 128;
        in.returned_at_growth = std::size_t{1} << 30;

        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 1);
        in.requested_checkpoint_slots = 4;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 1);
        in.free_vram_bytes = in.vram_reserve_bytes + 4096 * solo_spec.kv_page_bytes +
                             4 * solo_spec.checkpoint_bytes;
        for (const int count : {0, 1, 2, 4, 32}) {
            in.requested_checkpoint_slots = count;
            const auto fitted = testing::resolve(in);
            SEPPIA_TEST_EQ(fitted.max_slots, 1);
            SEPPIA_TEST_EQ(fitted.checkpoint_slots, std::min(count, 4));
        }

        const auto floor_bytes = in.kv_initial_mapped_pages * solo_spec.kv_page_bytes;
        in.free_vram_bytes = in.vram_reserve_bytes + floor_bytes + 2 * solo_spec.checkpoint_bytes;
        in.returned_at_growth = 4096 * solo_spec.kv_page_bytes - floor_bytes;
        const auto exact = testing::resolve(in);
        SEPPIA_TEST_EQ(exact.checkpoint_slots, 1);
        SEPPIA_TEST_EQ(exact.initial_kv_pages, 128);
        SEPPIA_TEST_EQ(exact.reserved_kv_pages, 4096);
        in.free_vram_bytes = in.vram_reserve_bytes + 4096 * solo_spec.kv_page_bytes +
                             2 * solo_spec.checkpoint_bytes;
        --in.free_vram_bytes;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 1);
        ++in.free_vram_bytes;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 2);
        in.spec.checkpoint_slots = 1;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 1);
        in.spec.branch_mode = models::BranchMode::any_page;
        in.spec.checkpoint_slots = 0;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 0);
        in.spec = solo_spec;
        in.free_vram_bytes = in.vram_reserve_bytes + floor_bytes + 2 * solo_spec.checkpoint_bytes;
        in.returned_at_growth = 0;
        SEPPIA_TEST_EQ(testing::resolve(in).checkpoint_slots, 0);
    }

    {
        testing::PoolCase in{};
        in.spec = q4_spec;
        in.draft_caps = draft::SlotCaps{8, 0, 10u * k_mib};
        in.target_ctx_tokens = 262144;
        in.free_vram_bytes = 3584u * k_mib;
        in.vram_reserve_bytes = (550u + 384u) * k_mib;
        in.host_ram_available_bytes = std::size_t{32} << 30;
        in.kv_grow = true;
        in.use_multi_slot_spec = true;
        in.returned_at_growth = std::size_t{4} << 30;

        for (int req_slots : {3, 4, 8}) {
            in.requested_max_batch_slots = req_slots;
            const auto res = testing::resolve(in);
            SEPPIA_TEST_EQ(res.max_slots, req_slots);
            SEPPIA_TEST_CHECK(res.checkpoint_slots >= 1);
        }

        in.free_vram_bytes = 1536u * k_mib;
        in.requested_max_batch_slots = 8;
        const auto tight = testing::resolve(in);
        SEPPIA_TEST_EQ(tight.max_slots, 8);
        SEPPIA_TEST_CHECK(tight.checkpoint_slots >= 1);

        in.target_ctx_tokens = 32768;
        in.free_vram_bytes = 4700u * k_mib;
        in.vram_reserve_bytes = 1036u * k_mib;
        in.requested_max_batch_slots = 0;
        in.use_multi_slot_spec = false;
        in.returned_at_growth = 0;
        in.kv_grow = false;
        in.kv_initial_mapped_pages = 0;
        const auto res_no_grow = testing::resolve(in);

        in.kv_grow = true;
        in.kv_initial_mapped_pages = 128;
        const auto res_grow_floor = testing::resolve(in);
        SEPPIA_TEST_CHECK(res_grow_floor.checkpoint_slots <=
                          res_no_grow.checkpoint_slots);
    }
}

void test_solo_verify_bucket_near_context_end() {
    for (const int page_tokens : {8, 16, 32}) {
        for (const int tail : {0, 1, 3}) {
            const int limit = 512 - tail;
            const int pages = (limit + page_tokens - 1) / page_tokens;
            const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                         .page_tokens = page_tokens,
                                         .min_prefix_align_tokens = page_tokens,
                                         .max_slots = 1,
                                         .recommended_max_slots = 1,
                                         .max_kv_pages = pages,
                                         .mapped_kv_pages = pages,
                                         .checkpoint_slots = 0,
                                         .max_neural_spec_slots = 1,
                                         .max_spec_verify_rows = 48};
            FakeBatchRuntime runtime(spec, limit);
            runtime.supports_paged_solo_spec_override = true;
            runtime.init_batch_pool({1, pages, pages, 0, 48});
            PolicyTestDrafter drafter(8);
            drafter.init_slots(1, 0, nullptr);
            runtime.bind_drafter(&drafter);
            engine::Loop loop(runtime, &drafter, nullptr, {.prefill_chunk_tokens = 128}, {});
            for (const int width : {8, 9, 16, 32, 48}) {
                runtime.solo_verify_capacity = width;
                for (const int left : {2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
                    const std::vector<int32_t> ids(static_cast<std::size_t>(limit - left), 100 + left);
                    const int calls = runtime.solo_spec_calls;
                    int delivered = 0;
                    const auto stats = loop.generate(
                        Prompt{.ids = ids, .cache_prompt = false}, left, Sampling{.temperature = 0.0f}, {},
                        [&](std::span<const int32_t> tokens) {
                            delivered += static_cast<int>(tokens.size());
                            return true;
                        });
                    SEPPIA_TEST_EQ(runtime.solo_spec_calls, calls + 1);
                    SEPPIA_TEST_EQ(stats.generated_tokens, left);
                    SEPPIA_TEST_EQ(delivered, left);
                    loop.kv_pool().verify_invariants();
                }
            }
        }
    }
}

void test_loop_seal_elastic_vmm_no_prompt_end_ckpt_self_evict_or_park() {
    std::vector<int32_t> prompt1(9225);
    for (std::size_t i = 0; i < prompt1.size(); ++i) {
        prompt1[i] = 1000 + static_cast<int32_t>(i % 7000);
    }

    auto make_solo_spec_hook_handler = [](int max_verify_cap) {
        return [max_verify_cap](const float*, int start_pos, int max_new_tokens, const Sampling&,
                                std::span<const int32_t>, draft::Drafter&,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                CancelToken, std::span<const int32_t>,
                                const models::SpecRoundHook* hook) -> models::SpecStats {
            SEPPIA_TEST_CHECK(hook != nullptr);
            models::SpecStats st{};
            int pos = start_pos;
            const int32_t first_tok = 500;
            if (!on_tokens(std::span<const int32_t>(&first_tok, 1))) {
                st.finish = FinishReason::cancelled;
                return st;
            }
            st.generated_tokens = 1;
            ++pos;
            while (st.generated_tokens < max_new_tokens) {
                const int rem = max_new_tokens - st.generated_tokens;
                const int max_verify = std::min(max_verify_cap, rem);
                if (hook->before_round && !hook->before_round(pos, max_verify)) {
                    st.finish = FinishReason::ctx_limit;
                    return st;
                }
                const int32_t tok = 500 + (st.generated_tokens % 100);
                const auto span = std::span<const int32_t>(&tok, 1);
                if (!on_tokens(span)) {
                    st.finish = FinishReason::cancelled;
                    return st;
                }
                ++pos;
                ++st.generated_tokens;
                if (hook->after_round && !hook->after_round(pos, span)) break;
            }
            st.finish = FinishReason::length;
            return st;
        };
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 2048,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 1,
                                     .max_neural_spec_slots = 1,
                                     .max_spec_verify_rows = 9};
        FakeBatchRuntime runtime(spec, 16384);
        runtime.kv_format_override = kv::Format::seal2;
        runtime.supports_paged_solo_spec_override = true;
        runtime.init_batch_pool({1, 2048, 64, 1, 9});
        runtime.on_run_spec_decode = make_solo_spec_hook_handler(9);

        PolicyTestDrafter drafter(8);
        drafter.init_slots(1, 0, nullptr);
        runtime.bind_drafter(&drafter);

        FakeHostRamStore store;
        int park_calls = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            ++park_calls;
            std::vector<std::byte> blob(pids.size() * 16u, std::byte{0x5A});
            const auto id = store.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 4096, .min_park_tokens = 256};
        engine::Loop loop(runtime, &drafter, &store, cfg, std::move(ops));

        const GenerateStats st1 = loop.generate(
            Prompt{.ids = prompt1}, 320, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(runtime.solo_spec_calls, 1);
        SEPPIA_TEST_EQ(st1.generated_tokens, 320);
        SEPPIA_TEST_EQ(st1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(park_calls, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().checkpoint_slots_used, 1);
        SEPPIA_TEST_EQ(loop.kv_pool().find_checkpoint_slot(
                           std::span<const int32_t>(prompt1.data(), 9216), {}, 0),
                       0);
        loop.kv_pool().verify_invariants();

        std::vector<int32_t> prompt2(prompt1.begin(), prompt1.begin() + 9216);
        for (int i = 0; i < 24; ++i) prompt2.push_back(9000 + i);
        const GenerateStats st2 = loop.generate(
            Prompt{.ids = prompt2}, 16, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st2.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_EQ(st2.reused_tokens, 9216);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 600,
                                     .mapped_kv_pages = 600,
                                     .checkpoint_slots = 1,
                                     .max_neural_spec_slots = 1,
                                     .max_spec_verify_rows = 9};
        FakeBatchRuntime runtime(spec, 16384);
        runtime.kv_format_override = kv::Format::seal2;
        runtime.supports_paged_solo_spec_override = true;
        runtime.init_batch_pool({1, 600, 600, 1, 9});
        runtime.on_run_spec_decode = make_solo_spec_hook_handler(9);

        PolicyTestDrafter drafter(8);
        drafter.init_slots(1, 0, nullptr);
        runtime.bind_drafter(&drafter);

        FakeHostRamStore store;
        int park_calls = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            ++park_calls;
            std::vector<std::byte> blob(pids.size() * 16u, std::byte{0x5A});
            const auto id = store.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 4096, .min_park_tokens = 256};
        engine::Loop loop(runtime, &drafter, &store, cfg, std::move(ops));

        const GenerateStats st = loop.generate(
            Prompt{.ids = prompt1}, 360, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 360);
        SEPPIA_TEST_EQ(st.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(park_calls >= 1);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 2048,
                                     .mapped_kv_pages = 600,
                                     .checkpoint_slots = 1,
                                     .max_neural_spec_slots = 1,
                                     .max_spec_verify_rows = 9};
        FakeBatchRuntime runtime(spec, 16384);
        runtime.kv_format_override = kv::Format::seal2;
        runtime.supports_paged_solo_spec_override = true;
        runtime.init_batch_pool({1, 2048, 600, 1, 9});
        runtime.grow_kv_pages_cap = 600;
        runtime.on_run_spec_decode = make_solo_spec_hook_handler(9);

        PolicyTestDrafter drafter(8);
        drafter.init_slots(1, 0, nullptr);
        runtime.bind_drafter(&drafter);

        FakeHostRamStore store;
        int park_calls = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            ++park_calls;
            std::vector<std::byte> blob(pids.size() * 16u, std::byte{0x5A});
            const auto id = store.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 4096, .min_park_tokens = 256};
        engine::Loop loop(runtime, &drafter, &store, cfg, std::move(ops));

        const GenerateStats st = loop.generate(
            Prompt{.ids = prompt1}, 360, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_CHECK(loop.kv_pool().stats().mapped_pages <
                          loop.kv_pool().stats().reserved_max_pages);
        SEPPIA_TEST_EQ(st.generated_tokens, 360);
        SEPPIA_TEST_EQ(st.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(park_calls >= 1);
        loop.kv_pool().verify_invariants();
    }

    {
        std::vector<int32_t> slot0_prompt(9225);
        for (std::size_t i = 0; i < slot0_prompt.size(); ++i) {
            slot0_prompt[i] = 2000 + static_cast<int32_t>(i % 7000);
        }
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 2048,
                                     .mapped_kv_pages = 604,
                                     .checkpoint_slots = 2,
                                     .max_neural_spec_slots = 0,
                                     .max_spec_verify_rows = 0};
        FakeBatchRuntime runtime(spec, 16384);
        runtime.kv_format_override = kv::Format::seal2;
        runtime.init_batch_pool({2, 2048, 604, 2, 0});

        std::atomic<bool> slot0_in_decode{false};
        std::atomic<bool> req2_submitted{false};
        std::atomic<int> seen_max_active{0};
        std::atomic<int> mapped_before_req2{0};
        engine::Loop* loop_ptr = nullptr;
        runtime.on_step_batch = [&](const models::BatchRequest& req) {
            const int n = static_cast<int>(req.slots.size());
            int prev = seen_max_active.load(std::memory_order_relaxed);
            while (n > prev && !seen_max_active.compare_exchange_weak(prev, n)) {
            }
            if (!slot0_in_decode.exchange(true, std::memory_order_release)) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!req2_submitted.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                while (loop_ptr != nullptr && loop_ptr->waiting_requests() < 1 &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
            } else if (n < 2) {
                std::this_thread::yield();
            }
        };

        const engine::LoopConfig cfg{.prefill_chunk_tokens = 4096, .min_park_tokens = 256};
        engine::Loop loop(runtime, nullptr, nullptr, cfg);
        loop_ptr = &loop;

        std::future<GenerateStats> f1 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = slot0_prompt}, 96, Sampling{.temperature = 0.0f},
                                 {}, [](std::span<const int32_t>) { return true; });
        });
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!slot0_in_decode.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }
        const KvPoolStats ks_mid = loop.kv_pool().stats();
        SEPPIA_TEST_CHECK(ks_mid.active_pinned_checkpoint_pages >= 1);
        const int admit_headroom = 256 + kv::k_seal_eff_tail_tokens;
        const int target_need_pages = ks_mid.free_pages + 1;
        const int slot1_tokens =
            std::max(16, target_need_pages * 16 - admit_headroom);
        std::vector<int32_t> slot1_prompt(static_cast<std::size_t>(slot1_tokens));
        for (std::size_t i = 0; i < slot1_prompt.size(); ++i) {
            slot1_prompt[i] = 80000 + static_cast<int32_t>(i);
        }
        mapped_before_req2.store(ks_mid.mapped_pages, std::memory_order_release);
        const int need_pages = math::ceil_div(slot1_tokens + admit_headroom, 16);
        SEPPIA_TEST_CHECK(ks_mid.free_pages < need_pages);
        SEPPIA_TEST_CHECK(ks_mid.free_pages + ks_mid.active_pinned_checkpoint_pages >= need_pages);
        SEPPIA_TEST_CHECK(!plan::can_admit(ks_mid, 16, slot1_tokens, admit_headroom, 1.0));
        KvPoolStats old_behavior_stats = ks_mid;
        old_behavior_stats.active_pinned_checkpoint_pages = 0;
        SEPPIA_TEST_CHECK(plan::can_admit(old_behavior_stats, 16, slot1_tokens, admit_headroom, 1.0));

        std::future<GenerateStats> f2 = std::async(std::launch::async, [&] {
            req2_submitted.store(true, std::memory_order_release);
            return loop.generate(Prompt{.ids = slot1_prompt}, 16, Sampling{.temperature = 0.0f},
                                 {}, [](std::span<const int32_t>) { return true; });
        });

        const GenerateStats s1 = f1.get();
        const GenerateStats s2 = f2.get();
        SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s2.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s1.generated_tokens, 96);
        SEPPIA_TEST_EQ(s2.generated_tokens, 16);
        SEPPIA_TEST_CHECK(loop.kv_pool().stats().mapped_pages >
                          mapped_before_req2.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(seen_max_active.load(std::memory_order_acquire) >= 2);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(
                              std::span<const int32_t>(slot0_prompt.data(), 9216), {}, 0) >= 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_two_conversations_exceed_kv_pool_no_livelock() {
    auto make_tokens = [](int32_t base, int count) {
        std::vector<int32_t> out(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = base + (i % 900);
        return out;
    };
    auto expected_tokens = [](int32_t tag, int prompt_len, int gen_len) {
        std::vector<int32_t> out;
        out.reserve(static_cast<std::size_t>(gen_len));
        for (int g = 0; g < gen_len; ++g) {
            out.push_back((tag * 10 + prompt_len + g) % 900 + 1);
        }
        return out;
    };

    {
        KvPoolStats ks{};
        ks.reserved_max_pages = 512;
        ks.mapped_pages = 512;
        ks.active_slots = 1;
        ks.max_slots = 4;
        ks.active_pages = 368;
        ks.cached_unpinned_pages = 129;
        ks.free_pages = 15;
        SEPPIA_TEST_CHECK(!plan::can_admit(ks, 16, 304, 256, 0.92, 0, 129));
        SEPPIA_TEST_CHECK(!plan::can_admit(ks, 16, 304, 256, 0.92, 75, 129));
        SEPPIA_TEST_CHECK(plan::can_admit(ks, 16, 16, 16, 1.0, 0, 142));
        SEPPIA_TEST_CHECK(!plan::can_admit(ks, 16, 16, 16, 1.0, 0, 143));

        KvPoolStats ks_ratio{};
        ks_ratio.reserved_max_pages = 512;
        ks_ratio.mapped_pages = 512;
        ks_ratio.active_slots = 1;
        ks_ratio.max_slots = 4;
        ks_ratio.active_pages = 300;
        ks_ratio.free_pages = 212;
        SEPPIA_TEST_CHECK(plan::can_admit(ks_ratio, 16, 16, 16, 0.92, 170, 0));
        SEPPIA_TEST_CHECK(!plan::can_admit(ks_ratio, 16, 16, 16, 0.92, 172, 0));

        KvPoolStats ks_solo{};
        ks_solo.reserved_max_pages = 512;
        ks_solo.mapped_pages = 512;
        ks_solo.active_slots = 0;
        ks_solo.max_slots = 4;
        ks_solo.cached_unpinned_pages = 500;
        ks_solo.free_pages = 12;
        SEPPIA_TEST_CHECK(plan::can_admit(ks_solo, 16, 192, 0, 0.92, 0, 500));
        SEPPIA_TEST_CHECK(!plan::can_admit(ks_solo, 16, 208, 0, 0.92, 0, 500));
        SEPPIA_TEST_CHECK(plan::can_admit(ks_solo, 16, 192, 0, 0.92, -5, -5));
        SEPPIA_TEST_CHECK(!plan::can_admit(ks_solo, 16, std::numeric_limits<int>::max(), 256, 0.92,
                                           std::numeric_limits<int>::max(),
                                           std::numeric_limits<int>::max()));

        KvPool pool(KvPoolConfig{
            .page_tokens = 16,
            .min_prefix_align_tokens = 16,
            .max_slots = 2,
            .reserved_max_pages = 8,
            .mapped_pages = 8,
            .branch_mode = models::BranchMode::any_page,
            .isolation = tier::CacheIsolation::global,
            .kv_format = kv::Format::fp8,
        });
        const std::vector<int32_t> prefix = make_tokens(500, 48);
        const int32_t slot0 = pool.admit_slot(1, {}, 3, 0, 0);
        SEPPIA_TEST_EQ(slot0, 0);
        (void)pool.seal_pages(slot0, prefix);
        const std::vector<int32_t> s0_pages = pool.slot_pages(slot0);
        SEPPIA_TEST_EQ(pool.count_unpinned_pages(s0_pages), 0);
        pool.release_slot(slot0);
        SEPPIA_TEST_EQ(pool.count_unpinned_pages(s0_pages), 3);
        const std::vector<int32_t> mixed_ids = {s0_pages[0], -1, 7, 99, s0_pages[1]};
        SEPPIA_TEST_EQ(pool.count_unpinned_pages(mixed_ids), 2);
        const KvMatchResult m = pool.match_prefix(make_tokens(500, 64));
        SEPPIA_TEST_EQ(pool.count_unpinned_pages(m.page_ids), 3);
        const int32_t slot1 = pool.admit_slot(2, m, 1, 0, 1);
        SEPPIA_TEST_EQ(slot1, 1);
        SEPPIA_TEST_EQ(pool.count_unpinned_pages(m.page_ids), 0);
        pool.release_slot(slot1);
        pool.verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 512;
        spec.mapped_kv_pages = 512;
        spec.checkpoint_slots = 4;
        spec.packed_prefill_cap_tokens = 0;

        FakeBatchRuntime runtime(spec, 8192);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({4, 512, 512, 4, 0});

        std::mutex sync_mu;
        std::condition_variable sync_cv;
        bool conv_b_at_pressure = false;
        bool conv_a2_enqueued = false;
        engine::ClockFn clock = [&] {
            {
                std::lock_guard<std::mutex> lk(sync_mu);
                if (conv_b_at_pressure && !conv_a2_enqueued) {
                    conv_a2_enqueued = true;
                    sync_cv.notify_all();
                }
            }
            return std::chrono::steady_clock::now();
        };
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.tokens.empty() && req.start_pos >= 5632) {
                std::unique_lock<std::mutex> lk(sync_mu);
                if (!conv_b_at_pressure) {
                    conv_b_at_pressure = true;
                    sync_cv.notify_all();
                    sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return conv_a2_enqueued; });
                }
            }
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 256};
        engine::Loop loop(runtime, nullptr, nullptr, cfg, {}, clock);

        const std::vector<int32_t> conv_a_t1 = make_tokens(1000, 2080);
        const GenerateStats st_t1 = loop.generate(
            Prompt{.ids = conv_a_t1}, 8, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st_t1.generated_tokens, 8);

        std::vector<int32_t> conv_a_t2 = conv_a_t1;
        const std::vector<int32_t> conv_a_delta = make_tokens(3000, 304);
        conv_a_t2.insert(conv_a_t2.end(), conv_a_delta.begin(), conv_a_delta.end());
        const std::vector<int32_t> conv_b = make_tokens(2000, 7088);

        std::atomic<uint8_t> cancel_flag{0};
        CancelToken cancel{&cancel_flag};
        std::vector<int32_t> out_b;
        std::vector<int32_t> out_a2;

        std::future<GenerateStats> fb = std::async(std::launch::async, [&] {
            return loop.generate(
                Prompt{.ids = conv_b}, 8, Sampling{.temperature = 0.0f}, {},
                [&](std::span<const int32_t> chunk) {
                    out_b.insert(out_b.end(), chunk.begin(), chunk.end());
                    return true;
                },
                cancel);
        });
        {
            std::unique_lock<std::mutex> lk(sync_mu);
            sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return conv_b_at_pressure; });
        }
        std::future<GenerateStats> fa2 = std::async(std::launch::async, [&] {
            return loop.generate(
                Prompt{.ids = conv_a_t2}, 8, Sampling{.temperature = 0.0f}, {},
                [&](std::span<const int32_t> chunk) {
                    out_a2.insert(out_a2.end(), chunk.begin(), chunk.end());
                    return true;
                },
                cancel);
        });

        const bool b_done = fb.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        const bool a2_done = fa2.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        if (!b_done || !a2_done) {
            cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                              std::memory_order_release);
        }
        const GenerateStats sb = fb.get();
        const GenerateStats sa2 = fa2.get();
        SEPPIA_TEST_CHECK(b_done && a2_done);
        SEPPIA_TEST_EQ(sb.finish, FinishReason::length);
        SEPPIA_TEST_EQ(sa2.finish, FinishReason::length);
        SEPPIA_TEST_EQ(sb.generated_tokens, 8);
        SEPPIA_TEST_EQ(sa2.generated_tokens, 8);
        SEPPIA_TEST_CHECK(out_b == expected_tokens(2000, 7088, 8));
        SEPPIA_TEST_CHECK(out_a2 == expected_tokens(1000, 2384, 8));
        SEPPIA_TEST_EQ(loop.kv_pool().stats().preemptions, uint64_t{0});
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 512;
        spec.mapped_kv_pages = 384;
        spec.checkpoint_slots = 4;
        spec.packed_prefill_cap_tokens = 256;

        FakeBatchRuntime runtime(spec, 8192);
        runtime.kv_format_override = kv::Format::int8;
        runtime.grow_kv_pages_cap = 460;
        runtime.init_batch_pool({4, 512, 384, 4, 0});

        std::mutex sync_mu;
        std::condition_variable sync_cv;
        bool conv_b_started = false;
        bool conv_a2_submitted = false;
        engine::ClockFn clock = [&] {
            {
                std::lock_guard<std::mutex> lk(sync_mu);
                if (conv_b_started && !conv_a2_submitted) {
                    conv_a2_submitted = true;
                    sync_cv.notify_all();
                }
            }
            return std::chrono::steady_clock::now();
        };
        std::atomic<int> grow_calls_before_a2{0};
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.tokens.empty() && req.start_pos == 0 && req.tokens[0] == 2100) {
                std::unique_lock<std::mutex> lk(sync_mu);
                if (!conv_b_started) {
                    grow_calls_before_a2.store(
                        runtime.grow_kv_pages_calls.load(std::memory_order_relaxed),
                        std::memory_order_release);
                    conv_b_started = true;
                    sync_cv.notify_all();
                    sync_cv.wait_for(lk, std::chrono::seconds(2),
                                     [&] { return conv_a2_submitted; });
                }
            }
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 256};
        engine::Loop loop(runtime, nullptr, nullptr, cfg, {}, clock);

        const std::vector<int32_t> conv_a_t1 = make_tokens(1100, 2080);
        SEPPIA_TEST_EQ(loop.generate(Prompt{.ids = conv_a_t1}, 4, Sampling{.temperature = 0.0f}, {},
                                     [](std::span<const int32_t>) { return true; })
                           .generated_tokens,
                       4);

        std::vector<int32_t> conv_a_t2 = conv_a_t1;
        const std::vector<int32_t> conv_a_delta = make_tokens(3100, 304);
        conv_a_t2.insert(conv_a_t2.end(), conv_a_delta.begin(), conv_a_delta.end());
        const std::vector<int32_t> conv_b = make_tokens(2100, 7088);

        std::future<GenerateStats> fb = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = conv_b}, 4, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; });
        });
        {
            std::unique_lock<std::mutex> lk(sync_mu);
            sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return conv_b_started; });
        }
        std::future<GenerateStats> fa2 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = conv_a_t2}, 4, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; });
        });

        SEPPIA_TEST_EQ(fb.get().finish, FinishReason::length);
        SEPPIA_TEST_EQ(fa2.get().finish, FinishReason::length);
        SEPPIA_TEST_EQ(runtime.grow_kv_pages_calls.load(std::memory_order_relaxed),
                       grow_calls_before_a2.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(loop.kv_pool().stats().preemptions, uint64_t{0});
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_decode_preemption_monotonic_progress_and_cancel() {
    auto make_tokens = [](int32_t base, int count) {
        std::vector<int32_t> out(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = base + (i % 900);
        return out;
    };

    for (const kv::Format fmt : {kv::Format::fp8, kv::Format::k8v4}) {
        const bool is_sealed = kv::is_sealed(fmt);
        models::BatchSpec spec{};
        spec.branch_mode =
            is_sealed ? models::BranchMode::checkpointed : models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 256;
        spec.mapped_kv_pages = 256;
        spec.checkpoint_slots = is_sealed ? 2 : 0;
        spec.packed_prefill_cap_tokens = 512;

        FakeBatchRuntime runtime(spec, 4096);
        runtime.kv_format_override = fmt;
        runtime.init_batch_pool({4, 256, 256, spec.checkpoint_slots, 0});

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 256, .min_park_tokens = 256});
        auto& loop = *gate.loop;

        std::atomic<uint8_t> cancel_flag{0};
        CancelToken cancel{&cancel_flag};
        std::array<std::vector<int32_t>, 4> emitted{};
        std::array<std::future<GenerateStats>, 4> futures{};
        constexpr int k_prompt_len = 640;
        constexpr int k_gen_len = 768;
        for (int i = 0; i < 4; ++i) {
            futures[static_cast<std::size_t>(i)] = std::async(std::launch::async, [&, i] {
                const std::vector<int32_t> prompt(static_cast<std::size_t>(k_prompt_len), 60 + i);
                return loop.generate(
                    Prompt{.ids = prompt}, k_gen_len, Sampling{.temperature = 0.0f}, {},
                    [&, i](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(i)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    },
                    cancel);
            });
        }

        gate.resume(4);
        bool all_done = true;
        for (int i = 0; i < 4; ++i) {
            if (futures[static_cast<std::size_t>(i)].wait_for(std::chrono::seconds(5)) !=
                std::future_status::ready) {
                all_done = false;
            }
        }
        if (!all_done) {
            cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                              std::memory_order_release);
        }
        for (int i = 0; i < 4; ++i) {
            const GenerateStats st = futures[static_cast<std::size_t>(i)].get();
            SEPPIA_TEST_CHECK(all_done);
            SEPPIA_TEST_EQ(st.finish, FinishReason::length);
            SEPPIA_TEST_EQ(st.generated_tokens, k_gen_len);
            SEPPIA_TEST_EQ(emitted[static_cast<std::size_t>(i)].size(),
                           static_cast<std::size_t>(k_gen_len));
        }
        const KvPoolStats ks_after = loop.kv_pool().stats();
        SEPPIA_TEST_CHECK(ks_after.preemptions >= 1);
        SEPPIA_TEST_CHECK(ks_after.preemptions <= 16);
        loop.clear_caches();
        const KvPoolStats ks_clear = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks_clear.active_slots, 0);
        SEPPIA_TEST_EQ(ks_clear.free_pages, ks_clear.mapped_pages);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 512;
        spec.mapped_kv_pages = 512;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 8192);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({4, 512, 512, 4, 0});

        std::mutex sync_mu;
        std::condition_variable sync_cv;
        bool conv_b_at_pressure = false;
        bool conv_a2_cancelled = false;
        std::atomic<uint8_t> cancel_a2_flag{0};
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.tokens.empty() && req.start_pos >= 5632) {
                std::unique_lock<std::mutex> lk(sync_mu);
                if (!conv_b_at_pressure) {
                    conv_b_at_pressure = true;
                    sync_cv.notify_all();
                    sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return conv_a2_cancelled; });
                }
            }
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 256};
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        const std::vector<int32_t> conv_b = make_tokens(2200, 7088);
        const std::vector<int32_t> conv_a2 = make_tokens(1200, 2384);

        std::future<GenerateStats> fb = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = conv_b}, 8, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; });
        });
        {
            std::unique_lock<std::mutex> lk(sync_mu);
            sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return conv_b_at_pressure; });
        }
        std::future<GenerateStats> fa2 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = conv_a2}, 8, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; },
                                 CancelToken{&cancel_a2_flag});
        });
        cancel_a2_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                             std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sync_mu);
            conv_a2_cancelled = true;
        }
        sync_cv.notify_all();

        const GenerateStats sa2 = fa2.get();
        const GenerateStats sb = fb.get();
        SEPPIA_TEST_EQ(sa2.finish, FinishReason::cancelled);
        SEPPIA_TEST_EQ(sb.finish, FinishReason::length);
        SEPPIA_TEST_EQ(sb.generated_tokens, 8);
        loop.clear_caches();
        const KvPoolStats ks_clear = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks_clear.active_slots, 0);
        SEPPIA_TEST_EQ(ks_clear.free_pages, ks_clear.mapped_pages);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 96;
        spec.mapped_kv_pages = 96;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::fp8;
        runtime.init_batch_pool({2, 96, 96, 0, 0});

        std::mutex sync_mu;
        std::condition_variable sync_cv;
        bool f0_started = false;
        bool f1_submitted = false;
        engine::ClockFn clock = [&] {
            {
                std::lock_guard<std::mutex> lk(sync_mu);
                if (f0_started && !f1_submitted) {
                    f1_submitted = true;
                    sync_cv.notify_all();
                }
            }
            return std::chrono::steady_clock::now();
        };
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.tokens.empty() && req.start_pos == 0 && req.tokens[0] == 41) {
                std::unique_lock<std::mutex> lk(sync_mu);
                if (!f0_started) {
                    f0_started = true;
                    sync_cv.notify_all();
                    sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return f1_submitted; });
                }
            }
        };

        std::atomic<uint8_t> cancel_survivor{0};
        std::atomic<bool> saw_preempt{false};
        std::atomic<const engine::Loop*> loop_ptr{nullptr};
        runtime.on_step_batch = [&](const models::BatchRequest& batch) {
            const engine::Loop* lp = loop_ptr.load(std::memory_order_acquire);
            if (lp != nullptr && batch.slots.size() == 1 &&
                lp->kv_pool().stats().preemptions >= 1) {
                saw_preempt.store(true, std::memory_order_release);
                cancel_survivor.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                      std::memory_order_release);
            }
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256, .min_park_tokens = 256};
        engine::Loop loop(runtime, nullptr, nullptr, cfg, {}, clock);
        loop_ptr.store(&loop, std::memory_order_release);

        const std::vector<int32_t> prompt0(320, 41);
        const std::vector<int32_t> prompt1(320, 42);
        std::future<GenerateStats> f0 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = prompt0}, 640, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; },
                                 CancelToken{&cancel_survivor});
        });
        {
            std::unique_lock<std::mutex> lk(sync_mu);
            sync_cv.wait_for(lk, std::chrono::seconds(2), [&] { return f0_started; });
        }
        std::future<GenerateStats> f1 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = prompt1}, 640, Sampling{.temperature = 0.0f}, {},
                                 [](std::span<const int32_t>) { return true; });
        });

        const bool done0 = f0.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        const bool done1 = f1.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        SEPPIA_TEST_CHECK(done0 && done1);
        const GenerateStats s0 = f0.get();
        const GenerateStats s1 = f1.get();
        SEPPIA_TEST_CHECK(saw_preempt.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(loop.kv_pool().stats().preemptions >= 1);
        SEPPIA_TEST_EQ(s0.finish, FinishReason::cancelled);
        SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s1.generated_tokens, 640);
        loop.clear_caches();
        const KvPoolStats ks_clear = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks_clear.active_slots, 0);
        SEPPIA_TEST_EQ(ks_clear.free_pages, ks_clear.mapped_pages);
        loop.kv_pool().verify_invariants();
    }
}

void test_checkpoint_idle_park_and_supersede_matrix() {
    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };

    for (models::BranchMode mode :
         {models::BranchMode::checkpointed, models::BranchMode::any_page}) {
        for (kv::Format fmt : {kv::Format::int8, kv::Format::seal2}) {
            for (int ckpt_slots : {1, 2}) {
                for (tier::Kind kind :
                     {tier::Kind::host_ram, tier::Kind::disk, tier::Kind::host_and_disk}) {
                    test::TempDir tmp("ckpt_idle_supersede");
                    tier::Fingerprint fp{};
                    fp.model_hash = 0x771122334455ULL;
                    fp.kv_format = fmt;

                    std::unique_ptr<tier::Store> store;
                    if (kind == tier::Kind::host_ram) {
                        store = std::make_unique<SlabAndDiskStore>(std::size_t{1} << 20, nullptr);
                    } else if (kind == tier::Kind::disk) {
                        store = tier::disk::open(tmp.path(), std::size_t{1} << 20, fp);
                    } else {
                        store = std::make_unique<SlabAndDiskStore>(
                            std::size_t{1} << 20,
                            tier::disk::open(tmp.path(), std::size_t{1} << 20, fp));
                    }

                    models::BatchSpec spec{};
                    spec.branch_mode = mode;
                    spec.page_tokens = 16;
                    spec.min_prefix_align_tokens = 16;
                    spec.max_slots = 4;
                    spec.recommended_max_slots = 4;
                    spec.max_kv_pages = 512;
                    spec.mapped_kv_pages = 512;
                    spec.checkpoint_slots = (mode == models::BranchMode::checkpointed) ? ckpt_slots : 0;

                    FakeBatchRuntime runtime(spec, 4096);
                    runtime.kv_format_override = fmt;
                    runtime.init_batch_pool({4, 512, 512, spec.checkpoint_slots, 0});

                    std::mutex page_mu;
                    std::vector<uint32_t> page_bytes(512, 0u);
                    std::vector<int32_t> slot0_last_pages;
                    runtime.on_prefill = [&](const models::PrefillRequest& req) {
                        std::lock_guard<std::mutex> lk(page_mu);
                        const int p_lo = req.start_pos / 16;
                        const int p_hi = (req.start_pos + static_cast<int>(req.tokens.size()) + 15) / 16;
                        for (int p = p_lo; p < p_hi && p < static_cast<int>(req.page_ids.size()); ++p) {
                            const int32_t pid = req.page_ids[static_cast<std::size_t>(p)];
                            if (pid >= 0 && pid < static_cast<int32_t>(page_bytes.size())) {
                                page_bytes[static_cast<std::size_t>(pid)] =
                                    0xA0000000u | static_cast<uint32_t>(p);
                            }
                        }
                        if (req.slot_id == 0) {
                            slot0_last_pages.assign(req.page_ids.begin(), req.page_ids.end());
                        }
                    };
                    runtime.on_copy_kv_pages = [&](std::span<const int32_t> dst,
                                                   std::span<const int32_t> src) {
                        std::lock_guard<std::mutex> lk(page_mu);
                        for (std::size_t i = 0; i < dst.size(); ++i) {
                            page_bytes[static_cast<std::size_t>(dst[i])] =
                                page_bytes[static_cast<std::size_t>(src[i])];
                        }
                    };
                    runtime.on_step_batch = [&](const models::BatchRequest&) {
                        std::lock_guard<std::mutex> lk(page_mu);
                        if (kv::is_sealed(fmt) && !slot0_last_pages.empty()) {
                            for (int32_t pid : slot0_last_pages) {
                                if (pid >= 0 && pid < static_cast<int32_t>(page_bytes.size())) {
                                    page_bytes[static_cast<std::size_t>(pid)] = 0xDEADBEEFu;
                                }
                            }
                        }
                    };

                    std::atomic<int> snapshot_calls{0};
                    std::atomic<int> park_calls{0};
                    std::atomic<int> corrupted_parks{0};
                    engine::LoopHostOps ops{};
                    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                                         std::optional<models::SlotRef> state_slot, uint64_t prot,
                                         uint64_t& out_id) -> bool {
                        park_calls.fetch_add(1, std::memory_order_relaxed);
                        std::vector<std::byte> blob(pids.size() * sizeof(uint32_t));
                        {
                            std::lock_guard<std::mutex> lk(page_mu);
                            for (std::size_t i = 0; i < pids.size(); ++i) {
                                const uint32_t val =
                                    page_bytes[static_cast<std::size_t>(pids[i])];
                                if (kv::is_sealed(fmt) && state_slot.has_value() &&
                                    state_slot->kind == models::SlotKind::checkpoint &&
                                    val == 0xDEADBEEFu) {
                                    corrupted_parks.fetch_add(1, std::memory_order_relaxed);
                                }
                                std::memcpy(blob.data() + i * sizeof(uint32_t), &val,
                                            sizeof(uint32_t));
                            }
                        }
                        const auto id = store->park_bytes(entry, blob, prot);
                        if (!id.has_value()) return false;
                        out_id = *id;
                        return true;
                    };
                    ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                                      std::optional<models::SlotRef> state_slot,
                                                      std::vector<std::byte>& out_blob) -> bool {
                        snapshot_calls.fetch_add(1, std::memory_order_relaxed);
                        out_blob.resize(pids.size() * sizeof(uint32_t));
                        std::lock_guard<std::mutex> lk(page_mu);
                        for (std::size_t i = 0; i < pids.size(); ++i) {
                            const uint32_t val = page_bytes[static_cast<std::size_t>(pids[i])];
                            if (kv::is_sealed(fmt) && state_slot.has_value() &&
                                state_slot->kind == models::SlotKind::checkpoint &&
                                val == 0xDEADBEEFu) {
                                corrupted_parks.fetch_add(1, std::memory_order_relaxed);
                            }
                            std::memcpy(out_blob.data() + i * sizeof(uint32_t), &val,
                                        sizeof(uint32_t));
                        }
                        return !out_blob.empty();
                    };
                    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                            std::optional<models::SlotRef>, CancelToken) -> bool {
                        std::vector<std::byte> blob(pids.size() * sizeof(uint32_t));
                        if (!store->restore_bytes(id, blob)) return false;
                        std::lock_guard<std::mutex> lk(page_mu);
                        for (std::size_t i = 0; i < pids.size(); ++i) {
                            uint32_t val = 0;
                            std::memcpy(&val, blob.data() + i * sizeof(uint32_t), sizeof(uint32_t));
                            page_bytes[static_cast<std::size_t>(pids[i])] = val;
                        }
                        return true;
                    };

                    engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                                           .min_park_tokens = 64,
                                           .idle_vmm_reclaim_ms = 0};
                    engine::Loop loop(runtime, nullptr, store.get(), cfg, std::move(ops));

                    const std::vector<int32_t> p1 = make_seq(1000, 134);
                    (void)loop.generate(Prompt{.ids = p1}, 5, Sampling{}, {}, sink);
                    std::vector<int32_t> p2 = p1;
                    const std::vector<int32_t> ext = make_seq(2000, 64);
                    p2.insert(p2.end(), ext.begin(), ext.end());
                    (void)loop.generate(Prompt{.ids = p2}, 5, Sampling{}, {}, sink);

                    const std::vector<int32_t> foreign_b = make_seq(5000, 140);
                    (void)loop.generate(Prompt{.ids = foreign_b}, 4, Sampling{}, {}, sink);
                    (void)loop.force_park_to_disk();
                    loop.clear_caches(tier::TierMask::l1_vram);

                    SEPPIA_TEST_EQ(corrupted_parks.load(std::memory_order_acquire), 0);
                    if (kind == tier::Kind::host_and_disk) {
                        SEPPIA_TEST_EQ(snapshot_calls.load(std::memory_order_acquire), 0);
                        SEPPIA_TEST_CHECK(park_calls.load(std::memory_order_acquire) > 0);
                    }

                    std::vector<int32_t> p1_sib(p1.begin(), p1.begin() + 128);
                    const std::vector<int32_t> sib_tail = make_seq(7000, 32);
                    p1_sib.insert(p1_sib.end(), sib_tail.begin(), sib_tail.end());
                    const GenerateStats sib =
                        loop.generate(Prompt{.ids = p1_sib}, 2, Sampling{}, {}, sink);
                    SEPPIA_TEST_CHECK(sib.reused_tokens >= 112);
                    SEPPIA_TEST_EQ(sib.reuse, ReuseMode::parked);
                    loop.kv_pool().verify_invariants();
                }
            }
        }
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 128;
        spec.checkpoint_slots = 1;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 128, 1, 0});

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 64,
                               .idle_vmm_reclaim_ms = 0};
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        const std::vector<int32_t> short_t1 = make_seq(9000, 50);
        const GenerateStats g1 = loop.generate(Prompt{.ids = short_t1}, 3, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(g1.generated_tokens, 3);

        std::vector<int32_t> short_t2 = short_t1;
        short_t2.push_back((9000 * 10 + 50) % 900 + 1);
        short_t2.push_back((9000 * 10 + 51) % 900 + 1);
        const std::vector<int32_t> delta = make_seq(9500, 16);
        short_t2.insert(short_t2.end(), delta.begin(), delta.end());

        const GenerateStats g2 = loop.generate(Prompt{.ids = short_t2}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(g2.reuse, ReuseMode::extend);
        const std::span<const int32_t> ckpt_prefix(short_t2.data(), 64);
        SEPPIA_TEST_CHECK(loop.kv_pool().find_checkpoint_slot(ckpt_prefix, {}, 0) >= 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_idle_reclaim_zero_disabled_and_partial_park_abort() {
    SEPPIA_TEST_EQ(engine::LoopConfig{}.idle_vmm_reclaim_ms, 60000);
    const auto sink = [](std::span<const int32_t>) { return true; };
    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 0;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 0, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        SlabAndDiskStore store(std::size_t{1} << 20, nullptr);
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 32u, std::byte{0x11});
            const auto id = store.park_bytes(e, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 32u);
            return store.restore_bytes(id, blob);
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 64,
                               .idle_vmm_reclaim_ms = 0};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

        const std::vector<int32_t> p1 = make_seq(100, 512);
        (void)loop.generate(Prompt{.ids = p1}, 3, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(runtime.batch_spec().mapped_kv_pages > 16);

        for (int i = 0; i < 16; ++i) {
            loop.clear_caches(tier::TierMask::none);
        }
        SEPPIA_TEST_EQ(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_CHECK(runtime.batch_spec().mapped_kv_pages > 16);
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 1;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 1, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        SlabAndDiskStore store(std::size_t{1} << 20, nullptr);
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        bool park_invoked = false;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 32u, std::byte{0x22});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                park_invoked = true;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 32u);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> p1 = make_seq(300, 390);
        std::vector<int32_t> generated;
        (void)loop.generate(Prompt{.ids = p1}, 200, Sampling{}, {},
                            [&](std::span<const int32_t> toks) {
                                generated.insert(generated.end(), toks.begin(), toks.end());
                                return true;
                            });
        const int mapped_before = runtime.batch_spec().mapped_kv_pages;
        SEPPIA_TEST_CHECK(mapped_before > 16);

        loop.clear_caches(tier::TierMask::none);
        fake_ms.store(100, std::memory_order_release);
        loop.clear_caches(tier::TierMask::none);
        {
            std::unique_lock<std::mutex> lk(ev_mu);
            ev_cv.wait_for(lk, std::chrono::seconds(2), [&] { return park_invoked; });
        }
        loop.clear_caches(tier::TierMask::none);

        SEPPIA_TEST_EQ(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, mapped_before);

        std::vector<int32_t> p2 = p1;
        p2.insert(p2.end(), generated.begin(), generated.end() - 1);
        p2.push_back(777);
        const GenerateStats g2 = loop.generate(Prompt{.ids = p2}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(g2.reuse, ReuseMode::extend);
        SEPPIA_TEST_EQ(g2.reused_tokens, static_cast<int>(p2.size()) - 1);
        loop.kv_pool().verify_invariants();
    }
}

void test_tier_evict_and_replace_detaches_kv_pool() {
    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };

    {
        test::TempDir tmp("tier_evict_detach_disk");
        tier::Fingerprint fp{};
        fp.model_hash = 0xAA11BB22ULL;
        fp.kv_format = kv::Format::int8;
        auto disk = tier::disk::open(tmp.path(), 512, fp);

        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 256;
        spec.mapped_kv_pages = 256;
        spec.checkpoint_slots = 0;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x33});
            const auto id = disk->park_bytes(e, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return disk->restore_bytes(id, blob);
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 64,
                               .idle_vmm_reclaim_ms = 0};
        engine::Loop loop(runtime, nullptr, disk.get(), cfg, std::move(ops));

        const std::vector<int32_t> pa = make_seq(100, 64);
        const std::vector<int32_t> pb = make_seq(200, 64);
        const std::vector<int32_t> pc = make_seq(300, 64);

        (void)loop.generate(Prompt{.ids = pa}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = pb}, 2, Sampling{}, {}, sink);
        const uint64_t id_a = loop.kv_pool().find_tier_entry_id(pa, {}, 0);
        SEPPIA_TEST_CHECK(id_a != 0);

        (void)loop.generate(Prompt{.ids = pc}, 2, Sampling{}, {}, sink);
        (void)loop.generate(Prompt{.ids = make_seq(400, 64)}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(disk->meta(id_a) == nullptr);
        SEPPIA_TEST_EQ(loop.kv_pool().find_tier_entry_id(pa, {}, 0), uint64_t{0});

        const uint64_t id_c_before = loop.kv_pool().find_tier_entry_id(pc, {}, 0);
        SEPPIA_TEST_CHECK(id_c_before != 0);
        (void)loop.warm_prefix(pc, 0);
        const uint64_t id_c_after = loop.kv_pool().find_tier_entry_id(pc, {}, 0);
        SEPPIA_TEST_CHECK(id_c_after != 0 && id_c_after != id_c_before);
        SEPPIA_TEST_CHECK(disk->meta(id_c_before) == nullptr);
        SEPPIA_TEST_CHECK(disk->meta(id_c_after) != nullptr);
        loop.kv_pool().verify_invariants();
    }

    {
        test::TempDir tmp("tier_evict_detach_tsan");
        tier::Fingerprint fp{};
        fp.model_hash = 0xCC33DD44ULL;
        fp.kv_format = kv::Format::int8;
        auto disk = tier::disk::open(tmp.path(), 768, fp);
        SlabAndDiskStore store(512, std::move(disk));

        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 4;
        spec.max_kv_pages = 256;
        spec.mapped_kv_pages = 256;
        spec.checkpoint_slots = 0;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({4, 256, 256, 0, 0});

        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x55});
            const auto id = store.park_bytes(e, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return store.restore_bytes(id, blob);
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 64,
                               .idle_vmm_reclaim_ms = 0};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

        std::vector<std::vector<int32_t>> prompts;
        for (int i = 0; i < 8; ++i) prompts.push_back(make_seq(1000 + i * 200, 64));

        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (int r = 0; r < 6; ++r) {
                    const auto& p = prompts[static_cast<std::size_t>((t * 2 + r) % 8)];
                    (void)loop.generate(Prompt{.ids = p}, 2, Sampling{}, {}, sink);
                }
            });
        }
        for (auto& th : threads) th.join();
        loop.clear_caches(tier::TierMask::none);

        for (const auto& p : prompts) {
            const uint64_t tid = loop.kv_pool().find_tier_entry_id(p, {}, 0);
            if (tid != 0) {
                SEPPIA_TEST_CHECK(store.meta(tid) != nullptr);
            }
        }
        loop.kv_pool().verify_invariants();
    }
}

void test_plan_pool_ranks_active_before_extra_checkpoints() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 32;
    spec.recommended_max_slots = 32;
    spec.max_kv_pages = 4096;
    spec.mapped_kv_pages = 128;
    spec.checkpoint_slots = 8;
    spec.kv_page_bytes = 256 * 1024;
    spec.checkpoint_bytes = 128 * k_mib;
    spec.slot_state_bytes = 128 * k_mib;
    spec.max_spec_verify_rows = 32;
    spec.spec_verify_row_bytes = 16 * k_mib;
    spec.max_neural_spec_slots = 8;
    spec.max_suffix_spec_slots = 8;

    testing::PoolCase in{};
    in.spec = spec;
    in.requested_max_batch_slots = 0;
    in.target_ctx_tokens = 65536;
    in.vram_reserve_bytes = 512 * k_mib;
    in.kv_grow = true;
    in.kv_initial_mapped_pages = 128;
    in.use_multi_slot_spec = true;
    in.draft_caps.max_neural_slots = 8;
    in.draft_caps.max_suffix_slots = 8;
    in.draft_caps.neural_slot_bytes = 8 * k_mib;
    in.free_vram_bytes = 3700 * k_mib;

    const auto res = testing::resolve(in);
    SEPPIA_TEST_EQ(res.checkpoint_slots, 1);
    SEPPIA_TEST_EQ(res.max_slots, 12);
}

void test_park_pressure_turn_two() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 2,
                                 .recommended_max_slots = 2,
                                 .max_kv_pages = 512,
                                 .mapped_kv_pages = 512,
                                 .checkpoint_slots = 8};
    for (const bool background : {false, true}) {
        FakeBatchRuntime runtime(spec, 8192);
        runtime.init_batch_pool({2, 512, 512, 8, 0});
        test::TempDir tmp("park_turn_two");
        auto disk = tier::disk::open(tmp.path(), std::size_t{2} << 20, {});
        SlabAndDiskStore host(std::size_t{2} << 20, nullptr);
        tier::Store& store = background ? *disk : static_cast<tier::Store&>(host);
        tier::Entry held;
        held.tokens.assign(64, 37);
        const std::vector<std::byte> sentinel(128, std::byte{0xac});
        const auto id = store.park_bytes(std::move(held), sentinel).value();
        std::atomic<int> direct{0}, snapshots{0}, fences{0};
        enum class Fault { pressure, transfer, device, fence };
        std::atomic<bool> pending{false};
        std::atomic<Fault> fault{Fault::pressure};
        engine::LoopHostOps ops{};
        const auto refuse = [&]() -> bool {
            pending = true;
            if (fault == Fault::transfer) throw TransferFault{};
            if (fault == Fault::device) throw DeviceError(17, false, "park");
            constexpr admission::Resource gpu{admission::ResourceKind::device};
            admission::Ledger ledger({{gpu, admission::Account{.free_bytes = 1016832}}});
            auto grant = ledger.reserve(std::array{admission::Amount{gpu, std::size_t{16} << 20}});
            return true;
        };
        ops.park_pages = [&](const tier::Entry&, std::span<const int32_t>,
                             std::optional<models::SlotRef>, uint64_t, uint64_t&) {
            ++direct;
            return refuse();
        };
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t>,
                                          std::optional<models::SlotRef>, std::vector<std::byte>&) {
            ++snapshots;
            return refuse();
        };
        ops.fence_park_reads = [&] {
            if (pending.exchange(false)) ++fences;
            if (fault == Fault::fence) throw DeviceError(17, false, "park fence");
        };
        runtime.on_prefill = [&](const models::PrefillRequest&) { SEPPIA_TEST_CHECK(!pending); };
        const engine::LoopConfig cfg{.prefill_chunk_tokens = 512, .min_park_tokens = 64,
                                     .idle_vmm_reclaim_ms = engine::k_idle_vmm_reclaim_disabled};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));
        const auto run = [&](const std::vector<int32_t>& tokens, int n) {
            return loop.generate(Prompt{.ids = tokens}, n, Sampling{}, {},
                                 [](std::span<const int32_t>) { return true; });
        };
        std::vector<int32_t> prompt(3905, 23);
        SEPPIA_TEST_EQ(run(prompt, 64).generated_tokens, 64);
        prompt.resize(3912, 91);
        const auto second = run(prompt, 64);
        SEPPIA_TEST_EQ(second.generated_tokens, 64);
        SEPPIA_TEST_EQ(second.reuse, ReuseMode::checkpoint);
        SEPPIA_TEST_CHECK(second.reused_tokens > 0 && second.reused_tokens <= 3905);
        loop.clear_caches(tier::TierMask::none);
        SEPPIA_TEST_CHECK(background ? snapshots > 0 : direct > 0);
        SEPPIA_TEST_CHECK(!pending);
        SEPPIA_TEST_EQ(fences.load(), direct.load() + snapshots.load());
        SEPPIA_TEST_EQ(loop.force_park_to_disk(), background ? 1u : 0u);
        fault = Fault::transfer;
        SEPPIA_TEST_THROWS(loop.force_park_to_disk(), TransferFault);
        fault = Fault::device;
        SEPPIA_TEST_THROWS(loop.force_park_to_disk(), DeviceError);
        fault = Fault::fence;
        SEPPIA_TEST_THROWS(loop.force_park_to_disk(), DeviceError);
        fault = Fault::pressure;
        SEPPIA_TEST_CHECK(!pending);
        SEPPIA_TEST_EQ(fences.load(), direct.load() + snapshots.load());
        std::vector<std::byte> copy(sentinel.size());
        SEPPIA_TEST_CHECK(store.restore_bytes(id, copy));
        SEPPIA_TEST_CHECK(copy == sentinel);
        SEPPIA_TEST_EQ(store.list_entries().size(), 1u);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_turn2_no_redundant_idle_ckpt_park_or_cross_slot_fence() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 512;
    spec.mapped_kv_pages = 512;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec, 4096);
    runtime.init_batch_pool({4, 512, 512, 2, 0});

    SlabAndDiskStore store(std::size_t{4} << 20, nullptr);
    std::atomic<int> park_calls{0};
    std::atomic<int> fence_calls{0};

    engine::LoopHostOps ops{};
    ops.fence_park_reads = [&] { fence_calls.fetch_add(1, std::memory_order_relaxed); };
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) -> bool {
        park_calls.fetch_add(1, std::memory_order_relaxed);
        std::vector<std::byte> blob(pids.size() * sizeof(uint32_t), std::byte{1});
        const auto id = store.park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) -> bool {
        std::vector<std::byte> blob(pids.size() * sizeof(uint32_t));
        return store.restore_bytes(id, blob);
    };

    engine::LoopConfig cfg{
        .prefill_chunk_tokens = 256,
        .min_park_tokens = 64,
        .idle_vmm_reclaim_ms = 0,
    };
    engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));
    const auto sink = [](std::span<const int32_t>) { return true; };

    auto make_seq = [](int32_t base, int count) {
        std::vector<int32_t> out(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };

    const std::vector<int32_t> p1 = make_seq(1000, 134);
    (void)loop.generate(Prompt{.ids = p1}, 5, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls.load(std::memory_order_acquire), 0);

    std::vector<int32_t> p2(p1.begin(), p1.begin() + 128);
    const std::vector<int32_t> tail2 = make_seq(2000, 65);
    p2.insert(p2.end(), tail2.begin(), tail2.end());
    const GenerateStats t2 = loop.generate(Prompt{.ids = p2}, 5, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(t2.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(park_calls.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(fence_calls.load(std::memory_order_acquire), 0);

    const std::vector<int32_t> p3 = make_seq(5000, 141);
    (void)loop.generate(Prompt{.ids = p3}, 5, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(park_calls.load(std::memory_order_acquire), 1);

    const int fences_after_evict = fence_calls.load(std::memory_order_acquire);
    const std::vector<int32_t> p4(p2.begin(), p2.begin() + 192);
    std::vector<int32_t> p4_full = p4;
    p4_full.push_back(9999);
    const GenerateStats t4 = loop.generate(Prompt{.ids = p4_full}, 3, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(t4.reuse, ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(fence_calls.load(std::memory_order_acquire), fences_after_evict);
    loop.kv_pool().verify_invariants();
}

void test_spilled_prefill_ladder_cartesian_matrix() {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const auto sink = [](std::span<const int32_t>) { return true; };

    struct PrefillTrace {
        std::vector<int> starts;
        std::vector<int> lengths;
        std::vector<int> saved_splits;
        int calls = 0;
    };

    auto run_trace = [&](FakeBatchRuntime& runtime, engine::Loop& loop, const Prompt& prompt,
                         int max_new_tokens, int page_tokens) -> PrefillTrace {
        PrefillTrace tr{};
        int last_end = 0;
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            ++tr.calls;
            tr.starts.push_back(req.start_pos);
            tr.lengths.push_back(static_cast<int>(req.tokens.size()));
            last_end = req.start_pos + static_cast<int>(req.tokens.size());
        };
        runtime.on_copy_slot = [&](models::SlotRef dst, models::SlotRef src) {
            if (dst.kind == models::SlotKind::checkpoint && src.kind == models::SlotKind::active) {
                tr.saved_splits.push_back(last_end);
            }
        };
        (void)loop.generate(prompt, max_new_tokens, Sampling{}, {}, sink);
        runtime.on_prefill = nullptr;
        runtime.on_copy_slot = nullptr;

        const int n = static_cast<int>(prompt.ids.size());
        int cursor = 0;
        for (std::size_t i = 0; i < tr.starts.size(); ++i) {
            SEPPIA_TEST_EQ(tr.starts[i], cursor);
            SEPPIA_TEST_CHECK(tr.lengths[i] > 0);
            cursor += tr.lengths[i];
        }
        SEPPIA_TEST_EQ(cursor, n);

        const int min_ckpt = (max_new_tokens == 0) ? page_tokens : std::max(page_tokens, 64);
        const int full_aligned = (n / page_tokens) * page_tokens;
        const int replay_aligned = (std::max(0, n - 1) / page_tokens) * page_tokens;
        const int aligned_end =
            (max_new_tokens > 0 && replay_aligned >= min_ckpt) ? replay_aligned : full_aligned;
        for (int sp : tr.saved_splits) {
            SEPPIA_TEST_EQ(sp % page_tokens, 0);
            SEPPIA_TEST_CHECK(sp > 0 && sp <= aligned_end);
        }
        loop.clear_caches(tier::TierMask::all);
        return tr;
    };

    std::vector<int32_t> master_prompt(524288);
    int32_t prompt_salt = 1;
    auto prompt_view = [&](int len) -> Prompt {
        ++prompt_salt;
        master_prompt[0] = 100000 + prompt_salt;
        return Prompt{.ids = std::span<const int32_t>(master_prompt.data(),
                                                      static_cast<std::size_t>(len))};
    };
    for (std::size_t i = 0; i < master_prompt.size(); ++i) {
        master_prompt[i] = static_cast<int32_t>(100 + (i % 7919u));
    }

    auto make_spill = [](bool active, std::size_t off_gpu, double pcie) noexcept -> SpillStats {
        SpillStats s{};
        s.is_active = active;
        s.off_gpu_expert_bytes = off_gpu;
        s.measured_pcie_gbps = pcie;
        return s;
    };
    const std::array<SpillStats, 13> regimes = {{
        make_spill(false, 0, 0.0),
        make_spill(true, 0, 0.0),
        make_spill(true, 1u * k_gib, 25.0),
        make_spill(true, 20u * k_gib, 25.0),
        make_spill(true, 41u * k_gib, 14.0),
        make_spill(true, 41u * k_gib, 12.0),
        make_spill(true, 41u * k_gib, 50.0),
        make_spill(true, 20u * k_gib, 0.0),
        make_spill(true, 20u * k_gib, -1.0),
        make_spill(true, 20u * k_gib, std::numeric_limits<double>::quiet_NaN()),
        make_spill(true, 20u * k_gib, std::numeric_limits<double>::infinity()),
        make_spill(true, 20u * k_gib, 1e9),
        make_spill(true, std::numeric_limits<std::size_t>::max() / 2u, 12.0),
    }};

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 36864;
        spec.mapped_kv_pages = 36864;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 589824);
        runtime.init_batch_pool({2, 36864, 36864, 4, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 65536;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        runtime.spill_stats_override = regimes[0];
        const PrefillTrace res_24k = run_trace(runtime, loop, prompt_view(24000), 2, 16);
        SEPPIA_TEST_CHECK(res_24k.saved_splits.size() >= std::size_t{2});

        runtime.spill_stats_override = regimes[1];
        const PrefillTrace sp_24k = run_trace(runtime, loop, prompt_view(24000), 2, 16);
        SEPPIA_TEST_EQ(sp_24k.starts.size(), std::size_t{2});
        SEPPIA_TEST_EQ(sp_24k.starts[0], 0);
        SEPPIA_TEST_EQ(sp_24k.starts[1], 23984);

        const PrefillTrace sp_40k = run_trace(runtime, loop, prompt_view(40000), 2, 16);
        SEPPIA_TEST_EQ(sp_40k.starts.size(), std::size_t{2});
        SEPPIA_TEST_EQ(sp_40k.starts[0], 0);
        SEPPIA_TEST_EQ(sp_40k.starts[1], 39984);

        const PrefillTrace sp_60k = run_trace(runtime, loop, prompt_view(60000), 2, 16);
        SEPPIA_TEST_EQ(sp_60k.starts.size(), std::size_t{3});
        SEPPIA_TEST_EQ(sp_60k.starts[0], 0);
        SEPPIA_TEST_EQ(sp_60k.starts[1], 32768);
        SEPPIA_TEST_EQ(sp_60k.starts[2], 59984);

        runtime.spill_stats_override = regimes[2];
        const PrefillTrace tiny_60k = run_trace(runtime, loop, prompt_view(60000), 2, 16);
        SEPPIA_TEST_CHECK(std::find(tiny_60k.saved_splits.begin(), tiny_60k.saved_splits.end(),
                                    16384) != tiny_60k.saved_splits.end());

        runtime.spill_stats_override = regimes[3];
        const PrefillTrace med_60k = run_trace(runtime, loop, prompt_view(60000), 2, 16);
        SEPPIA_TEST_EQ(med_60k.starts.size(), std::size_t{3});
        SEPPIA_TEST_EQ(med_60k.starts[1], 32768);

        runtime.spill_stats_override = regimes[4];
        const PrefillTrace heavy_60k = run_trace(runtime, loop, prompt_view(60000), 2, 16);
        SEPPIA_TEST_EQ(heavy_60k.starts.size(), std::size_t{2});
        SEPPIA_TEST_EQ(heavy_60k.starts[1], 59984);
        const PrefillTrace heavy_128k = run_trace(runtime, loop, prompt_view(131072), 2, 16);
        SEPPIA_TEST_CHECK(std::find(heavy_128k.saved_splits.begin(), heavy_128k.saved_splits.end(),
                                    65536) != heavy_128k.saved_splits.end());

        constexpr std::array<int, 15> k_lengths = {128,   4096,  8192,  15360,  16384,
                                                   24576, 32768, 40960, 57344,  61440,
                                                   65536, 98304, 131072, 262144, 524288};
        for (int len : k_lengths) {
            runtime.spill_stats_override = regimes[0];
            const PrefillTrace base = run_trace(runtime, loop, prompt_view(len), 2, 16);
            for (std::size_t ri = 1; ri < regimes.size(); ++ri) {
                runtime.spill_stats_override = regimes[ri];
                const PrefillTrace cur = run_trace(runtime, loop, prompt_view(len), 2, 16);
                SEPPIA_TEST_CHECK(cur.calls <= base.calls);
            }
        }
    }

    {
        struct AxisRow {
            models::BranchMode mode;
            int ckpt_slots;
            int page_tokens;
            int align;
            int chunk;
            int max_new_tokens;
        };
        constexpr std::array<AxisRow, 14> k_axes = {{
            {models::BranchMode::checkpointed, 0, 16, 16, 16384, 2},
            {models::BranchMode::checkpointed, 1, 16, 16, 16384, 2},
            {models::BranchMode::checkpointed, 2, 16, 16, 2048, 2},
            {models::BranchMode::checkpointed, 2, 16, 16, 8192, 2},
            {models::BranchMode::checkpointed, 4, 16, 16, 16384, 2},
            {models::BranchMode::checkpointed, 4, 16, 16, 65536, 0},
            {models::BranchMode::checkpointed, 8, 16, 16, 16384, 2},
            {models::BranchMode::checkpointed, 4, 64, 64, 16384, 2},
            {models::BranchMode::checkpointed, 4, 64, 256, 16384, 2},
            {models::BranchMode::checkpointed, 4, 128, 128, 16384, 2},
            {models::BranchMode::checkpointed, 4, 128, 256, 65536, 2},
            {models::BranchMode::any_page, 0, 16, 16, 16384, 2},
            {models::BranchMode::any_page, 4, 16, 16, 16384, 2},
            {models::BranchMode::any_page, 4, 64, 64, 8192, 0},
        }};
        constexpr std::array<int, 4> k_axis_lens = {15360, 24576, 40960, 65536};
        for (const AxisRow& ax : k_axes) {
            const int pages = (131072 / ax.page_tokens) + 64;
            models::BatchSpec spec{};
            spec.branch_mode = ax.mode;
            spec.page_tokens = ax.page_tokens;
            spec.min_prefix_align_tokens = ax.align;
            spec.max_slots = 2;
            spec.recommended_max_slots = 2;
            spec.max_kv_pages = pages;
            spec.mapped_kv_pages = pages;
            spec.checkpoint_slots = ax.ckpt_slots;

            FakeBatchRuntime runtime(spec, 131072);
            runtime.init_batch_pool({2, pages, pages, ax.ckpt_slots, 0});
            engine::LoopConfig cfg{};
            cfg.prefill_chunk_tokens = ax.chunk;
            engine::Loop loop(runtime, nullptr, nullptr, cfg);

            for (int len : k_axis_lens) {
                runtime.spill_stats_override = regimes[0];
                const PrefillTrace base =
                    run_trace(runtime, loop, prompt_view(len), ax.max_new_tokens, ax.page_tokens);
                for (std::size_t ri : {std::size_t{1}, std::size_t{3}, std::size_t{4}}) {
                    runtime.spill_stats_override = regimes[ri];
                    const PrefillTrace sp = run_trace(runtime, loop, prompt_view(len),
                                                      ax.max_new_tokens, ax.page_tokens);
                    SEPPIA_TEST_CHECK(sp.calls <= base.calls);
                    if (ax.mode == models::BranchMode::any_page || ax.ckpt_slots < 2 ||
                        ax.max_new_tokens == 0) {
                        SEPPIA_TEST_CHECK(sp.saved_splits == base.saved_splits);
                    }
                }
            }
        }
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 8192;
        spec.mapped_kv_pages = 8192;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 131072);
        runtime.has_vision_override = true;
        runtime.init_batch_pool({2, 8192, 8192, 4, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 65536;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);
        runtime.spill_stats_override = regimes[1];

        Prompt p_exp = prompt_view(60000);
        p_exp.checkpoint_splits = {12000, 12005, 30000, 999999};
        p_exp.checkpoint_split_count = 4;
        const PrefillTrace tr_exp = run_trace(runtime, loop, p_exp, 2, 16);
        SEPPIA_TEST_CHECK(std::find(tr_exp.saved_splits.begin(), tr_exp.saved_splits.end(),
                                    12000) != tr_exp.saved_splits.end());
        SEPPIA_TEST_CHECK(std::find(tr_exp.saved_splits.begin(), tr_exp.saved_splits.end(),
                                    30000) != tr_exp.saved_splits.end());
        SEPPIA_TEST_CHECK(std::find(tr_exp.saved_splits.begin(), tr_exp.saved_splits.end(),
                                    32768) == tr_exp.saved_splits.end());

        auto rgb = std::make_shared<const std::vector<uint8_t>>(std::size_t{256} * 256 * 3, 127);
        const std::array<PromptImage, 1> vis_imgs = {
            PromptImage{.token_pos = 32750, .height_px = 256, .width_px = 256, .rgb = rgb}};
        const Prompt p_vis_base = prompt_view(60000);
        std::vector<int32_t> vis_ids(p_vis_base.ids.begin(), p_vis_base.ids.end());
        const int vis_toks = runtime.vision_grid().tokens(256, 256);
        for (int k = 0; k < vis_toks; ++k) {
            vis_ids[static_cast<std::size_t>(32750 + k)] = -1;
        }
        Prompt p_vis{};
        p_vis.ids = vis_ids;
        p_vis.images = vis_imgs;
        p_vis.checkpoint_splits = {32768, 0, 0, 0};
        p_vis.checkpoint_split_count = 1;

        runtime.supports_sliced_vision_override = false;
        const PrefillTrace tr_no_slice = run_trace(runtime, loop, p_vis, 2, 16);
        SEPPIA_TEST_CHECK(std::find(tr_no_slice.saved_splits.begin(),
                                    tr_no_slice.saved_splits.end(),
                                    32768) == tr_no_slice.saved_splits.end());

        runtime.supports_sliced_vision_override = true;
        const PrefillTrace tr_slice = run_trace(runtime, loop, p_vis, 2, 16);
        SEPPIA_TEST_CHECK(std::find(tr_slice.saved_splits.begin(), tr_slice.saved_splits.end(),
                                    32768) != tr_slice.saved_splits.end());
    }
}

void test_wave_r2_kv_integrity_vision_shrink_and_tight_budget() {
    constexpr std::size_t mib = std::size_t{1} << 20;
    for (std::size_t available : {0u, 768u, 1023u, 1024u, 1025u}) {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 64;
        spec.mapped_kv_pages = 16;
        spec.kv_page_bytes = std::size_t{64} << 20;

        FakeBatchRuntime rt(spec, 4096);
        rt.has_vision_override = true;
        rt.vision_scratch_override_bytes = std::size_t{512} << 20;
        rt.init_batch_pool({2, 64, 16, 0, 0});

        int mapped_at_vision_prefill = -1;
        rt.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.images.empty()) {
                mapped_at_vision_prefill = rt.batch_spec().mapped_kv_pages;
            }
        };

        engine::LoopHostOps ops{};
        ops.query_vram_bytes = [&]() -> std::pair<std::size_t, std::size_t> {
            if (available == 0) return {0, 0};
            return {available * mib, std::size_t{24} << 30};
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        cfg.vram_floor_bytes = std::size_t{512} << 20;
        engine::Loop loop(rt, nullptr, nullptr, cfg, std::move(ops));

        std::vector<int32_t> long_text(400);
        for (std::size_t i = 0; i < long_text.size(); ++i) long_text[i] = 10 + static_cast<int32_t>(i);
        (void)loop.generate(Prompt{.ids = long_text}, 2, Sampling{}, {}, {});
        const int grown_pages = rt.batch_spec().mapped_kv_pages;
        SEPPIA_TEST_CHECK(grown_pages >= 26);

        auto rgb = std::make_shared<std::vector<uint8_t>>(32u * 32u * 3u, 128u);
        std::vector<int32_t> img_prompt(32, 77);
        img_prompt[8] = -1;
        const std::array<PromptImage, 1> mp_imgs{PromptImage{8, 32, 32, rgb}};
        Prompt mp{};
        mp.ids = img_prompt;
        mp.images = mp_imgs;
        const GenerateStats ms = loop.generate(mp, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(ms.generated_tokens, 2);
        const int reclaimed = available && available < 1024
                                  ? static_cast<int>((1024 - available + 63) / 64)
                                  : 0;
        SEPPIA_TEST_EQ(mapped_at_vision_prefill, grown_pages - reclaimed);
        auto invalid = mp_imgs;
        invalid[0].token_pos = std::numeric_limits<int>::max();
        mp.images = invalid;
        SEPPIA_TEST_THROWS((void)loop.generate(mp, 2, Sampling{}, {}, {}), std::invalid_argument);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 64;
        spec.mapped_kv_pages = 64;
        FakeBatchRuntime rt(spec, 4096);
        rt.init_batch_pool({2, 64, 64, 0, 0});

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(rt, nullptr, nullptr, cfg);

        std::vector<int32_t> p1(64);
        for (int i = 0; i < 64; ++i) p1[static_cast<std::size_t>(i)] = 100 + i;
        (void)loop.generate(Prompt{.ids = p1, .cache_parkable = true}, 2, Sampling{}, {}, {});

        auto p1_ext = p1;
        p1_ext.push_back(999);
        const GenerateStats unparkable_hit =
            loop.generate(Prompt{.ids = p1_ext, .cache_parkable = false}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(unparkable_hit.reused_tokens, 0);
        SEPPIA_TEST_EQ(unparkable_hit.reuse, ReuseMode::none);

        std::vector<int32_t> p2(64);
        for (int i = 0; i < 64; ++i) p2[static_cast<std::size_t>(i)] = 300 + i;
        (void)loop.generate(Prompt{.ids = p2, .cache_parkable = false}, 2, Sampling{}, {}, {});
        auto p2_ext = p2;
        p2_ext.push_back(888);
        const GenerateStats after_unparkable =
            loop.generate(Prompt{.ids = p2_ext, .cache_parkable = true}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(after_unparkable.reused_tokens, 0);
        SEPPIA_TEST_EQ(after_unparkable.reuse, ReuseMode::none);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 64;
        spec.mapped_kv_pages = 64;
        FakeBatchRuntime rt(spec, 4096);
        rt.init_batch_pool({2, 64, 64, 0, 0});

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(rt, nullptr, nullptr, cfg);

        std::vector<int32_t> prompt(24);
        for (int i = 0; i < 24; ++i) prompt[static_cast<std::size_t>(i)] = 50 + i;
        std::vector<int32_t> close_seq(20);
        for (int i = 0; i < 20; ++i) close_seq[static_cast<std::size_t>(i)] = 600 + i;
        Sampling s{};
        s.temperature = 0.0f;
        s.constraint = std::make_shared<FakeForcedCloseConstraint>(2, close_seq);
        std::vector<int32_t> emitted;
        const GenerateStats st = loop.generate(
            Prompt{.ids = prompt}, 22, s, {}, [&](std::span<const int32_t> chunk) {
                emitted.insert(emitted.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_EQ(st.generated_tokens, 22);

        std::vector<int32_t> probe = prompt;
        probe.insert(probe.end(), emitted.begin(), emitted.end());
        probe.push_back(999);
        const GenerateStats follow = loop.generate(Prompt{.ids = probe}, 1, Sampling{}, {}, {});
        SEPPIA_TEST_CHECK(follow.reused_tokens <= 25);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 64;
        spec.mapped_kv_pages = 64;
        spec.checkpoint_slots = 2;
        FakeBatchRuntime rt(spec, 4096);
        rt.init_batch_pool({2, 64, 64, 2, 0});

        const std::vector<int32_t> expected_meta{42, -7, 1337};
        std::vector<int32_t> unpacked_meta;
        rt.on_pack_slot_metadata = [&](models::SlotRef) { return expected_meta; };
        rt.on_unpack_slot_metadata = [&](models::SlotRef, std::span<const int32_t> meta) {
            unpacked_meta.assign(meta.begin(), meta.end());
        };

        test::TempDir tmp("loop_r2_meta_roundtrip");
        tier::Fingerprint fp{};
        fp.model_hash = 0xCAFEBABEULL;
        auto disk_store = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);

        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot,
                             uint64_t& out_id) -> bool {
            std::vector<std::byte> blob(pids.size() * 64, std::byte{0x5A});
            const auto id = disk_store->park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t store_id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) -> bool {
            std::vector<std::byte> buf(pids.size() * 64);
            return disk_store->restore_bytes(store_id, buf);
        };

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        cfg.min_park_tokens = 64;
        engine::Loop loop(rt, nullptr, disk_store.get(), cfg, std::move(ops));

        std::vector<int32_t> p(128);
        for (int i = 0; i < 128; ++i) p[static_cast<std::size_t>(i)] = 200 + i;
        (void)loop.generate(Prompt{.ids = p}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_CHECK(loop.force_park_to_disk() >= 1);
        loop.clear_caches(tier::TierMask::l1_vram);

        auto p_next = p;
        p_next.push_back(777);
        const GenerateStats restored = loop.generate(Prompt{.ids = p_next}, 2, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(restored.reuse, ReuseMode::parked);
        SEPPIA_TEST_CHECK(unpacked_meta == expected_meta);
        loop.kv_pool().verify_invariants();
    }

    for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal2}) {
        for (models::BranchMode bm : {models::BranchMode::any_page, models::BranchMode::checkpointed}) {
            for (int tier_mode = 0; tier_mode < 3; ++tier_mode) {
                models::BatchSpec spec{};
                spec.branch_mode = bm;
                spec.page_tokens = 16;
                spec.min_prefix_align_tokens = 16;
                spec.max_slots = 4;
                spec.recommended_max_slots = 4;
                spec.max_kv_pages = 96;
                spec.mapped_kv_pages = 40;
                spec.checkpoint_slots = (bm == models::BranchMode::checkpointed) ? 4 : 0;

                FakeBatchRuntime rt(spec, 4096);
                rt.kv_format_override = fmt;
                rt.init_batch_pool({4, 96, 40, spec.checkpoint_slots, 0});

                test::TempDir tmp("loop_r2_tight_matrix");
                tier::Fingerprint fp{};
                fp.model_hash = 0x507000ULL ^ static_cast<uint64_t>(tier_mode);
                fp.kv_format = fmt;
                std::unique_ptr<tier::Store> store;
                engine::LoopHostOps ops{};
                std::atomic<int> park_calls{0};
                if (tier_mode > 0) {
                    store = tier::disk::open(tmp.path(), std::size_t{8} << 20, fp);
                    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                                         std::optional<models::SlotRef>, uint64_t prot,
                                         uint64_t& out_id) -> bool {
                        park_calls.fetch_add(1, std::memory_order_relaxed);
                        std::vector<std::byte> blob(pids.size() * 64, std::byte{0x33});
                        const auto id = store->park_bytes(entry, blob, prot);
                        if (!id.has_value()) return false;
                        out_id = *id;
                        return true;
                    };
                    if (tier_mode == 2) {
                        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                                          std::optional<models::SlotRef>,
                                                          std::vector<std::byte>& out_blob) -> bool {
                            park_calls.fetch_add(1, std::memory_order_relaxed);
                            out_blob.assign(pids.size() * 64, std::byte{0x44});
                            return true;
                        };
                    }
                    ops.restore_pages = [&](uint64_t store_id, std::span<const int32_t> pids,
                                            std::optional<models::SlotRef>, CancelToken) -> bool {
                        std::vector<std::byte> buf(pids.size() * 64);
                        return store->restore_bytes(store_id, buf);
                    };
                }

                engine::LoopConfig cfg{};
                cfg.prefill_chunk_tokens = 256;
                cfg.min_park_tokens = 64;
                engine::Loop loop(rt, nullptr, store.get(), cfg, std::move(ops));

                std::vector<int32_t> conv_a(512);
                std::vector<int32_t> conv_b(512);
                for (int i = 0; i < 512; ++i) {
                    conv_a[static_cast<std::size_t>(i)] = 100 + i;
                    conv_b[static_cast<std::size_t>(i)] = 1500 + i;
                }
                (void)loop.generate(Prompt{.ids = conv_a}, 4, Sampling{}, {}, {});
                (void)loop.generate(Prompt{.ids = conv_b}, 4, Sampling{}, {}, {});
                SEPPIA_TEST_CHECK(rt.batch_spec().mapped_kv_pages > 40);

                auto conv_a2 = conv_a;
                conv_a2.push_back(777);
                const GenerateStats hit_a =
                    loop.generate(Prompt{.ids = conv_a2}, 4, Sampling{}, {}, {});
                const int min_expected_reuse =
                    (kv::is_sealed(fmt) && bm == models::BranchMode::any_page) ? 256 : 480;
                SEPPIA_TEST_CHECK(hit_a.reused_tokens >= min_expected_reuse);
                SEPPIA_TEST_CHECK(hit_a.reuse != ReuseMode::none);
                if (tier_mode == 0) {
                    SEPPIA_TEST_EQ(loop.kv_pool().stats().evictions, uint64_t{0});
                }
                loop.kv_pool().verify_invariants();
            }
        }
    }
}

void test_wave_r4_device_error_health_cancel_restore_and_max_active_slots() {
    auto sink = [](std::span<const int32_t>) { return true; };
    auto make_prompt = [](int n, int32_t base) {
        std::vector<int32_t> out(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 64,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec, 1024);
        runtime.init_batch_pool({2, 64, 64, 0, 0});
        std::atomic<bool> drain_threw{false};
        runtime.on_prefill = [](const models::PrefillRequest&) {
            throw DeviceError(700, true, "simulated cudaErrorIllegalAddress");
        };

        engine::LoopHostOps ops{};
        ops.drain_stream = [&]() {
            drain_threw.store(true, std::memory_order_release);
            throw DeviceError(700, true, "drain_stream saw sticky device error");
        };
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg, std::move(ops));
        SEPPIA_TEST_CHECK(loop.is_healthy());

        bool caught_device_error = false;
        try {
            (void)loop.generate(Prompt{.ids = make_prompt(32, 10)}, 4, Sampling{}, {}, sink);
        } catch (const DeviceError& e) {
            caught_device_error = e.is_fatal() && e.code() == 700;
        }
        SEPPIA_TEST_CHECK(caught_device_error);
        SEPPIA_TEST_CHECK(drain_threw.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(!loop.is_healthy());

        bool subsequent_failed_closed = false;
        try {
            (void)loop.generate(Prompt{.ids = make_prompt(16, 20)}, 2, Sampling{}, {}, sink);
        } catch (const std::exception&) {
            subsequent_failed_closed = true;
        }
        SEPPIA_TEST_CHECK(subsequent_failed_closed);
        SEPPIA_TEST_CHECK(!loop.is_healthy());
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 64,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 1};
        FakeBatchRuntime runtime(spec, 1024);
        runtime.init_batch_pool({2, 64, 64, 1, 0});
        SlabAndDiskStore store(4096, nullptr);
        const std::vector<int32_t> p_a = make_prompt(64, 500);
        const std::vector<std::byte> blob(4u * 64u, std::byte{0x33});
        tier::Entry entry{};
        entry.tokens = p_a;
        entry.tenant_ns = 0;
        SEPPIA_TEST_CHECK(store.park_bytes(entry, blob).has_value());

        std::atomic<uint8_t> cancel_flag{0};
        std::atomic<bool> saw_cancel{false};
        engine::LoopHostOps ops{};
        ops.restore_pages = [&](uint64_t, std::span<const int32_t>,
                                std::optional<models::SlotRef>, CancelToken cancel) -> bool {
            cancel_flag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                              std::memory_order_release);
            saw_cancel.store(cancel.is_requested(), std::memory_order_release);
            return false;
        };
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

        auto query = p_a;
        query.push_back(99);
        const GenerateStats st = loop.generate(Prompt{.ids = query}, 4, Sampling{}, {}, sink,
                                               CancelToken{&cancel_flag});
        SEPPIA_TEST_CHECK(saw_cancel.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
        SEPPIA_TEST_EQ(st.reused_tokens, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_slots, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().active_pages, 0);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 128,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec, 1024);
        runtime.init_batch_pool({4, 128, 128, 0, 0});
        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 256;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);
        SEPPIA_TEST_EQ(loop.max_active_slots(), 4);
        SEPPIA_TEST_CHECK(loop.set_max_active_slots(2));
        SEPPIA_TEST_EQ(loop.max_active_slots(), 2);
        SEPPIA_TEST_CHECK(!loop.set_max_active_slots(99));
        SEPPIA_TEST_EQ(loop.max_active_slots(), 2);
        SEPPIA_TEST_CHECK(!loop.set_max_active_slots(0));
        SEPPIA_TEST_EQ(loop.max_active_slots(), 2);
        SEPPIA_TEST_CHECK(loop.set_max_active_slots(4));
        SEPPIA_TEST_EQ(loop.max_active_slots(), 4);
        SEPPIA_TEST_CHECK(loop.set_max_active_slots(1));
        SEPPIA_TEST_EQ(loop.max_active_slots(), 1);
        const GenerateStats st =
            loop.generate(Prompt{.ids = make_prompt(16, 42)}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(st.generated_tokens, 2);
        loop.kv_pool().verify_invariants();
    }
}

class DormantActivatingConstraint final : public TokenConstraint {
  public:
    explicit DormantActivatingConstraint(int activate_after_accepts, int32_t allowed_tok)
        : activate_after_(activate_after_accepts), allowed_tok_(allowed_tok) {}

    void set_pending_forced(std::vector<int32_t> forced) { pending_forced_ = std::move(forced); }
    bool is_active() const noexcept override { return seen_ >= activate_after_; }
    bool may_activate_within(int steps) const noexcept override {
        return !is_active() && (seen_ + steps >= activate_after_);
    }
    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        return pending_forced_;
    }
    bool fill_bitmask(uint32_t* words, int n_words) override {
        if (!is_active()) return false;
        std::fill_n(words, n_words, 0u);
        const int w = allowed_tok_ / 32;
        if (w >= 0 && w < n_words) words[w] |= (uint32_t{1} << (allowed_tok_ & 31));
        return true;
    }
    bool try_accept(int32_t token_id) override {
        if (is_active() && token_id != allowed_tok_) return false;
        ++seen_;
        return true;
    }
    void accept(int32_t) override {
        ++seen_;
        if (!pending_forced_.empty()) pending_forced_.erase(pending_forced_.begin());
    }
    int checkpoint() const override { return seen_; }
    void rollback_to(int mark) override { seen_ = mark; }
    void commit() override {}

  private:
    int activate_after_ = 0;
    int32_t allowed_tok_ = 7;
    int seen_ = 0;
    std::vector<int32_t> pending_forced_;
};

void test_r6b_round_h_and_wants_logprobs_ssot() {
    Sampling s{};
    SEPPIA_TEST_CHECK(!models::wants_logprobs(s));
    s.logprobs = true;
    SEPPIA_TEST_CHECK(models::wants_logprobs(s));
    s.logprobs = false;
    s.logprobs_top_k = 5;
    SEPPIA_TEST_CHECK(!models::wants_logprobs(s));

    models::SlotSampling ss{};
    SEPPIA_TEST_CHECK(!models::wants_logprobs(ss));
    ss.want_logprobs = true;
    SEPPIA_TEST_CHECK(models::wants_logprobs(ss));
    ss.want_logprobs = false;
    ss.logprobs_top_k = 3;
    SEPPIA_TEST_CHECK(models::wants_logprobs(ss));

    DormantActivatingConstraint c(2, 42);
    c.set_pending_forced({99});
    const models::SoloConstraintGate g_forced =
        models::eval_solo_constraint_gate(&c, 32, 8, 15, 16);
    SEPPIA_TEST_CHECK(g_forced.has_pending_forced);
    SEPPIA_TEST_CHECK(!g_forced.allow_mega);
    SEPPIA_TEST_CHECK(!g_forced.allow_wide);
    SEPPIA_TEST_CHECK(!g_forced.allow_cascade);

    c.set_pending_forced({});
    const models::SoloConstraintGate g_dormant =
        models::eval_solo_constraint_gate(&c, 32, 8, 15, 16);
    SEPPIA_TEST_CHECK(g_dormant.may_activate_mega);
    SEPPIA_TEST_CHECK(!g_dormant.allow_mega);

    const models::SoloConstraintGate g_clear =
        models::eval_solo_constraint_gate(nullptr, 32, 8, 15, 16);
    const models::TreeHwConfig hw{
        .base_hw_ready = true,
        .has_modifiers = false,
        .has_forced = false,
        .min_tree_nodes = 8,
    };
    SEPPIA_TEST_CHECK(models::eval_tree_hw_ready(hw, g_clear, 64));
    SEPPIA_TEST_CHECK(!models::eval_tree_hw_ready(hw, g_dormant, 64));
    models::TreeHwConfig hw_mod = hw;
    hw_mod.has_modifiers = true;
    SEPPIA_TEST_CHECK(!models::eval_tree_hw_ready(hw_mod, g_clear, 64));

    const std::array<int32_t, 3> cand{10, 11, 12};
    const auto res = models::commit_spec_round_tokens(cand, 32, {}, &c, false);
    SEPPIA_TEST_EQ(res.round_tokens, 2);
    SEPPIA_TEST_EQ(res.emit_tokens, 2);
    SEPPIA_TEST_CHECK(res.constraint_truncated);
    SEPPIA_TEST_CHECK(!res.hit_stop);

    DormantActivatingConstraint cf(0, 42);
    cf.set_pending_forced({91, 92, 93});
    const auto pf = models::take_pending_forced_tokens(&cf, 50, 10, 10, {});
    SEPPIA_TEST_EQ(pf.emitted.size(), std::size_t{3});
    SEPPIA_TEST_EQ(pf.emitted[0], 91);
    SEPPIA_TEST_EQ(pf.emitted[1], 92);
    SEPPIA_TEST_EQ(pf.emitted[2], 93);
    SEPPIA_TEST_EQ(pf.feed.size(), std::size_t{3});
    SEPPIA_TEST_EQ(pf.feed[0], 50);
    SEPPIA_TEST_EQ(pf.feed[1], 91);
    SEPPIA_TEST_EQ(pf.feed[2], 92);
    SEPPIA_TEST_CHECK(cf.pending_forced_tokens().empty());
}

void test_r6b_forced_tokens_and_warm_prefix_and_handoff_modifiers() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 4;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime rt(spec, 512);
    rt.init_batch_pool({4, 256, 256, 4, 32});
    FakeMultiSlotDrafter dr;
    rt.bind_drafter(&dr);

    std::atomic<int> max_forced_draft_seen{0};
    rt.on_step_batch = [&](const models::BatchRequest& req) {
        for (int b = 0; b < req.active_slots; ++b) {
            if (req.sampling[static_cast<std::size_t>(b)].forced_token_id >= 0) {
                max_forced_draft_seen = std::max(
                    max_forced_draft_seen.load(),
                    req.slots[static_cast<std::size_t>(b)].draft_tokens);
            }
        }
    };

    const engine::LoopConfig lcfg{.prefill_chunk_tokens = 256};
    engine::Loop loop(rt, &dr, nullptr, lcfg);

    {
        std::vector<int32_t> prompt_a(32, 5);
        std::vector<int32_t> prompt_b(32, 6);
        std::vector<int32_t> forced = {101, 102, 103, 104};
        Sampling samp_a{};
        samp_a.temperature = 0.0f;
        samp_a.forced = forced;
        std::vector<int32_t> got_a;
        GenerateStats st_a{};
        GenerateStats st_b{};
        std::thread ta([&] {
            st_a = loop.generate(
                Prompt{.ids = prompt_a}, 4, samp_a, {},
                [&](std::span<const int32_t> toks) {
                    got_a.insert(got_a.end(), toks.begin(), toks.end());
                    return true;
                });
        });
        std::thread tb([&] {
            st_b = loop.generate(
                Prompt{.ids = prompt_b}, 4, Sampling{}, {},
                [](std::span<const int32_t>) { return true; });
        });
        ta.join();
        tb.join();
        SEPPIA_TEST_EQ(st_a.generated_tokens, 4);
        SEPPIA_TEST_EQ(st_b.generated_tokens, 4);
        SEPPIA_TEST_CHECK(got_a == forced);
        SEPPIA_TEST_EQ(max_forced_draft_seen.load(), 0);
    }

    {
        FakeBatchRuntime rt2(spec, 512);
        rt2.init_batch_pool({4, 256, 256, 4, 32});
        FakeMultiSlotDrafter dr2;
        rt2.bind_drafter(&dr2);
        std::atomic<int> modifier_resyncs{0};
        std::size_t last_resync_history = 0;
        int32_t last_resync_tail = -1;
        rt2.on_set_slot_modifiers = [&](int32_t, const Sampling& samp,
                                        std::span<const int32_t> hist) {
            if (samp.repeat_penalty > 1.0f && !hist.empty()) {
                ++modifier_resyncs;
                last_resync_history = hist.size();
                last_resync_tail = hist.back();
            }
        };
        engine::Loop loop2(rt2, &dr2, nullptr, lcfg);

        std::mutex mu;
        std::condition_variable cv;
        bool in_solo = false;
        bool warm_started = false;
        bool hook_requested_handoff = false;
        rt2.on_run_spec_decode = [&](const float*, int start_pos, int, const Sampling&,
                                     std::span<const int32_t>, draft::Drafter&,
                                     const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                     CancelToken, std::span<const int32_t>,
                                     const models::SpecRoundHook* hook) {
            const int32_t tok = 77;
            (void)on_tokens(std::span<const int32_t>(&tok, 1));
            {
                std::lock_guard lk(mu);
                in_solo = true;
            }
            cv.notify_all();
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return warm_started; });
            }
            if (hook != nullptr && hook->after_round) {
                if (!hook->after_round(start_pos + 1, {&tok, 1})) {
                    hook_requested_handoff = true;
                } else {
                    for (int tries = 0; tries < 500000; ++tries) {
                        if (!hook->after_round(start_pos + 1, {})) {
                            hook_requested_handoff = true;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
            }
            models::SpecStats ss{};
            ss.generated_tokens = 1;
            ss.rounds = 1;
            ss.finish = FinishReason::cancelled;
            return ss;
        };

        std::vector<int32_t> prompt(32, 9);
        Sampling samp{};
        samp.temperature = 0.0f;
        samp.repeat_penalty = 1.15f;
        samp.repeat_last_n = -1;
        std::vector<int32_t> got;

        std::thread submitter([&] {
            (void)loop2.generate(
                Prompt{.ids = prompt}, 3, samp, {},
                [&](std::span<const int32_t> toks) {
                    got.insert(got.end(), toks.begin(), toks.end());
                    return true;
                });
        });
        {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return in_solo; });
        }
        std::vector<int32_t> warm_prompt(32, 12);
        std::thread warmer([&] {
            {
                std::lock_guard lk(mu);
                warm_started = true;
            }
            cv.notify_all();
            (void)loop2.warm_prefix(warm_prompt);
        });
        submitter.join();
        warmer.join();

        SEPPIA_TEST_CHECK(hook_requested_handoff);
        SEPPIA_TEST_EQ(got.size(), std::size_t{3});
        SEPPIA_TEST_CHECK(modifier_resyncs.load() >= 1);
        SEPPIA_TEST_EQ(last_resync_history, std::size_t{33});
        SEPPIA_TEST_EQ(last_resync_tail, 77);
    }
}

void test_r6b_bonus_token_resample_no_reprefill_and_resync_unwind() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 2048;
    spec.mapped_kv_pages = 2048;
    spec.checkpoint_slots = 4;
    spec.max_neural_spec_slots = 4;
    spec.max_suffix_spec_slots = 4;
    spec.max_spec_verify_rows = 32;

    FakeBatchRuntime rt(spec, 4608);
    rt.supports_logprobs_override = true;
    rt.init_batch_pool({4, 2048, 2048, 4, 32});
    FakeMultiSlotDrafter dr;
    rt.bind_drafter(&dr);

    const engine::LoopConfig lcfg{.prefill_chunk_tokens = 2048};
    engine::Loop loop(rt, &dr, nullptr, lcfg);

    {
        std::atomic<int> prefill_start_zero{0};
        rt.on_prefill = [&](const models::PrefillRequest& req) {
            if (req.start_pos == 0) prefill_start_zero.fetch_add(1, std::memory_order_acq_rel);
        };
        std::atomic<int> submitted{0};
        std::array<std::thread, 4> threads;
        std::array<GenerateStats, 4> stats{};
        std::array<std::vector<int32_t>, 4> outs{};
        for (int i = 0; i < 4; ++i) {
            threads[static_cast<std::size_t>(i)] = std::thread([&, i] {
                std::vector<int32_t> prompt(1024, 20 + i);
                Sampling samp{};
                samp.temperature = 0.0f;
                samp.constraint = std::make_shared<DormantActivatingConstraint>(1, 77);
                submitted.fetch_add(1, std::memory_order_acq_rel);
                while (submitted.load(std::memory_order_acquire) < 4) std::this_thread::yield();
                stats[static_cast<std::size_t>(i)] = loop.generate(
                    Prompt{.ids = prompt}, 4, samp, {},
                    [&, i](std::span<const int32_t> toks) {
                        outs[static_cast<std::size_t>(i)].insert(
                            outs[static_cast<std::size_t>(i)].end(), toks.begin(), toks.end());
                        return true;
                    });
            });
        }
        for (auto& t : threads) t.join();
        rt.on_prefill = nullptr;
        for (int i = 0; i < 4; ++i) {
            SEPPIA_TEST_EQ(stats[static_cast<std::size_t>(i)].generated_tokens, 4);
            SEPPIA_TEST_EQ(outs[static_cast<std::size_t>(i)].size(), std::size_t{4});
            SEPPIA_TEST_EQ(outs[static_cast<std::size_t>(i)][1], 77);
            SEPPIA_TEST_EQ(outs[static_cast<std::size_t>(i)][2], 77);
            SEPPIA_TEST_EQ(outs[static_cast<std::size_t>(i)][3], 77);
        }
        SEPPIA_TEST_EQ(prefill_start_zero.load(), 4);
    }

    {
        std::atomic<bool> saw_double_modifiers{false};
        rt.on_sample_logits_row = [&](int32_t, int, const models::SlotSampling& s,
                                      const uint32_t*, int) {
            if (s.has_modifiers) saw_double_modifiers.store(true, std::memory_order_release);
            return models::SlotSampleResult{77, models::SlotError::none, std::nullopt};
        };
        std::atomic<int> ready{0};
        std::vector<int32_t> out_c;
        std::vector<TokenLogprob> lps_b;
        GenerateStats st_c{};
        GenerateStats st_b{};
        std::thread tc([&] {
            std::vector<int32_t> prompt(64, 31);
            Sampling samp{};
            samp.temperature = 0.0f;
            samp.repeat_penalty = 1.15f;
            samp.constraint = std::make_shared<DormantActivatingConstraint>(1, 77);
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
            st_c = loop.generate(
                Prompt{.ids = prompt}, 4, samp, {},
                [&](std::span<const int32_t> toks) {
                    out_c.insert(out_c.end(), toks.begin(), toks.end());
                    return true;
                });
        });
        std::thread tb([&] {
            std::vector<int32_t> prompt(64, 32);
            Sampling samp{};
            samp.temperature = 0.0f;
            samp.logprobs = true;
            samp.logprobs_top_k = 2;
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
            st_b = loop.generate(
                Prompt{.ids = prompt}, 4, samp, {},
                [](std::span<const int32_t>) { return true; }, {}, 0,
                [&](std::span<const TokenLogprob> lps) {
                    lps_b.insert(lps_b.end(), lps.begin(), lps.end());
                });
        });
        tc.join();
        tb.join();
        rt.on_sample_logits_row = nullptr;
        SEPPIA_TEST_CHECK(!saw_double_modifiers.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(st_c.generated_tokens, 4);
        SEPPIA_TEST_EQ(st_b.generated_tokens, 4);
        SEPPIA_TEST_EQ(lps_b.size(), std::size_t{4});
    }

    {
        bool fail_once = true;
        rt.on_step_batch = [&](const models::BatchRequest&) {
            if (fail_once) {
                fail_once = false;
                throw std::runtime_error("injected mid-step error for recover()");
            }
        };
        std::vector<int32_t> p_bad(32, 3);
        bool caught = false;
        try {
            (void)loop.generate(
                Prompt{.ids = p_bad}, 2, Sampling{}, {},
                [](std::span<const int32_t>) { return true; });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        SEPPIA_TEST_CHECK(caught);
        SEPPIA_TEST_CHECK(rt.recover_calls.load() >= 1);

        rt.on_step_batch = nullptr;
        std::vector<int32_t> p_ok(32, 4);
        const GenerateStats st = loop.generate(
            Prompt{.ids = p_ok}, 2, Sampling{}, {},
            [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.generated_tokens, 2);
    }
}

class RejectFirstDraftConstraint final : public TokenConstraint {
  public:
    bool is_active() const noexcept override { return true; }
    bool fill_bitmask(uint32_t*, int) override { return false; }
    bool try_accept(int32_t) override {
        if (committed_count == 3 && !rejected_once) {
            rejected_once = true;
            return false;
        }
        ++pending_count;
        return true;
    }
    void accept(int32_t) override { ++pending_count; }
    int checkpoint() const override { return pending_count; }
    void rollback_to(int mark) override { pending_count = mark; }
    void commit() override { committed_count = pending_count; }

    int pending_count = 0;
    int committed_count = 0;
    bool rejected_once = false;
};

void test_loop_cache_prompt_false_invariants_and_boundaries() {
    const auto sink = [](std::span<const int32_t>) { return true; };

    {
        test::TempDir tmp("cache_prompt_max_slots_1");
        tier::Fingerprint fp{};
        fp.model_hash = 0x12345678ULL;
        fp.kv_format = kv::Format::fp8;
        auto disk = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SlabAndDiskStore store(std::size_t{4} << 20, std::move(disk));
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 1,
                                     .recommended_max_slots = 1,
                                     .max_kv_pages = 64,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({1, 64, 64, 0, 0});
        std::vector<int> recorded_starts;
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            recorded_starts.push_back(req.start_pos);
        };
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x3C});
            const auto id = store.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return store.restore_bytes(id, blob);
        };
        const engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                                     .min_park_tokens = 64,
                                     .cache_isolation = tier::CacheIsolation::global};
        engine::Loop loop(runtime, nullptr, &store, cfg, ops);

        std::vector<int32_t> p1(128);
        for (int i = 0; i < 128; ++i) p1[static_cast<std::size_t>(i)] = 1000 + i;
        const GenerateStats s1 =
            loop.generate(Prompt{.ids = p1, .cache_prompt = true}, 4, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s1.reused_tokens, 0);

        std::vector<int32_t> p2 = p1;
        p2.push_back(9991);
        p2.push_back(9992);
        recorded_starts.clear();
        const GenerateStats s2 =
            loop.generate(Prompt{.ids = p2, .cache_prompt = false}, 4, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s2.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s2.reused_tokens, 0);
        SEPPIA_TEST_CHECK(s2.reuse == ReuseMode::none);
        SEPPIA_TEST_CHECK(!recorded_starts.empty() && recorded_starts.front() == 0);

        const GenerateStats s3 =
            loop.generate(Prompt{.ids = p2, .cache_prompt = true}, 4, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s3.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(s3.reused_tokens >= 128);
        SEPPIA_TEST_CHECK(s3.reuse != ReuseMode::none);
        loop.kv_pool().verify_invariants();
    }

    {
        test::TempDir tmp("cache_prompt_no_write_5sites");
        tier::Fingerprint fp{};
        fp.model_hash = 0x12345678ULL;
        fp.kv_format = kv::Format::fp8;
        auto disk = tier::disk::open(tmp.path(), std::size_t{4} << 20, fp);
        SlabAndDiskStore store(std::size_t{4} << 20, std::move(disk));
        const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 128,
                                     .mapped_kv_pages = 128,
                                     .checkpoint_slots = 2,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 16};
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 128, 128, 2, 16});
        OverlapTestDrafter drafter(4, 4, 4);
        runtime.bind_drafter(&drafter);
        std::atomic<int> park_calls{0};
        std::atomic<int> snap_calls{0};
        engine::LoopHostOps ops{};
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                          std::optional<models::SlotRef>,
                                          std::vector<std::byte>& out) {
            ++snap_calls;
            out.assign(pids.size() * 64u, std::byte{0x42});
            return !out.empty();
        };
        ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            ++park_calls;
            std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x42});
            const auto id = store.park_bytes(entry, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * 64u);
            return store.restore_bytes(id, blob);
        };
        const engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                     .min_park_tokens = 64,
                                     .cache_isolation = tier::CacheIsolation::global};
        engine::Loop loop(runtime, &drafter, &store, cfg, ops);

        std::vector<int32_t> p_solo(256);
        for (int i = 0; i < 256; ++i) p_solo[static_cast<std::size_t>(i)] = 3000 + i;
        Prompt solo_prompt{.ids = p_solo,
                           .checkpoint_splits = {64, 128, 192, 0},
                           .checkpoint_split_count = 3,
                           .cache_prompt = false};
        const GenerateStats s_solo = loop.generate(solo_prompt, 8, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(s_solo.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s_solo.reused_tokens, 0);
        SEPPIA_TEST_EQ(s_solo.cache_created_tokens, 0);
        SEPPIA_TEST_CHECK(runtime.solo_spec_calls > 0);

        runtime.allow_solo_logits_override = false;
        std::vector<int32_t> p_b1(160), p_b2(160);
        for (int i = 0; i < 160; ++i) {
            p_b1[static_cast<std::size_t>(i)] = 4000 + i;
            p_b2[static_cast<std::size_t>(i)] = 5000 + i;
        }
        auto f1 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = p_b1,
                                        .checkpoint_splits = {64, 128, 0, 0},
                                        .checkpoint_split_count = 2,
                                        .cache_prompt = false},
                                 8, Sampling{}, {}, sink);
        });
        auto f2 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = p_b2,
                                        .checkpoint_splits = {64, 128, 0, 0},
                                        .checkpoint_split_count = 2,
                                        .cache_prompt = false},
                                 8, Sampling{}, {}, sink);
        });
        const GenerateStats sb1 = f1.get();
        const GenerateStats sb2 = f2.get();
        SEPPIA_TEST_EQ(sb1.finish, FinishReason::length);
        SEPPIA_TEST_EQ(sb2.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(runtime.batch_steps > 0);

        loop.clear_caches(tier::TierMask::none);
        const KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks.radix_nodes, 1);
        SEPPIA_TEST_EQ(ks.cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(ks.checkpoint_slots_used, 0);
        SEPPIA_TEST_EQ(ks.free_pages, ks.mapped_pages);
        SEPPIA_TEST_EQ(park_calls.load(), 0);
        SEPPIA_TEST_EQ(snap_calls.load(), 0);
        SEPPIA_TEST_CHECK(store.list_entries().empty());
        SEPPIA_TEST_EQ(runtime.copy_slot_calls, 0);

        const GenerateStats probe =
            loop.generate(Prompt{.ids = p_solo, .cache_prompt = true}, 2, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(probe.reused_tokens, 0);
        SEPPIA_TEST_CHECK(probe.reuse == ReuseMode::none);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 4,
                                     .recommended_max_slots = 4,
                                     .max_kv_pages = 64,
                                     .mapped_kv_pages = 64,
                                     .checkpoint_slots = 0,
                                     .max_neural_spec_slots = 4,
                                     .max_suffix_spec_slots = 4,
                                     .max_spec_verify_rows = 16};
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({4, 64, 64, 0, 16});
        runtime.allow_solo_logits_override = false;
        OverlapTestDrafter drafter(4, 4, 4);
        runtime.bind_drafter(&drafter);
        std::vector<int> prefill_starts;
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            prefill_starts.push_back(req.start_pos);
        };
        const engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                     .min_park_tokens = 64,
                                     .cache_isolation = tier::CacheIsolation::global};
        engine::Loop loop(runtime, &drafter, nullptr, cfg);

        std::vector<int32_t> shared(80);
        for (int i = 0; i < 80; ++i) shared[static_cast<std::size_t>(i)] = 7000 + i;
        (void)loop.generate(Prompt{.ids = shared, .cache_prompt = true}, 2, Sampling{}, {}, sink);
        const int nodes_before = loop.kv_pool().stats().radix_nodes;

        prefill_starts.clear();
        auto constraint = std::make_shared<RejectFirstDraftConstraint>();
        Sampling samp{};
        samp.constraint = constraint;
        std::vector<int32_t> extended = shared;
        extended.push_back(7777);
        const GenerateStats s_resync = loop.generate(
            Prompt{.ids = extended, .cache_prompt = false}, 6, samp, {}, sink);
        SEPPIA_TEST_EQ(s_resync.finish, FinishReason::length);
        SEPPIA_TEST_EQ(s_resync.reused_tokens, 0);
        SEPPIA_TEST_CHECK(constraint->rejected_once);
        SEPPIA_TEST_CHECK(prefill_starts.size() >= 2);
        for (int sp : prefill_starts) SEPPIA_TEST_EQ(sp, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().radix_nodes, nodes_before);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 24,
                                     .mapped_kv_pages = 24,
                                     .checkpoint_slots = 0};
        std::vector<int32_t> p_a(32), p_b(32);
        for (int i = 0; i < 32; ++i) {
            p_a[static_cast<std::size_t>(i)] = 110 + i;
            p_b[static_cast<std::size_t>(i)] = 210 + i;
        }
        std::vector<int32_t> solo_b_tokens;
        {
            FakeBatchRuntime rt_solo(spec);
            rt_solo.init_batch_pool({2, 24, 24, 0, 0});
            engine::Loop loop_solo(rt_solo, nullptr, nullptr, {.prefill_chunk_tokens = 64});
            (void)loop_solo.generate(
                Prompt{.ids = p_b, .cache_prompt = false}, 224, Sampling{}, {},
                [&](std::span<const int32_t> toks) {
                    solo_b_tokens.insert(solo_b_tokens.end(), toks.begin(), toks.end());
                    return true;
                });
        }

        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({2, 24, 24, 0, 0});
        runtime.prefill_delay_ms = 15;
        engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 64});
        std::vector<int32_t> conc_b_tokens;
        std::mutex tok_mu;
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        int arrived = 0;
        auto wait_both = [&] {
            std::unique_lock lk(gate_mu);
            if (++arrived >= 2) {
                gate_cv.notify_all();
                return;
            }
            gate_cv.wait(lk, [&] { return arrived >= 2; });
        };
        auto fa = std::async(std::launch::async, [&] {
            wait_both();
            return loop.generate(Prompt{.ids = p_a, .cache_prompt = false}, 224, Sampling{}, {},
                                 sink);
        });
        auto fb = std::async(std::launch::async, [&] {
            wait_both();
            return loop.generate(
                Prompt{.ids = p_b, .cache_prompt = false}, 224, Sampling{}, {},
                [&](std::span<const int32_t> toks) {
                    std::lock_guard lk(tok_mu);
                    conc_b_tokens.insert(conc_b_tokens.end(), toks.begin(), toks.end());
                    return true;
                });
        });
        const GenerateStats sa = fa.get();
        const GenerateStats sb = fb.get();
        SEPPIA_TEST_EQ(sa.finish, FinishReason::length);
        SEPPIA_TEST_EQ(sb.finish, FinishReason::length);
        SEPPIA_TEST_CHECK(loop.stats().preemptions >= 1);
        SEPPIA_TEST_CHECK(conc_b_tokens == solo_b_tokens);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().radix_nodes, 1);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(loop.kv_pool().stats().free_pages, loop.kv_pool().stats().mapped_pages);
        loop.kv_pool().verify_invariants();
    }

    {
        const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                     .page_tokens = 16,
                                     .min_prefix_align_tokens = 16,
                                     .max_slots = 2,
                                     .recommended_max_slots = 2,
                                     .max_kv_pages = 32,
                                     .mapped_kv_pages = 32,
                                     .checkpoint_slots = 0};
        FakeBatchRuntime runtime(spec);
        runtime.init_batch_pool({2, 32, 32, 0, 0});
        std::atomic<uint8_t> prefill_cancel{0};
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            if (req.start_pos == 0 && !req.tokens.empty() && req.tokens[0] == 9100) {
                prefill_cancel.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                     std::memory_order_release);
            }
        };
        engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 32});

        std::vector<int32_t> p_cancel(96);
        for (int i = 0; i < 96; ++i) p_cancel[static_cast<std::size_t>(i)] = 9100 + i;
        const GenerateStats sc1 = loop.generate(
            Prompt{.ids = p_cancel, .cache_prompt = false}, 8, Sampling{}, {}, sink,
            CancelToken{&prefill_cancel});
        SEPPIA_TEST_EQ(sc1.finish, FinishReason::cancelled);

        std::atomic<uint8_t> decode_cancel{0};
        std::vector<int32_t> p_dc(48);
        for (int i = 0; i < 48; ++i) p_dc[static_cast<std::size_t>(i)] = 9200 + i;
        const GenerateStats sc2 = loop.generate(
            Prompt{.ids = p_dc, .cache_prompt = false}, 16, Sampling{}, {},
            [&](std::span<const int32_t>) {
                decode_cancel.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                    std::memory_order_release);
                return false;
            },
            CancelToken{&decode_cancel});
        SEPPIA_TEST_EQ(sc2.finish, FinishReason::cancelled);

        runtime.poison_tag = 9300;
        runtime.poison_at_pos = 48;
        std::vector<int32_t> p_err(48);
        for (int i = 0; i < 48; ++i) p_err[static_cast<std::size_t>(i)] = 9300 + i;
        bool saw_error = false;
        try {
            (void)loop.generate(Prompt{.ids = p_err, .cache_prompt = false}, 8, Sampling{}, {},
                                sink);
        } catch (const std::runtime_error&) {
            saw_error = true;
        }
        SEPPIA_TEST_CHECK(saw_error);
        const KvPoolStats ks = loop.kv_pool().stats();
        SEPPIA_TEST_EQ(ks.radix_nodes, 1);
        SEPPIA_TEST_EQ(ks.cached_unpinned_pages, 0);
        SEPPIA_TEST_EQ(ks.free_pages, ks.mapped_pages);
        loop.kv_pool().verify_invariants();
    }
}

void test_loop_cache_prompt_mixed_12thread_tsan() {
    test::TempDir tmp("cache_prompt_12t_tsan");
    tier::Fingerprint fp{};
    fp.model_hash = 0x12345678ULL;
    fp.kv_format = kv::Format::fp8;
    auto disk = tier::disk::open(tmp.path(), std::size_t{8} << 20, fp);
    SlabAndDiskStore store(std::size_t{4} << 20, std::move(disk));
    const models::BatchSpec spec{.branch_mode = models::BranchMode::any_page,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 4,
                                 .recommended_max_slots = 4,
                                 .max_kv_pages = 128,
                                 .mapped_kv_pages = 128,
                                 .checkpoint_slots = 0};
    FakeBatchRuntime runtime(spec);
    runtime.init_batch_pool({4, 128, 128, 0, 0});
    engine::LoopHostOps ops{};
    ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                      std::optional<models::SlotRef>,
                                      std::vector<std::byte>& out) {
        out.assign(pids.size() * 64u, std::byte{0x77});
        return !out.empty();
    };
    ops.park_pages = [&](const tier::Entry& entry, std::span<const int32_t> pids,
                         std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
        std::vector<std::byte> blob(pids.size() * 64u, std::byte{0x77});
        const auto id = store.park_bytes(entry, blob, prot);
        if (!id.has_value()) return false;
        out_id = *id;
        return true;
    };
    ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                            std::optional<models::SlotRef>, CancelToken) {
        std::vector<std::byte> blob(pids.size() * 64u);
        return store.restore_bytes(id, blob);
    };
    const engine::LoopConfig cfg{.prefill_chunk_tokens = 128,
                                 .min_park_tokens = 64,
                                 .cache_isolation = tier::CacheIsolation::global};
    engine::Loop loop(runtime, nullptr, &store, cfg, ops);

    std::vector<int32_t> shared_prefix(80);
    for (int i = 0; i < 80; ++i) shared_prefix[static_cast<std::size_t>(i)] = 20000 + i;
    (void)loop.generate(Prompt{.ids = shared_prefix, .cache_prompt = true}, 4, Sampling{}, {},
                        [](std::span<const int32_t>) { return true; });

    constexpr int k_threads = 12;
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    int arrived = 0;
    auto wait_start = [&] {
        std::unique_lock lk(gate_mu);
        if (++arrived >= k_threads) {
            gate_cv.notify_all();
            return;
        }
        gate_cv.wait(lk, [&] { return arrived >= k_threads; });
    };

    std::vector<std::vector<int32_t>> private_prompts(k_threads / 2);
    for (int i = 0; i < k_threads / 2; ++i) {
        private_prompts[static_cast<std::size_t>(i)].resize(96);
        for (int k = 0; k < 96; ++k) {
            private_prompts[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] =
                50000 + i * 1000 + k;
        }
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                wait_start();
                const bool cache = (t % 2) == 0;
                for (int iter = 0; iter < 4; ++iter) {
                    std::vector<int32_t> ids;
                    if (cache) {
                        ids = shared_prefix;
                        ids.push_back(30000 + t * 16 + iter);
                    } else if ((iter % 2) == 0) {
                        ids = shared_prefix;
                        ids.push_back(40000 + t * 16 + iter);
                    } else {
                        ids = private_prompts[static_cast<std::size_t>(t / 2)];
                        ids.push_back(60000 + iter);
                    }
                    const GenerateStats st = loop.generate(
                        Prompt{.ids = ids, .cache_prompt = cache}, 4, Sampling{}, {},
                        [](std::span<const int32_t>) { return true; });
                    if (st.finish != FinishReason::length) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!cache && (st.reused_tokens != 0 || st.reuse != ReuseMode::none)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : workers) th.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);

    for (const auto& priv : private_prompts) {
        std::vector<int32_t> probe = priv;
        probe.push_back(69999);
        const GenerateStats st = loop.generate(Prompt{.ids = probe, .cache_prompt = true}, 2,
                                               Sampling{}, {},
                                               [](std::span<const int32_t>) { return true; });
        SEPPIA_TEST_EQ(st.reused_tokens, 0);
        SEPPIA_TEST_CHECK(st.reuse == ReuseMode::none);
    }
    loop.kv_pool().verify_invariants();
}


void test_spill_mode_prefill_budget_gating() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 2048;
    spec.mapped_kv_pages = 2048;
    spec.checkpoint_slots = 0;

    std::vector<int32_t> prompt(12000);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>(100 + (i % 4093u));
    }

    auto run_mode = [&](SpillMode mode) {
        FakeBatchRuntime runtime(spec, 32768);
        runtime.init_batch_pool({2, 2048, 2048, 0, 0});
        SpillStats st{};
        st.is_active = true;
        st.mode = mode;
        runtime.spill_stats_override = st;

        engine::LoopConfig cfg{};
        cfg.prefill_chunk_tokens = 2048;
        engine::Loop loop(runtime, nullptr, nullptr, cfg);

        std::vector<int> chunk_sizes;
        runtime.on_prefill = [&](const models::PrefillRequest& req) {
            chunk_sizes.push_back(static_cast<int>(req.tokens.size()));
        };
        (void)loop.generate(Prompt{prompt, {}}, 1, Sampling{}, {}, {});
        runtime.on_prefill = nullptr;
        return chunk_sizes;
    };

    const std::vector<int> gpu_chunks = run_mode(SpillMode::gpu);
    SEPPIA_TEST_CHECK(gpu_chunks.size() >= std::size_t{6});
    for (int c : gpu_chunks) {
        SEPPIA_TEST_CHECK(c <= 2048);
    }

    const std::vector<int> hybrid_chunks = run_mode(SpillMode::hybrid);
    SEPPIA_TEST_EQ(hybrid_chunks.size(), std::size_t{1});
    SEPPIA_TEST_EQ(hybrid_chunks[0], static_cast<int>(prompt.size()));
}

void test_loop_seal_elastic_vmm_keeps_split_ckpts_of_running_request() {
    KvPoolConfig cfg{};
    cfg.branch_mode = models::BranchMode::checkpointed;
    cfg.kv_format = kv::Format::seal2;
    cfg.page_tokens = 16;
    cfg.min_prefix_align_tokens = 16;
    cfg.reserved_max_pages = 128;
    cfg.mapped_pages = 64;
    cfg.max_slots = 2;
    cfg.checkpoint_slots = 2;
    cfg.grow_step_pages = 16;

    KvPool pool(cfg);
    pool.grow_mapped(96);

    std::vector<int32_t> long_prompt(1280);
    for (std::size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = 300 + static_cast<int32_t>(i);
    }
    const KvMatchResult m0 = pool.match_prefix(long_prompt);
    const int32_t slot0 = pool.admit_slot(1, m0, 80);
    SEPPIA_TEST_CHECK(slot0 >= 0);
    (void)pool.seal_pages(slot0, long_prompt);

    std::vector<int32_t> split_prefix(long_prompt.begin(), long_prompt.begin() + 1024);
    const KvCheckpointResult c0 = pool.attach_checkpoint(slot0, split_prefix, {}, true, false);
    SEPPIA_TEST_CHECK(c0.checkpoint_slot >= 0);

    const KvPoolStats mid = pool.stats();
    SEPPIA_TEST_CHECK(!pool.needs_eviction_park(mid.free_pages + 1, false));
    const int evicted = pool.evict_cached_above(64);
    SEPPIA_TEST_EQ(evicted, 0);
    SEPPIA_TEST_EQ(pool.find_checkpoint_slot(split_prefix, {}, 0), c0.checkpoint_slot);
    pool.verify_invariants();

    pool.release_slot(slot0);
    pool.verify_invariants();
}

void test_loan_before_enqueue_race() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 4;
    spec.recommended_max_slots = 4;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 32;
    spec.checkpoint_slots = 1;

    FakeBatchRuntime runtime(spec, 4096);
    runtime.kv_format_override = kv::Format::int8;
    runtime.init_batch_pool({4, 256, 32, 1, 0});
    runtime.elastic_state_override = models::ElasticCacheState{
        .live_slots = 8,
        .max_slots = 64,
        .spill_lent_bytes = 16 * 1024,
        .partial = true,
        .layer_residency = {{0, 8, 64}},
    };

    std::atomic<int> in_flight_compute{0};
    std::atomic<int> vmm_during_compute{0};
    runtime.on_prefill = [&](const models::PrefillRequest&) {
        in_flight_compute.fetch_add(1, std::memory_order_acq_rel);
        in_flight_compute.fetch_sub(1, std::memory_order_acq_rel);
    };
    runtime.on_step_batch = [&](const models::BatchRequest&) {
        in_flight_compute.fetch_add(1, std::memory_order_acq_rel);
        in_flight_compute.fetch_sub(1, std::memory_order_acq_rel);
    };
    runtime.on_grow_kv = [&](int target_pages) {
        if (in_flight_compute.load(std::memory_order_acquire) != 0) {
            vmm_during_compute.fetch_add(1, std::memory_order_relaxed);
        }
        if (target_pages > 32) {
            runtime.elastic_state_override.live_slots = 8;
            runtime.elastic_state_override.spill_lent_bytes = 16 * 1024;
        }
    };
    runtime.on_shrink_kv = [&](int target_pages) {
        if (in_flight_compute.load(std::memory_order_acquire) != 0) {
            vmm_during_compute.fetch_add(1, std::memory_order_relaxed);
        }
        if (target_pages <= 32) {
            runtime.elastic_state_override.live_slots = 64;
            runtime.elastic_state_override.spill_lent_bytes = 0;
            runtime.elastic_state_override.partial = false;
        }
    };

    const engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                                 .min_park_tokens = 64,
                                 .idle_vmm_reclaim_ms = 0};
    engine::Loop loop(runtime, nullptr, nullptr, cfg);

    constexpr int k_threads = 8;
    std::barrier start_gate(k_threads);
    std::array<std::vector<int32_t>, k_threads> emitted{};
    std::array<FinishReason, k_threads> finishes{};
    std::array<std::exception_ptr, k_threads> errors{};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int idx = 0; idx < k_threads; ++idx) {
        workers.emplace_back([&, idx] {
            try {
                const int prompt_len = (idx % 2 == 0) ? 384 : 96;
                std::vector<int32_t> prompt(static_cast<std::size_t>(prompt_len), 50 + idx);
                start_gate.arrive_and_wait();
                const auto stats = loop.generate(
                    Prompt{.ids = prompt}, 12, Sampling{}, {},
                    [&, idx](std::span<const int32_t> chunk) {
                        auto& dst = emitted[static_cast<std::size_t>(idx)];
                        dst.insert(dst.end(), chunk.begin(), chunk.end());
                        return true;
                    });
                finishes[static_cast<std::size_t>(idx)] = stats.finish;
            } catch (...) {
                errors[static_cast<std::size_t>(idx)] = std::current_exception();
            }
        });
    }
    for (auto& worker : workers) worker.join();
    for (int idx = 0; idx < k_threads; ++idx) {
        if (errors[static_cast<std::size_t>(idx)]) {
            std::rethrow_exception(errors[static_cast<std::size_t>(idx)]);
        }
        SEPPIA_TEST_EQ(static_cast<int>(finishes[static_cast<std::size_t>(idx)]),
                       static_cast<int>(FinishReason::length));
        SEPPIA_TEST_EQ(emitted[static_cast<std::size_t>(idx)].size(), 12u);
        const int prompt_len = (idx % 2 == 0) ? 384 : 96;
        std::vector<int32_t> solo_prompt(static_cast<std::size_t>(prompt_len), 50 + idx);
        std::vector<int32_t> solo_out;
        (void)loop.generate(
            Prompt{.ids = solo_prompt}, 12, Sampling{}, {},
            [&](std::span<const int32_t> chunk) {
                solo_out.insert(solo_out.end(), chunk.begin(), chunk.end());
                return true;
            });
        SEPPIA_TEST_CHECK(emitted[static_cast<std::size_t>(idx)] == solo_out);
    }
    SEPPIA_TEST_EQ(vmm_during_compute.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_CHECK(runtime.grow_kv_pages_calls.load(std::memory_order_acquire) >= 1);
    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_EQ(loop.stats().moe_cache_live_slots, 64);
    loop.kv_pool().verify_invariants();
    loop.stop();
}

void test_issue568_idle_and_vision_reclaim_strict_proof() {
    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };
    auto trigger_reclaim = [](engine::Loop& loop, std::atomic<int64_t>& fake_ms,
                              std::mutex& mu, std::condition_variable& cv, int& park_count,
                              int target_parks) {
        loop.clear_caches(tier::TierMask::none);
        fake_ms.store(100, std::memory_order_release);
        loop.clear_caches(tier::TierMask::none);
        {
            std::unique_lock<std::mutex> lk(mu);
            const bool saw = cv.wait_for(lk, std::chrono::seconds(2),
                                         [&] { return park_count >= target_parks; });
            SEPPIA_TEST_CHECK(saw);
        }
        loop.clear_caches(tier::TierMask::none);
    };

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 4, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(2560, nullptr);
        std::atomic<uint64_t> last_t2_id{0};
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int park_count = 0;

        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x5A});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++park_count;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            if (e.tokens.size() == 512u) last_t2_id.store(*id, std::memory_order_release);
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> p1 = make_seq(100, 320);
        (void)loop.generate(Prompt{.ids = p1}, 1, Sampling{}, {}, sink);
        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(1000, 192);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        (void)loop.generate(Prompt{.ids = p2}, 1, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(runtime.batch_spec().mapped_kv_pages >= 32);

        int parks_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            parks_before = park_count;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, park_count, parks_before + 1);

        SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 16);
        const uint64_t idle_id = last_t2_id.load(std::memory_order_acquire);
        SEPPIA_TEST_CHECK(idle_id != 0);
        SEPPIA_TEST_CHECK(store.meta(idle_id) != nullptr);

        std::vector<int32_t> p3 = p2;
        const std::vector<int32_t> p3_ext = make_seq(2000, 16);
        p3.insert(p3.end(), p3_ext.begin(), p3_ext.end());
        const GenerateStats g3 = loop.generate(Prompt{.ids = p3}, 1, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(static_cast<int>(g3.reuse), static_cast<int>(ReuseMode::parked));
        SEPPIA_TEST_EQ(g3.reused_tokens, 512);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 2;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 2, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(1024, nullptr);
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int park_count = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x33});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++park_count;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        const std::size_t notes_before =
            perf::state().engine_note_count("idle_vmm_reclaim_skipped");
        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> p1 = make_seq(300, 512);
        (void)loop.generate(Prompt{.ids = p1}, 1, Sampling{}, {}, sink);
        const int mapped_before = runtime.batch_spec().mapped_kv_pages;
        SEPPIA_TEST_CHECK(mapped_before >= 32);

        int parks_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            parks_before = park_count;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, park_count, parks_before + 1);

        SEPPIA_TEST_EQ(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire), 0);
        SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, mapped_before);
        SEPPIA_TEST_EQ(perf::state().engine_note_count("idle_vmm_reclaim_skipped"),
                       notes_before + 1u);

        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(900, 16);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        const GenerateStats g2 = loop.generate(Prompt{.ids = p2}, 1, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(static_cast<int>(g2.reuse), static_cast<int>(ReuseMode::extend));
        SEPPIA_TEST_EQ(g2.reused_tokens, 512);
        loop.kv_pool().verify_invariants();
    }

    for (std::size_t slab_bytes : {std::size_t{6144}, std::size_t{2560}}) {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 4, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(slab_bytes, nullptr);
        std::atomic<uint64_t> tenant2_id{0};
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int park_count = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x44});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++park_count;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            if (e.tenant_ns == 2u) tenant2_id.store(*id, std::memory_order_release);
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 544,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20,
                               .cache_isolation = tier::CacheIsolation::tenant};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> grow_seed = make_seq(1, 960);
        (void)loop.generate(Prompt{.ids = grow_seed, .cache_prompt = false}, 1, Sampling{}, {},
                            sink);
        const std::vector<int32_t> p1 = make_seq(400, 320);
        (void)loop.generate(Prompt{.ids = p1, .tenant_ns = 1u}, 1, Sampling{}, {}, sink);
        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(1400, 192);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        (void)loop.generate(Prompt{.ids = p2, .tenant_ns = 2u}, 1, Sampling{}, {}, sink);
        const int mapped_before = runtime.batch_spec().mapped_kv_pages;
        const int shrink_before = runtime.shrink_kv_pages_calls.load(std::memory_order_acquire);

        int parks_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            parks_before = park_count;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, park_count, parks_before + 1);

        const uint64_t t2_id = tenant2_id.load(std::memory_order_acquire);
        SEPPIA_TEST_CHECK(t2_id != 0);
        SEPPIA_TEST_CHECK(store.meta(t2_id) != nullptr);
        if (slab_bytes == 6144u) {
            SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >
                              shrink_before);
            SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 16);
            SEPPIA_TEST_CHECK(store.find_prefix(p1, 304, 1u).has_value());
        } else {
            SEPPIA_TEST_EQ(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire),
                           shrink_before);
            SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, mapped_before);
            std::vector<int32_t> p3 = p2;
            p3.push_back(9999);
            const GenerateStats g3 =
                loop.generate(Prompt{.ids = p3, .tenant_ns = 2u}, 1, Sampling{}, {}, sink);
            SEPPIA_TEST_EQ(static_cast<int>(g3.reuse), static_cast<int>(ReuseMode::extend));
            SEPPIA_TEST_EQ(g3.reused_tokens, 512);
        }
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.has_vision_override = true;
        runtime.init_batch_pool({2, 128, 16, 4, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(6144, nullptr);
        std::atomic<int> park_calls{0};
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int park_count = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            park_calls.fetch_add(1, std::memory_order_acq_rel);
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x55});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++park_count;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 544,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> grow_seed = make_seq(1, 960);
        (void)loop.generate(Prompt{.ids = grow_seed, .cache_prompt = false}, 1, Sampling{}, {},
                            sink);
        auto rgb_a = std::make_shared<std::vector<uint8_t>>(16u * 16u * 3u, 11u);
        auto rgb_b = std::make_shared<std::vector<uint8_t>>(16u * 16u * 3u, 99u);
        std::vector<int32_t> p1 = make_seq(500, 320);
        p1[8] = -1;
        const std::array<PromptImage, 1> imgs_a{PromptImage{8, 16, 16, rgb_a}};
        (void)loop.generate(Prompt{.ids = p1, .images = imgs_a}, 1, Sampling{}, {}, sink);

        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(1500, 192);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        const std::array<PromptImage, 1> imgs_b{PromptImage{8, 16, 16, rgb_b}};
        (void)loop.generate(Prompt{.ids = p2, .images = imgs_b}, 1, Sampling{}, {}, sink);

        int parks_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            parks_before = park_count;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, park_count, parks_before + 1);

        SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_CHECK(park_calls.load(std::memory_order_acquire) >= 2);
        SEPPIA_TEST_CHECK(store.list_entries().size() >= 2u);
        loop.kv_pool().verify_invariants();
    }

    {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 4, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(8192, nullptr);
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int park_count = 0;
        engine::LoopHostOps ops{};
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x66});
            const auto id = store.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++park_count;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops), clock);

        const std::vector<int32_t> long_branch = make_seq(600, 448);
        (void)loop.generate(Prompt{.ids = long_branch}, 1, Sampling{}, {}, sink);
        std::vector<int32_t> unaligned_short(long_branch.begin(), long_branch.begin() + 280);
        Prompt unaligned_prompt{.ids = unaligned_short};
        unaligned_prompt.checkpoint_splits[0] = 256;
        unaligned_prompt.checkpoint_split_count = 1;
        (void)loop.generate(unaligned_prompt, 1, Sampling{}, {}, sink);

        int parks_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            parks_before = park_count;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, park_count, parks_before + 1);

        SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
        const auto long_hit = store.find_prefix(long_branch, 448);
        SEPPIA_TEST_CHECK(long_hit.has_value());
        SEPPIA_TEST_EQ(long_hit->matched_tokens, 448);
        loop.kv_pool().verify_invariants();
    }

    for (bool fail_disk : {false, true}) {
        class FakeDiskStore final : public tier::Store {
          public:
            explicit FakeDiskStore(bool fail) : fail_(fail), inner_(8192, nullptr) {}

            tier::Kind kind() const noexcept override { return tier::Kind::disk; }

            std::optional<tier::PrefixMatch> find_prefix(
                std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns = 0,
                std::span<const tier::ImageDigest> images = {}) const override {
                return inner_.find_prefix(prompt, min_tokens, tenant_ns, images);
            }

            std::shared_ptr<const tier::Meta> meta(uint64_t id) const override {
                return inner_.meta(id);
            }

            std::optional<uint64_t> park(tier::Entry, std::span<const ConstDeviceSpan>, Stream,
                                         uint64_t = 0) override {
                return std::nullopt;
            }

            bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override { return false; }

            std::optional<uint64_t> park_bytes(tier::Entry entry, std::span<const std::byte> blob,
                                               uint64_t protected_id = 0) override {
                if (fail_) return std::nullopt;
                return inner_.park_bytes(std::move(entry), blob, protected_id);
            }

            bool restore_bytes(uint64_t id, std::span<std::byte> out) override {
                return inner_.restore_bytes(id, out);
            }

            void remove(uint64_t id) override { inner_.remove(id); }

            void clear(tier::TierMask mask = tier::TierMask::all) override { inner_.clear(mask); }

            std::vector<std::shared_ptr<const tier::Meta>> list_entries() const override {
                return inner_.list_entries();
            }

            tier::Stats stats() const override { return inner_.stats(); }

          private:
            bool fail_ = false;
            SlabAndDiskStore inner_;
        };

        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.init_batch_pool({2, 128, 16, 4, 0});
        runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};

        FakeDiskStore disk(fail_disk);
        constexpr std::size_t k_page_bytes = 64;
        std::atomic<int> sync_park_calls{0};
        std::mutex ev_mu;
        std::condition_variable ev_cv;
        int reclaim_signal = 0;
        runtime.on_shrink_kv = [&](int) {
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++reclaim_signal;
            }
            ev_cv.notify_all();
        };
        engine::LoopHostOps ops{};
        ops.snapshot_pages_to_bytes = [&](std::span<const int32_t> pids,
                                          std::optional<models::SlotRef>,
                                          std::vector<std::byte>& out) {
            out.assign(pids.size() * k_page_bytes, std::byte{0x77});
            return true;
        };
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            sync_park_calls.fetch_add(1, std::memory_order_acq_rel);
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x77});
            const auto id = disk.park_bytes(e, blob, prot);
            {
                std::lock_guard<std::mutex> lk(ev_mu);
                ++reclaim_signal;
            }
            ev_cv.notify_all();
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return disk.restore_bytes(id, blob);
        };

        const auto base_tp = std::chrono::steady_clock::now();
        std::atomic<int64_t> fake_ms{0};
        engine::ClockFn clock = [&] {
            return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
        };

        const std::size_t notes_before =
            perf::state().engine_note_count("idle_vmm_reclaim_skipped");
        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 20};
        engine::Loop loop(runtime, nullptr, &disk, cfg, std::move(ops), clock);

        const std::vector<int32_t> p1 = make_seq(700, 320);
        (void)loop.generate(Prompt{.ids = p1}, 1, Sampling{}, {}, sink);
        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(1700, 192);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        (void)loop.generate(Prompt{.ids = p2}, 1, Sampling{}, {}, sink);
        const int mapped_before = runtime.batch_spec().mapped_kv_pages;
        const int shrink_before = runtime.shrink_kv_pages_calls.load(std::memory_order_acquire);

        int signals_before = 0;
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            signals_before = reclaim_signal;
        }
        trigger_reclaim(loop, fake_ms, ev_mu, ev_cv, reclaim_signal, signals_before + 1);

        if (!fail_disk) {
            SEPPIA_TEST_EQ(sync_park_calls.load(std::memory_order_acquire), 0);
            SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >
                              shrink_before);
            SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 16);
        } else {
            SEPPIA_TEST_CHECK(sync_park_calls.load(std::memory_order_acquire) >= 1);
            SEPPIA_TEST_EQ(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire),
                           shrink_before);
            SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, mapped_before);
            SEPPIA_TEST_EQ(perf::state().engine_note_count("idle_vmm_reclaim_skipped"),
                           notes_before + 1u);
        }

        std::vector<int32_t> p3 = p2;
        const std::vector<int32_t> p3_ext = make_seq(2700, 16);
        p3.insert(p3.end(), p3_ext.begin(), p3_ext.end());
        const GenerateStats g3 = loop.generate(Prompt{.ids = p3}, 1, Sampling{}, {}, sink);
        if (!fail_disk) {
            SEPPIA_TEST_EQ(static_cast<int>(g3.reuse), static_cast<int>(ReuseMode::parked));
            SEPPIA_TEST_EQ(g3.reused_tokens, 512);
        } else {
            SEPPIA_TEST_EQ(static_cast<int>(g3.reuse), static_cast<int>(ReuseMode::extend));
            SEPPIA_TEST_EQ(g3.reused_tokens, 512);
        }
        loop.kv_pool().verify_invariants();
    }

    {
        constexpr std::size_t mib = std::size_t{1} << 20;
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 2;
        spec.recommended_max_slots = 2;
        spec.max_kv_pages = 128;
        spec.mapped_kv_pages = 16;
        spec.checkpoint_slots = 4;
        spec.kv_page_bytes = std::size_t{64} << 20;

        FakeBatchRuntime runtime(spec, 2048);
        runtime.kv_format_override = kv::Format::int8;
        runtime.has_vision_override = true;
        runtime.vision_scratch_override_bytes = 512u * mib;
        runtime.init_batch_pool({2, 128, 16, 4, 0});

        constexpr std::size_t k_page_bytes = 64;
        SlabAndDiskStore store(2560, nullptr);
        engine::LoopHostOps ops{};
        ops.query_vram_bytes = [&]() -> std::pair<std::size_t, std::size_t> {
            return {768u * mib, std::size_t{24} << 30};
        };
        ops.park_pages = [&](const tier::Entry& e, std::span<const int32_t> pids,
                             std::optional<models::SlotRef>, uint64_t prot, uint64_t& out_id) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes, std::byte{0x88});
            const auto id = store.park_bytes(e, blob, prot);
            if (!id.has_value()) return false;
            out_id = *id;
            return true;
        };
        ops.restore_pages = [&](uint64_t id, std::span<const int32_t> pids,
                                std::optional<models::SlotRef>, CancelToken) {
            std::vector<std::byte> blob(pids.size() * k_page_bytes);
            return store.restore_bytes(id, blob);
        };

        engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                               .min_park_tokens = 128,
                               .idle_vmm_reclaim_ms = 0,
                               .vram_floor_bytes = 512u * mib};
        engine::Loop loop(runtime, nullptr, &store, cfg, std::move(ops));

        const std::vector<int32_t> p1 = make_seq(800, 320);
        (void)loop.generate(Prompt{.ids = p1}, 1, Sampling{}, {}, sink);
        std::vector<int32_t> p2 = p1;
        const std::vector<int32_t> p2_ext = make_seq(1800, 192);
        p2.insert(p2.end(), p2_ext.begin(), p2_ext.end());
        (void)loop.generate(Prompt{.ids = p2}, 1, Sampling{}, {}, sink);
        SEPPIA_TEST_CHECK(runtime.batch_spec().mapped_kv_pages >= 32);

        auto rgb = std::make_shared<std::vector<uint8_t>>(16u * 16u * 3u, 42u);
        std::vector<int32_t> img_prompt(32, 99);
        img_prompt[8] = -1;
        const std::array<PromptImage, 1> mp_imgs{PromptImage{8, 16, 16, rgb}};
        (void)loop.generate(Prompt{.ids = img_prompt, .images = mp_imgs}, 1, Sampling{}, {}, sink);

        SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
        const auto hit = store.find_prefix(p2, 512);
        SEPPIA_TEST_CHECK(hit.has_value());
        SEPPIA_TEST_EQ(hit->matched_tokens, 512);

        std::vector<int32_t> p4 = p2;
        const std::vector<int32_t> p4_ext = make_seq(2800, 16);
        p4.insert(p4.end(), p4_ext.begin(), p4_ext.end());
        const GenerateStats g4 = loop.generate(Prompt{.ids = p4}, 1, Sampling{}, {}, sink);
        SEPPIA_TEST_EQ(static_cast<int>(g4.reuse), static_cast<int>(ReuseMode::parked));
        SEPPIA_TEST_EQ(g4.reused_tokens, 512);
        loop.kv_pool().verify_invariants();
    }
}

void test_issue567_parked_gauge_all_6_exits_double_preempt_and_tsan() {
    auto make_spec = [](int max_slots, int mapped_pages) {
        models::BatchSpec spec{};
        spec.branch_mode = models::BranchMode::any_page;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = max_slots;
        spec.recommended_max_slots = max_slots;
        spec.max_kv_pages = mapped_pages;
        spec.mapped_kv_pages = mapped_pages;
        spec.checkpoint_slots = 0;
        spec.packed_prefill_cap_tokens = 256;
        return spec;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };

    enum class ParkedExit : uint8_t {
        repromote = 0,
        cancel_while_parked,
        fail_admit_front,
        fatal_device_error,
        loop_stop,
    };

    for (const ParkedExit mode : {ParkedExit::repromote, ParkedExit::cancel_while_parked,
                                  ParkedExit::fail_admit_front, ParkedExit::fatal_device_error,
                                  ParkedExit::loop_stop}) {
        FakeBatchRuntime runtime(make_spec(2, 10), 512);
        runtime.init_batch_pool({2, 10, 10, 0, 0});

        std::mutex stall_mu;
        std::condition_variable stall_cv;
        bool saw_parked = false;
        bool release_stall = false;
        std::atomic<bool> throw_admit{false};
        std::atomic<bool> throw_fatal{false};
        engine::Loop* loop_ptr = nullptr;

        runtime.on_step_batch = [&](const models::BatchRequest&) {
            if (loop_ptr == nullptr) return;
            if (loop_ptr->stats().parked_requests >= 1) {
                std::unique_lock<std::mutex> lk(stall_mu);
                if (!saw_parked) {
                    saw_parked = true;
                    stall_cv.notify_all();
                    stall_cv.wait(lk, [&] { return release_stall; });
                }
            }
            if (throw_fatal.exchange(false, std::memory_order_acq_rel)) {
                throw DeviceError(1, true, "injected fatal device error");
            }
        };
        runtime.on_set_slot_modifiers = [&](int32_t, const Sampling&, std::span<const int32_t>) {
            if (throw_admit.load(std::memory_order_acquire) && loop_ptr != nullptr &&
                loop_ptr->stats().parked_requests >= 1) {
                throw std::runtime_error("injected admit_one failure");
            }
        };

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 64,
                                   .min_park_tokens = 64,
                                   .idle_vmm_reclaim_ms = 0});
        loop_ptr = gate.loop.get();
        auto& loop = *gate.loop;

        std::atomic<uint8_t> cancel_a{0};
        std::atomic<uint8_t> cancel_b{0};
        const std::vector<int32_t> pa(48, 11);
        const std::vector<int32_t> pb(48, 22);

        auto fut_a = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = pa}, 48, Sampling{}, {}, sink, CancelToken{&cancel_a});
        });
        auto fut_b = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = pb}, 48, Sampling{}, {}, sink, CancelToken{&cancel_b});
        });

        gate.resume(2);
        {
            std::unique_lock<std::mutex> lk(stall_mu);
            const bool ok =
                stall_cv.wait_for(lk, std::chrono::seconds(5), [&] { return saw_parked; });
            SEPPIA_TEST_CHECK(ok);
        }

        const engine::LoopStats st_parked = loop.stats();
        SEPPIA_TEST_EQ(st_parked.parked_requests, 1);
        SEPPIA_TEST_CHECK(st_parked.preemptions >= 1u);

        std::thread stopper;
        if (mode == ParkedExit::cancel_while_parked) {
            cancel_a.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                           std::memory_order_release);
            cancel_b.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                           std::memory_order_release);
        } else if (mode == ParkedExit::fail_admit_front) {
            throw_admit.store(true, std::memory_order_release);
        } else if (mode == ParkedExit::fatal_device_error) {
            throw_fatal.store(true, std::memory_order_release);
        } else if (mode == ParkedExit::loop_stop) {
            stopper = std::thread([&] { loop.stop(); });
        }

        {
            std::lock_guard<std::mutex> lk(stall_mu);
            release_stall = true;
        }
        stall_cv.notify_all();

        int ok_count = 0;
        int err_count = 0;
        int cancel_count = 0;
        for (auto* f : {&fut_a, &fut_b}) {
            try {
                const GenerateStats gs = f->get();
                if (gs.finish == FinishReason::cancelled) ++cancel_count;
                else ++ok_count;
            } catch (...) {
                ++err_count;
            }
        }
        if (stopper.joinable()) stopper.join();

        SEPPIA_TEST_EQ(loop.stats().parked_requests, 0);
        if (mode == ParkedExit::repromote) {
            SEPPIA_TEST_EQ(ok_count, 2);
            SEPPIA_TEST_EQ(err_count, 0);
        } else if (mode == ParkedExit::cancel_while_parked) {
            SEPPIA_TEST_CHECK(cancel_count >= 1);
            SEPPIA_TEST_EQ(err_count, 0);
        } else if (mode == ParkedExit::fail_admit_front) {
            SEPPIA_TEST_EQ(ok_count, 1);
            SEPPIA_TEST_EQ(err_count, 1);
        } else if (mode == ParkedExit::fatal_device_error) {
            SEPPIA_TEST_CHECK(!loop.is_healthy());
            SEPPIA_TEST_EQ(err_count, 2);
        } else if (mode == ParkedExit::loop_stop) {
            SEPPIA_TEST_CHECK(cancel_count + ok_count + err_count == 2);
        }
        loop.kv_pool().verify_invariants();
    }

    {
        FakeBatchRuntime runtime(make_spec(3, 12), 512);
        runtime.init_batch_pool({3, 12, 12, 0, 0});

        engine::Loop* loop_ptr = nullptr;
        std::atomic<int> max_parked_seen{0};
        std::atomic<bool> saw_negative{false};
        runtime.on_step_batch = [&](const models::BatchRequest&) {
            if (loop_ptr == nullptr) return;
            const int p = loop_ptr->stats().parked_requests;
            if (p < 0) saw_negative.store(true, std::memory_order_release);
            int cur = max_parked_seen.load(std::memory_order_relaxed);
            while (p > cur && !max_parked_seen.compare_exchange_weak(cur, p)) {}
        };

        QueuedBurst gate(runtime, {.prefill_chunk_tokens = 48,
                                   .min_park_tokens = 48,
                                   .idle_vmm_reclaim_ms = 0});
        loop_ptr = gate.loop.get();
        auto& loop = *gate.loop;

        std::array<std::future<GenerateStats>, 3> futs{};
        for (int i = 0; i < 3; ++i) {
            futs[static_cast<std::size_t>(i)] = std::async(std::launch::async, [&, i] {
                const std::vector<int32_t> p(48, 30 + i);
                return loop.generate(Prompt{.ids = p}, 64, Sampling{}, {}, sink);
            });
        }
        gate.resume(3);
        for (auto& f : futs) {
            const GenerateStats gs = f.get();
            SEPPIA_TEST_EQ(gs.generated_tokens, 64);
        }
        SEPPIA_TEST_CHECK(!saw_negative.load(std::memory_order_acquire));
        SEPPIA_TEST_CHECK(max_parked_seen.load(std::memory_order_acquire) >= 1);
        SEPPIA_TEST_CHECK(max_parked_seen.load(std::memory_order_acquire) <= 2);
        SEPPIA_TEST_CHECK(loop.stats().preemptions >= 2u);
        SEPPIA_TEST_EQ(loop.stats().parked_requests, 0);
        loop.kv_pool().verify_invariants();
    }

    {
        FakeBatchRuntime runtime(make_spec(4, 10), 512);
        runtime.init_batch_pool({4, 10, 10, 0, 0});
        engine::Loop loop(runtime, nullptr, nullptr,
                          {.prefill_chunk_tokens = 48,
                           .min_park_tokens = 48,
                           .idle_vmm_reclaim_ms = 0});

        constexpr int k_threads = 8;
        std::barrier start_gate(k_threads);
        std::atomic<bool> out_of_range{false};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                start_gate.arrive_and_wait();
                for (int iter = 0; iter < 4; ++iter) {
                    std::atomic<uint8_t> cflag{0};
                    const std::vector<int32_t> p(48, 100 + t * 10 + iter);
                    const int gen_toks = (t % 3 == 0 && iter == 1) ? 8 : 24;
                    int seen = 0;
                    (void)loop.generate(
                        Prompt{.ids = p}, gen_toks, Sampling{}, {},
                        [&](std::span<const int32_t> chunk) {
                            const int pk = loop.stats().parked_requests;
                            if (pk < 0 || pk > k_threads) {
                                out_of_range.store(true, std::memory_order_release);
                            }
                            seen += static_cast<int>(chunk.size());
                            if (t % 4 == 0 && iter == 2 && seen >= 4) {
                                cflag.store(static_cast<uint8_t>(CancelReason::client_disconnect),
                                            std::memory_order_release);
                                return false;
                            }
                            return true;
                        },
                        CancelToken{&cflag});
                }
            });
        }
        for (auto& w : workers) w.join();
        SEPPIA_TEST_CHECK(!out_of_range.load(std::memory_order_acquire));
        SEPPIA_TEST_EQ(loop.stats().parked_requests, 0);
        loop.kv_pool().verify_invariants();
    }
}

void test_issue604_can_admit_incoming_ratio() {
    KvPoolStats ks{};
    ks.reserved_max_pages = 1000;
    ks.mapped_pages = 1000;
    ks.active_slots = 1;
    ks.max_slots = 4;
    ks.active_pages = 880;
    ks.free_pages = 120;
    SEPPIA_TEST_CHECK(!plan::can_admit(ks, 16, 110 * 16, 256, 0.92, 0, 0));
    SEPPIA_TEST_CHECK(!plan::can_admit(ks, 16, 40 * 16, 256, 0.92, 0, 0));
    SEPPIA_TEST_CHECK(plan::can_admit(ks, 16, 39 * 16, 256, 0.92, 0, 0));

    KvPoolStats ks_pin{};
    ks_pin.reserved_max_pages = 1000;
    ks_pin.mapped_pages = 1000;
    ks_pin.active_slots = 1;
    ks_pin.max_slots = 4;
    ks_pin.active_pages = 880;
    ks_pin.cached_unpinned_pages = 80;
    ks_pin.free_pages = 40;
    SEPPIA_TEST_CHECK(!plan::can_admit(ks_pin, 16, 10 * 16, 256, 0.92, 0, 50));

    KvPoolStats ks_ok{};
    ks_ok.reserved_max_pages = 1000;
    ks_ok.mapped_pages = 1000;
    ks_ok.active_slots = 1;
    ks_ok.max_slots = 4;
    ks_ok.active_pages = 500;
    ks_ok.free_pages = 500;
    SEPPIA_TEST_CHECK(plan::can_admit(ks_ok, 16, 200 * 16, 256, 0.92, 0, 0));
}

void test_issue604_no_lookahead_zero_thrash_under_exhausted() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 600;
    spec.mapped_kv_pages = 300;
    spec.checkpoint_slots = 2;

    FakeBatchRuntime runtime(spec, 8192);
    runtime.kv_format_override = kv::Format::k8v4;
    runtime.init_batch_pool({2, 600, 300, 2, 0});

    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool req1_in_decode = false;
    bool req2_queued = false;
    std::atomic<bool> block_grow{false};
    engine::Loop* loop_ptr = nullptr;

    runtime.on_grow_kv = [&](int) {
        if (block_grow.load(std::memory_order_acquire)) {
            throw admission::Exhausted({}, "injected VRAM exhaustion");
        }
    };
    runtime.on_step_batch = [&](const models::BatchRequest&) {
        std::unique_lock<std::mutex> lk(gate_mu);
        if (!req1_in_decode) {
            req1_in_decode = true;
            gate_cv.notify_all();
            gate_cv.wait_for(lk, std::chrono::seconds(2), [&] { return req2_queued; });
        }
    };

    engine::Loop loop(runtime, nullptr, nullptr,
                      {.prefill_chunk_tokens = 512, .min_park_tokens = 256});
    loop_ptr = &loop;
    const auto sink = [](std::span<const int32_t>) { return true; };

    std::vector<int32_t> p1(3968);
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = 1000 + static_cast<int32_t>(i % 700);
    std::vector<int32_t> p2(576);
    for (std::size_t i = 0; i < p2.size(); ++i) p2[i] = 9000 + static_cast<int32_t>(i % 700);

    std::future<GenerateStats> f1 = std::async(std::launch::async, [&] {
        return loop.generate(Prompt{.ids = p1}, 64, Sampling{.temperature = 0.0f}, {}, sink);
    });
    {
        std::unique_lock<std::mutex> lk(gate_mu);
        SEPPIA_TEST_CHECK(gate_cv.wait_for(lk, std::chrono::seconds(5),
                                           [&] { return req1_in_decode; }));
    }
    block_grow.store(true, std::memory_order_release);

    std::future<GenerateStats> f2 = std::async(std::launch::async, [&] {
        return loop.generate(Prompt{.ids = p2}, 64, Sampling{.temperature = 0.0f}, {}, sink);
    });
    const auto q_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (loop_ptr->waiting_requests() < 1 && std::chrono::steady_clock::now() < q_deadline) {
        std::this_thread::yield();
    }
    {
        std::lock_guard<std::mutex> lk(gate_mu);
        req2_queued = true;
    }
    gate_cv.notify_all();

    SEPPIA_TEST_CHECK(f1.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    SEPPIA_TEST_CHECK(f2.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    const GenerateStats s1 = f1.get();
    const GenerateStats s2 = f2.get();
    SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s2.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s1.generated_tokens, 64);
    SEPPIA_TEST_EQ(s2.generated_tokens, 64);
    SEPPIA_TEST_CHECK(loop.kv_pool().stats().preemptions <= 2u);
    loop.kv_pool().verify_invariants();
}

void test_issue604_idle_slot0_followup_exhausted_no_silent_zero_token_ctx_limit() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 512;
    spec.mapped_kv_pages = 256;
    spec.checkpoint_slots = 0;

    FakeBatchRuntime runtime(spec, 8192);
    runtime.kv_format_override = kv::Format::fp8;
    runtime.init_batch_pool({2, 512, 256, 0, 0});

    std::atomic<bool> block_grow{false};
    runtime.on_grow_kv = [&](int) {
        if (block_grow.load(std::memory_order_acquire)) {
            throw admission::Exhausted({}, "injected VRAM exhaustion on follow-up");
        }
    };

    engine::Loop loop(runtime, nullptr, nullptr,
                      {.prefill_chunk_tokens = 512, .min_park_tokens = 256});

    std::vector<int32_t> p1(3840);
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = 2000 + static_cast<int32_t>(i % 800);
    std::vector<int32_t> turn1_gen;
    const GenerateStats s1 = loop.generate(
        Prompt{.ids = p1}, 16, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            turn1_gen.insert(turn1_gen.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s1.generated_tokens, 16);
    SEPPIA_TEST_EQ(loop.kv_pool().stats().mapped_pages, 256);

    block_grow.store(true, std::memory_order_release);

    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), turn1_gen.begin(), turn1_gen.end());
    for (int i = 0; i < 512; ++i) p2.push_back(7000 + i);

    bool threw = false;
    try {
        const GenerateStats s2 = loop.generate(
            Prompt{.ids = p2}, 16, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
        (void)s2;
    } catch (const std::exception&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    SEPPIA_TEST_CHECK(runtime.grow_kv_pages_calls.load(std::memory_order_acquire) >= 1);
    loop.kv_pool().verify_invariants();

    const std::vector<int32_t> p3(64, 42);
    const GenerateStats s3 = loop.generate(
        Prompt{.ids = p3}, 8, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(s3.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s3.generated_tokens, 8);
    loop.kv_pool().verify_invariants();
}

void test_issue604_hol_cancel_compaction() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;
    spec.checkpoint_slots = 0;

    FakeBatchRuntime runtime(spec, 2048);
    runtime.init_batch_pool({2, 64, 64, 0, 0});

    std::mutex mu;
    std::condition_variable cv;
    bool req0_decoding = false;
    bool release_req0 = false;
    engine::Loop loop(runtime, nullptr, nullptr,
                      {.prefill_chunk_tokens = 256, .min_park_tokens = 256});

    std::atomic<uint8_t> cancel0{0};
    std::atomic<uint8_t> cancel1{0};
    std::atomic<uint8_t> cancel2{0};

    const std::vector<int32_t> p0(800, 11);
    const std::vector<int32_t> p1(400, 22);
    const std::vector<int32_t> p2(64, 33);

    std::future<GenerateStats> f0 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = p0}, 10000, Sampling{.temperature = 0.0f}, {},
            [&](std::span<const int32_t>) {
                std::unique_lock<std::mutex> lk(mu);
                if (!req0_decoding) {
                    req0_decoding = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(10), [&] { return release_req0; });
                }
                return true;
            },
            CancelToken{&cancel0});
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return req0_decoding; }));
    }

    std::future<GenerateStats> f1 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = p1}, 8, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; }, CancelToken{&cancel1});
    });
    const auto q1_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (loop.waiting_requests() < 1 && std::chrono::steady_clock::now() < q1_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_CHECK(loop.waiting_requests() >= 1);

    std::future<GenerateStats> f2 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = p2}, 8, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; }, CancelToken{&cancel2});
    });
    const auto q2_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (loop.waiting_requests() < 2 && std::chrono::steady_clock::now() < q2_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_CHECK(loop.waiting_requests() >= 2);

    cancel2.store(static_cast<uint8_t>(CancelReason::client_disconnect), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu);
        release_req0 = true;
    }
    cv.notify_all();
    const bool f2_finished_while_blocked =
        (f2.wait_for(std::chrono::milliseconds(2000)) == std::future_status::ready);

    cancel0.store(static_cast<uint8_t>(CancelReason::client_disconnect), std::memory_order_release);
    cancel1.store(static_cast<uint8_t>(CancelReason::client_disconnect), std::memory_order_release);
    (void)f0.get();
    (void)f1.get();
    const GenerateStats s2 = f2.get();

    SEPPIA_TEST_CHECK(f2_finished_while_blocked);
    SEPPIA_TEST_EQ(s2.finish, FinishReason::cancelled);
    loop.kv_pool().verify_invariants();
}

void test_issue604_loop_stop_cancels_active() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;

    FakeBatchRuntime runtime(spec, 131072);
    runtime.init_batch_pool({2, 128, 128, 0, 0});

    std::mutex mu;
    std::condition_variable cv;
    CancelToken stop_cancel{};
    bool started = false;
    bool stop_armed = false;
    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        std::lock_guard<std::mutex> lk(mu);
        if (stop_cancel.reason == nullptr) stop_cancel = req.cancel;
    };

    engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 64});
    const std::vector<int32_t> prompt(64, 7);
    std::future<GenerateStats> f0 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = prompt}, 100000, Sampling{.temperature = 0.0f}, {},
            [&](std::span<const int32_t>) {
                std::unique_lock<std::mutex> lk(mu);
                if (!started) {
                    started = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(10), [&] { return stop_armed; });
                }
                return true;
            });
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return started; }));
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto f_stop = std::async(std::launch::async, [&] { loop.stop(); });
    const auto arm_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!stop_cancel.is_requested() && std::chrono::steady_clock::now() < arm_deadline) {
        std::this_thread::yield();
    }
    const bool armed_before_release = stop_cancel.is_requested();
    {
        std::lock_guard<std::mutex> lk(mu);
        stop_armed = true;
    }
    cv.notify_all();
    SEPPIA_TEST_CHECK(armed_before_release);
    const bool stopped_fast =
        (f_stop.wait_for(std::chrono::milliseconds(2000)) == std::future_status::ready);
    SEPPIA_TEST_CHECK(stopped_fast);
    f_stop.get();
    const double stop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const GenerateStats s0 = f0.get();
    SEPPIA_TEST_CHECK(stop_ms < 2000.0);
    SEPPIA_TEST_EQ(s0.finish, FinishReason::cancelled);
    SEPPIA_TEST_CHECK(s0.generated_tokens < 100000);
}

void test_issue604_loop_stop_concurrent_no_uaf() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 1;
    spec.recommended_max_slots = 1;
    spec.max_kv_pages = 32;
    spec.mapped_kv_pages = 32;

    FakeBatchRuntime runtime(spec, 512);
    runtime.init_batch_pool({1, 32, 32, 0, 0});

    std::mutex stop_mu;
    std::condition_variable stop_cv;
    bool entered_on_stop = false;
    bool allow_exit = false;
    std::atomic<bool> worker_stopped{false};

    engine::LoopHostOps ops{};
    ops.on_worker_stop = [&] {
        std::unique_lock<std::mutex> lk(stop_mu);
        entered_on_stop = true;
        stop_cv.notify_all();
        stop_cv.wait(lk, [&] { return allow_exit; });
        worker_stopped.store(true, std::memory_order_release);
    };
    engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 64}, std::move(ops));

    std::thread t1([&] { loop.stop(); });
    {
        std::unique_lock<std::mutex> lk(stop_mu);
        SEPPIA_TEST_CHECK(
            stop_cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered_on_stop; }));
    }

    std::atomic<bool> t2_early_return{false};
    std::atomic<bool> t2_done{false};
    std::thread t2([&] {
        loop.stop();
        if (!worker_stopped.load(std::memory_order_acquire)) {
            t2_early_return.store(true, std::memory_order_release);
        }
        t2_done.store(true, std::memory_order_release);
    });
    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(40);
    while (!t2_done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < wait_end) {
        std::this_thread::yield();
    }
    {
        std::lock_guard<std::mutex> lk(stop_mu);
        allow_exit = true;
    }
    stop_cv.notify_all();
    t1.join();
    t2.join();
    SEPPIA_TEST_CHECK(!t2_early_return.load(std::memory_order_acquire));
}

void test_issue604_loop_stop_unblocks_bg_park() {
    const models::BatchSpec spec{.branch_mode = models::BranchMode::checkpointed,
                                 .page_tokens = 16,
                                 .min_prefix_align_tokens = 16,
                                 .max_slots = 2,
                                 .recommended_max_slots = 2,
                                 .max_kv_pages = 128,
                                 .mapped_kv_pages = 128,
                                 .checkpoint_slots = 1};
    FakeBatchRuntime runtime(spec, 2048);
    runtime.init_batch_pool({2, 128, 128, 1, 0});
    BlockingHostAndDiskStore store(tier::Kind::disk);

    std::mutex clear_mu;
    std::condition_variable clear_cv;
    bool clear_entered_worker = false;

    engine::LoopHostOps ops{};
    ops.drain_stream = [&] {
        {
            std::lock_guard<std::mutex> lk(clear_mu);
            clear_entered_worker = true;
        }
        clear_cv.notify_all();
    };
    ops.snapshot_pages_to_bytes = [](std::span<const int32_t> pids,
                                     std::optional<models::SlotRef>,
                                     std::vector<std::byte>& out_blob) {
        out_blob.assign(pids.size() * 64u, std::byte{0x55});
        return !out_blob.empty();
    };
    ops.restore_pages = [](uint64_t, std::span<const int32_t>, std::optional<models::SlotRef>,
                           CancelToken) { return false; };
    ops.on_worker_stop = [&] { store.unblock_first_park(); };

    engine::Loop loop(runtime, nullptr, &store,
                      {.prefill_chunk_tokens = 128, .min_park_tokens = 64}, std::move(ops));
    const auto sink = [](std::span<const int32_t>) { return true; };
    std::vector<int32_t> p1(64);
    std::vector<int32_t> p2(64);
    for (int i = 0; i < 64; ++i) {
        p1[static_cast<std::size_t>(i)] = 100 + i;
        p2[static_cast<std::size_t>(i)] = 500 + i;
    }
    (void)loop.generate(Prompt{.ids = p1}, 2, Sampling{}, {}, sink);
    (void)loop.generate(Prompt{.ids = p2}, 2, Sampling{}, {}, sink);
    store.wait_first_park_entered();

    auto f_clear = std::async(std::launch::async, [&] {
        loop.clear_caches(tier::TierMask::l3_disk);
    });
    {
        std::unique_lock<std::mutex> lk(clear_mu);
        SEPPIA_TEST_CHECK(clear_cv.wait_for(lk, std::chrono::seconds(5),
                                            [&] { return clear_entered_worker; }));
    }

    auto f_stop = std::async(std::launch::async, [&] { loop.stop(); });
    const bool unblocked =
        (f_stop.wait_for(std::chrono::milliseconds(2000)) == std::future_status::ready);
    if (!unblocked) store.unblock_first_park();
    f_stop.get();
    f_clear.get();
    SEPPIA_TEST_CHECK(unblocked);
}

void test_g17_forced_close_vs_grammar_async_tsan() {
    class ForcedCloseRaceConstraint final : public TokenConstraint {
      public:
        bool is_active() const noexcept override { return accepted_ < 6; }
        std::span<const int32_t> pending_forced_tokens() const noexcept override {
            if (accepted_ == 2) return std::span<const int32_t>(forced_.data(), forced_.size());
            return {};
        }
        bool fill_bitmask(uint32_t* dst_words, int word_count) override {
            ++non_atomic_state_;
            for (int w = 0; w < word_count; ++w) dst_words[w] = 0xFFFFFFFFu;
            return true;
        }
        bool try_accept(int32_t) override {
            ++non_atomic_state_;
            ++accepted_;
            return true;
        }
        void accept(int32_t tok) override { (void)try_accept(tok); }
        int checkpoint() const override { return accepted_; }
        void rollback_to(int mark) override { accepted_ = mark; }
        void commit() override { ++non_atomic_state_; }

        uint64_t touch_after_finish() noexcept { return ++non_atomic_state_; }

      private:
        int accepted_ = 0;
        uint64_t non_atomic_state_ = 0;
        std::array<int32_t, 2> forced_{77, 78};
    };

    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 128;

    FakeBatchRuntime runtime(spec, 2048);
    runtime.init_batch_pool({2, 128, 128, 0, 0});
    engine::Loop loop(runtime, nullptr, nullptr,
                      {.prefill_chunk_tokens = 64, .use_multi_slot_spec = false});

    for (int iter = 0; iter < 8; ++iter) {
        auto c0 = std::make_shared<ForcedCloseRaceConstraint>();
        auto c1 = std::make_shared<ForcedCloseRaceConstraint>();
        Sampling s0{};
        s0.temperature = 0.0f;
        s0.constraint = c0;
        Sampling s1{};
        s1.temperature = 0.0f;
        s1.constraint = c1;

        const std::vector<int32_t> p0(32, 10 + iter);
        const std::vector<int32_t> p1(32, 50 + iter);
        auto f0 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = p0}, 8, s0, {},
                                 [](std::span<const int32_t>) { return true; });
        });
        auto f1 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = p1}, 8, s1, {},
                                 [](std::span<const int32_t>) { return true; });
        });
        const GenerateStats g0 = f0.get();
        const GenerateStats g1 = f1.get();
        SEPPIA_TEST_EQ(g0.generated_tokens, 8);
        SEPPIA_TEST_EQ(g1.generated_tokens, 8);
        SEPPIA_TEST_CHECK(c0->touch_after_finish() > 0);
        SEPPIA_TEST_CHECK(c1->touch_after_finish() > 0);
    }

    auto solo_c = std::make_shared<ForcedCloseRaceConstraint>();
    Sampling solo_s{};
    solo_s.temperature = 0.0f;
    solo_s.constraint = solo_c;
    const GenerateStats gs = loop.generate(
        Prompt{.ids = std::vector<int32_t>(32, 99)}, 4, solo_s, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(gs.generated_tokens, 4);
    SEPPIA_TEST_CHECK(solo_c->touch_after_finish() > 0);
}

void test_issue604_loop_stop_invalidate_kv_pages_throw_no_terminate() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 1;
    spec.recommended_max_slots = 1;
    spec.max_kv_pages = 64;
    spec.mapped_kv_pages = 64;

    FakeBatchRuntime runtime(spec, 4096);
    runtime.init_batch_pool({1, 64, 64, 0, 0});

    std::mutex mu;
    std::condition_variable cv;
    CancelToken stop_cancel{};
    bool in_on_tokens = false;
    bool release_on_tokens = false;
    std::atomic<bool> arm_invalidate_throw{false};
    std::atomic<int> invalidate_calls{0};

    runtime.on_prefill = [&](const models::PrefillRequest& req) {
        std::lock_guard<std::mutex> lk(mu);
        if (stop_cancel.reason == nullptr) stop_cancel = req.cancel;
    };
    runtime.on_invalidate_kv_pages = [&](std::span<const int32_t>) {
        invalidate_calls.fetch_add(1, std::memory_order_acq_rel);
        if (arm_invalidate_throw.load(std::memory_order_acquire)) {
            throw std::runtime_error("injected invalidate_kv_pages failure during stop");
        }
    };

    engine::Loop loop(runtime, nullptr, nullptr, {.prefill_chunk_tokens = 128});
    const std::vector<int32_t> p0(70, 17);
    const std::vector<int32_t> p1(64, 29);

    auto f0 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = p0}, 1000, Sampling{.temperature = 0.0f}, {},
            [&](std::span<const int32_t>) {
                std::unique_lock<std::mutex> lk(mu);
                if (!in_on_tokens) {
                    in_on_tokens = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return release_on_tokens; });
                }
                return true;
            });
    });
    {
        std::unique_lock<std::mutex> lk(mu);
        SEPPIA_TEST_CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_on_tokens; }));
    }

    auto f1 = std::async(std::launch::async, [&] {
        return loop.generate(
            Prompt{.ids = p1}, 8, Sampling{.temperature = 0.0f}, {},
            [](std::span<const int32_t>) { return true; });
    });
    const auto q_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (loop.waiting_requests() < 1 && std::chrono::steady_clock::now() < q_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_EQ(loop.waiting_requests(), 1);

    arm_invalidate_throw.store(true, std::memory_order_release);
    auto f_stop = std::async(std::launch::async, [&] { loop.stop(); });

    const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!stop_cancel.is_requested() && std::chrono::steady_clock::now() < stop_deadline) {
        std::this_thread::yield();
    }
    SEPPIA_TEST_CHECK(stop_cancel.is_requested());

    {
        std::lock_guard<std::mutex> lk(mu);
        release_on_tokens = true;
    }
    cv.notify_all();

    SEPPIA_TEST_CHECK(f_stop.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    f_stop.get();
    const GenerateStats s0 = f0.get();
    const GenerateStats s1 = f1.get();
    SEPPIA_TEST_EQ(s0.finish, FinishReason::cancelled);
    SEPPIA_TEST_EQ(s1.finish, FinishReason::cancelled);
    SEPPIA_TEST_CHECK(invalidate_calls.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_CHECK(!loop.is_healthy());
    SEPPIA_TEST_EQ(loop.waiting_requests(), 0);
    SEPPIA_TEST_EQ(loop.stats().active_slots, 0);
}

void test_issue604_idle_slot0_elastic_vmm_pinned_ckpt_fallback_to_admit_one() {
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 1;
    spec.recommended_max_slots = 1;
    spec.max_kv_pages = 128;
    spec.mapped_kv_pages = 96;
    spec.checkpoint_slots = 1;

    FakeBatchRuntime runtime(spec, 4096);
    runtime.kv_format_override = kv::Format::seal2;
    runtime.init_batch_pool({1, 128, 96, 1, 0});

    engine::Loop loop(runtime, nullptr, nullptr,
                      {.prefill_chunk_tokens = 2048, .min_park_tokens = 256});

    std::vector<int32_t> p1(1040);
    for (std::size_t i = 0; i < p1.size(); ++i) p1[i] = 1000 + static_cast<int32_t>(i);
    std::vector<int32_t> turn1_gen;
    const GenerateStats s1 = loop.generate(
        Prompt{.ids = p1}, 256, Sampling{.temperature = 0.0f}, {},
        [&](std::span<const int32_t> toks) {
            turn1_gen.insert(turn1_gen.end(), toks.begin(), toks.end());
            return true;
        });
    SEPPIA_TEST_EQ(s1.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s1.generated_tokens, 256);

    const KvPoolStats ks = loop.kv_pool().stats();
    SEPPIA_TEST_EQ(ks.mapped_pages, 96);
    SEPPIA_TEST_EQ(ks.reserved_max_pages, 128);
    SEPPIA_TEST_EQ(ks.free_pages, 0);
    SEPPIA_TEST_EQ(ks.evictable_unpinned_pages(), 0);
    SEPPIA_TEST_EQ(ks.active_pinned_checkpoint_pages, 15);

    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), turn1_gen.begin(), turn1_gen.end());
    for (int i = 0; i < 336; ++i) p2.push_back(5000 + i);

    const GenerateStats s2 = loop.generate(
        Prompt{.ids = p2}, 8, Sampling{.temperature = 0.0f}, {},
        [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(s2.finish, FinishReason::length);
    SEPPIA_TEST_EQ(s2.generated_tokens, 8);
    SEPPIA_TEST_CHECK(loop.kv_pool().stats().mapped_pages > 96);
    loop.kv_pool().verify_invariants();
}

void test_m2_reconcile_post_capture_and_max_prompt_tokens() {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    gpu::KvFormatFootprint kv_fp = gpu::KvFormatFootprint::layered(16, 4, 65536, 65536, 0, 4096);
    kv_fp.vmm_grow_chunk_bytes = 2 * k_mib;

    {
        plan::PostCaptureReconcileInput in{};
        in.planned_reserved_pages = 512;
        in.initial_mapped_pages = 64;
        in.free_vram_bytes = 600 * k_mib;
        in.steady_floor_bytes = 200 * k_mib;
        in.vmm_granularity_bytes = 2 * k_mib;
        in.kv_layout = kv_fp;
        in.is_auto_ctx = true;
        const int clamped = plan::reconcile_post_capture_pages(in);
        SEPPIA_TEST_CHECK(clamped >= 64 && clamped <= 512);

        in.cap_bytes = 500 * k_mib;
        in.observed_used_bytes = 460 * k_mib;
        const int cap_clamped = plan::reconcile_post_capture_pages(in);
        SEPPIA_TEST_CHECK(cap_clamped >= 64 && cap_clamped < clamped);

        in.is_wddm = true;
        const int wddm_clamped = plan::reconcile_post_capture_pages(in);
        SEPPIA_TEST_CHECK(wddm_clamped >= 64 && wddm_clamped <= cap_clamped);

        in.is_auto_ctx = false;
        SEPPIA_TEST_EQ(plan::reconcile_post_capture_pages(in), 512);
    }

    {
        plan::PostCaptureReconcileInput in{};
        in.planned_reserved_pages = 512;
        in.initial_mapped_pages = 64;
        in.free_vram_bytes = 2048 * k_mib;
        in.steady_floor_bytes = 200 * k_mib;
        in.vmm_granularity_bytes = 2 * k_mib;
        in.kv_layout = kv_fp;
        in.uses_kv_resident = true;
        in.host_pin_headroom_bytes = 32 * k_mib;
        in.is_auto_ctx = true;
        const int res_clamped = plan::reconcile_post_capture_pages(in);
        SEPPIA_TEST_CHECK(res_clamped >= 64 && res_clamped < 512);
    }

    SEPPIA_TEST_EQ(plan::max_prompt_tokens(4096, 256, 16, kv::Format::fp8, false), 4095);
    SEPPIA_TEST_EQ(plan::max_prompt_tokens(4096, 256, 16, kv::Format::seal4, true),
                   (256 - 15) * 16 - 1);
    SEPPIA_TEST_EQ(plan::max_prompt_tokens(2048, 256, 16, kv::Format::seal4, true), 2047);
    SEPPIA_TEST_EQ(plan::max_prompt_tokens(1048576, 65536, 16, kv::Format::seal3, true) + 1,
                   1048336);
    SEPPIA_TEST_EQ(plan::max_prompt_tokens(1048576, 65536, 16, kv::Format::fp8, true) + 1,
                   1048576);

    auto make_m2_spec = [](int max_slots, int pages) {
        return models::BatchSpec{
            .branch_mode = models::BranchMode::any_page,
            .page_tokens = 16,
            .min_prefix_align_tokens = 16,
            .max_slots = max_slots,
            .recommended_max_slots = max_slots,
            .max_kv_pages = pages,
            .mapped_kv_pages = pages,
        };
    };

    {
        FakeBatchRuntime rt(make_m2_spec(2, 64), 1024);
        rt.init_batch_pool({2, 64, 16, 0, 0});
        engine::LoopHostOps ops{};
        ops.on_worker_start = [&](engine::WorkerRole role) {
            if (role == engine::WorkerRole::serving) rt.clamp_max_ctx_tokens(512);
        };
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128}, std::move(ops));
        SEPPIA_TEST_EQ(loop.kv_pool().config().reserved_max_pages, 32);
        SEPPIA_TEST_EQ(rt.max_ctx_tokens(), 512);
        const std::vector<int32_t> max_p(511, 7);
        const GenerateStats gs = loop.generate(Prompt{.ids = max_p}, 1, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(gs.generated_tokens, 1);
        const std::vector<int32_t> too_long(512, 7);
        SEPPIA_TEST_THROWS((void)loop.generate(Prompt{.ids = too_long}, 1, Sampling{}, {}, {}),
                           std::invalid_argument);
        loop.kv_pool().verify_invariants();
    }

    {
        auto seal_spec = make_m2_spec(2, 64);
        seal_spec.branch_mode = models::BranchMode::checkpointed;
        seal_spec.checkpoint_slots = 1;
        FakeBatchRuntime rt(seal_spec, 1024);
        rt.kv_format_override = kv::Format::seal3;
        rt.init_batch_pool({2, 64, 64, 1, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 128});
        const int max_prompt = plan::max_prompt_tokens(
            rt.max_ctx_tokens(), loop.kv_pool().config().reserved_max_pages,
            loop.kv_pool().config().page_tokens, rt.kv_format(), seal_spec.checkpoint_slots > 0);
        const int usable_ctx = max_prompt + 1;
        SEPPIA_TEST_EQ(usable_ctx, (64 - 15) * 16);
        const std::vector<int32_t> exact_max_minus_1(static_cast<std::size_t>(usable_ctx - 1), 9);
        const GenerateStats ok =
            loop.generate(Prompt{.ids = exact_max_minus_1}, 1, Sampling{}, {}, {});
        SEPPIA_TEST_EQ(ok.generated_tokens, 1);
        const std::vector<int32_t> exact_max(static_cast<std::size_t>(usable_ctx), 9);
        SEPPIA_TEST_THROWS((void)loop.generate(Prompt{.ids = exact_max}, 1, Sampling{}, {}, {}),
                           std::invalid_argument);
        loop.kv_pool().verify_invariants();
    }
}

void test_m2_single_slot_exception_isolation_and_control_fairness() {
    auto make_m2_spec = [](int max_slots, int pages) {
        return models::BatchSpec{
            .branch_mode = models::BranchMode::any_page,
            .page_tokens = 16,
            .min_prefix_align_tokens = 16,
            .max_slots = max_slots,
            .recommended_max_slots = max_slots,
            .max_kv_pages = pages,
            .mapped_kv_pages = pages,
        };
    };
    {
        FakeBatchRuntime rt(make_m2_spec(2, 64), 1024);
        rt.init_batch_pool({2, 64, 64, 0, 0});
        std::atomic<bool> threw_once{false};
        rt.on_prefill = [&](const models::PrefillRequest& req) {
            if (!req.tokens.empty() && req.tokens[0] == 9999 &&
                !threw_once.exchange(true, std::memory_order_acq_rel)) {
                throw std::runtime_error("injected non-fatal single-slot prefill error");
            }
        };
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 32});
        const std::vector<int32_t> bad_p(32, 9999);
        const std::vector<int32_t> good_p(32, 123);
        auto f_bad = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = bad_p}, 4, Sampling{}, {}, {});
        });
        auto f_good = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = good_p}, 4, Sampling{}, {}, {});
        });
        SEPPIA_TEST_THROWS((void)f_bad.get(), std::runtime_error);
        const GenerateStats good_res = f_good.get();
        SEPPIA_TEST_EQ(good_res.generated_tokens, 4);
        SEPPIA_TEST_CHECK(loop.is_healthy());
        loop.kv_pool().verify_invariants();
    }

    {
        FakeBatchRuntime rt(make_m2_spec(1, 32), 512);
        rt.init_batch_pool({1, 32, 32, 0, 0});
        engine::Loop loop(rt, nullptr, nullptr, {.prefill_chunk_tokens = 32});
        const std::vector<int32_t> p(32, 42);
        auto f1 = std::async(std::launch::async, [&] {
            return loop.generate(Prompt{.ids = p}, 4, Sampling{}, {}, {});
        });
        auto f2 = std::async(std::launch::async, [&] {
            loop.clear_caches(tier::TierMask::l1_vram);
        });
        SEPPIA_TEST_EQ(f1.get().generated_tokens, 4);
        f2.get();
        loop.kv_pool().verify_invariants();
    }
}

void test_elastic_vmm_shrinks_without_degraded_cache_and_preserves_prefix() {
    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> out(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) out[static_cast<std::size_t>(i)] = base + i;
        return out;
    };
    const auto sink = [](std::span<const int32_t>) { return true; };

    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::any_page;
    spec.page_tokens = 16;
    spec.min_prefix_align_tokens = 16;
    spec.max_slots = 2;
    spec.recommended_max_slots = 2;
    spec.max_kv_pages = 256;
    spec.mapped_kv_pages = 16;
    spec.checkpoint_slots = 0;

    FakeBatchRuntime runtime(spec, 4096);
    runtime.kv_format_override = kv::Format::fp8;
    runtime.init_batch_pool({2, 256, 16, 0, 0});
    runtime.elastic_state_override = models::ElasticCacheState{256, 256, 0};

    std::mutex ev_mu;
    std::condition_variable ev_cv;
    int shrink_events = 0;
    runtime.on_shrink_kv = [&](int) {
        {
            std::lock_guard<std::mutex> lk(ev_mu);
            ++shrink_events;
        }
        ev_cv.notify_all();
    };

    const auto base_tp = std::chrono::steady_clock::now();
    std::atomic<int64_t> fake_ms{0};
    engine::ClockFn clock = [&] {
        return base_tp + std::chrono::milliseconds(fake_ms.load(std::memory_order_acquire));
    };

    engine::LoopConfig cfg{.prefill_chunk_tokens = 256,
                           .min_park_tokens = 64,
                           .idle_vmm_reclaim_ms = 20};
    engine::Loop loop(runtime, nullptr, nullptr, cfg, {}, clock);

    const std::vector<int32_t> big = make_seq(1000, 1024);
    (void)loop.generate(Prompt{.ids = big}, 4, Sampling{}, {}, sink);
    const int grown_pages = runtime.batch_spec().mapped_kv_pages;
    SEPPIA_TEST_CHECK(grown_pages > 16);

    std::vector<int32_t> big_followup = big;
    big_followup.push_back(99999);
    const GenerateStats g_reuse = loop.generate(Prompt{.ids = big_followup}, 2, Sampling{}, {}, sink);
    SEPPIA_TEST_EQ(g_reuse.reuse, ReuseMode::extend);
    SEPPIA_TEST_CHECK(g_reuse.reused_tokens >= 1024);

    loop.clear_caches(tier::TierMask::none);
    fake_ms.store(100, std::memory_order_release);
    loop.clear_caches(tier::TierMask::none);
    {
        std::unique_lock<std::mutex> lk(ev_mu);
        SEPPIA_TEST_CHECK(
            ev_cv.wait_for(lk, std::chrono::seconds(2), [&] { return shrink_events >= 1; }));
    }
    loop.clear_caches(tier::TierMask::none);
    SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 16);
    SEPPIA_TEST_CHECK(runtime.shrink_kv_pages_calls.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_CHECK(runtime.shrink_release_to_driver_calls.load(std::memory_order_acquire) >= 1);

    (void)loop.generate(Prompt{.ids = big}, 4, Sampling{}, {}, sink);
    SEPPIA_TEST_CHECK(runtime.batch_spec().mapped_kv_pages > 16);
    const int release_before = runtime.shrink_release_to_driver_calls.load(std::memory_order_acquire);
    const int clear_before = runtime.clear_caches_calls.load(std::memory_order_acquire);
    loop.clear_caches(tier::TierMask::l1_vram);
    SEPPIA_TEST_EQ(runtime.batch_spec().mapped_kv_pages, 16);
    SEPPIA_TEST_CHECK(runtime.shrink_release_to_driver_calls.load(std::memory_order_acquire) >
                      release_before);
    SEPPIA_TEST_EQ(runtime.clear_caches_calls.load(std::memory_order_acquire), clear_before);
    loop.kv_pool().verify_invariants();
}

void test_loop_lora_swap_reserves_one_context() {
    FakeBatchRuntime runtime({.branch_mode = models::BranchMode::any_page,
                              .page_tokens = 16,
                              .min_prefix_align_tokens = 16,
                              .max_slots = 1,
                              .recommended_max_slots = 1,
                              .max_kv_pages = 4096,
                              .mapped_kv_pages = 4});
    runtime.init_batch_pool({1, 4096, 4, 0, 0});
    runtime.can_set_loras = true;
    engine::LoopConfig config{};
    config.kv_layout = gpu::KvFormatFootprint::layered(16, 2, 30, 20);
    engine::Loop loop(runtime, nullptr, nullptr, config);
    const int context_pages = math::ceil_div(runtime.max_ctx_tokens(), 16);
    SEPPIA_TEST_CHECK(context_pages > 4 && context_pages < 4096);
    SEPPIA_TEST_CHECK(loop.set_loras({}, {}));
    SEPPIA_TEST_EQ(runtime.reserved_vram_bytes, static_cast<std::size_t>(context_pages - 4) * 100);
    runtime.elastic_state_override = models::ElasticCacheState{8, 64, 0};
    SEPPIA_TEST_CHECK(loop.set_loras({}, {}));
    SEPPIA_TEST_EQ(runtime.reserved_vram_bytes, std::size_t{0});
}

void test_loop_dynamic_lora() {
    for (const uint64_t tenant : {uint64_t{0}, uint64_t{2}, ~uint64_t{0}}) {
        SEPPIA_TEST_EQ(tier::lora_tenant_ns(tenant, 0), tenant);
        SEPPIA_TEST_CHECK(tier::lora_tenant_ns(tenant, 11) != tenant);
        SEPPIA_TEST_CHECK(tier::lora_tenant_ns(tenant, 11) != tier::lora_tenant_ns(tenant, 22));
        SEPPIA_TEST_CHECK(tier::lora_tenant_ns(tenant, 11) != tier::lora_tenant_ns(tenant + 3, 11));
    }
    for (const auto branch : {models::BranchMode::any_page, models::BranchMode::checkpointed}) {
        const int checkpoints = branch == models::BranchMode::checkpointed ? 4 : 0;
        FakeBatchRuntime runtime({.branch_mode = branch,
                                  .page_tokens = 16,
                                  .min_prefix_align_tokens = 16,
                                  .max_slots = 3,
                                  .recommended_max_slots = 3,
                                  .max_kv_pages = 24,
                                  .mapped_kv_pages = 24,
                                  .checkpoint_slots = checkpoints});
        runtime.init_batch_pool({3, 24, 24, checkpoints, 0});
        engine::Loop loop(runtime, nullptr, nullptr, engine::LoopConfig{
                              .prefill_chunk_tokens = 64, .default_lora = 1, .lora_keys = {11, 22}});
        const auto run = [&](const std::vector<int32_t>& ids, std::optional<int32_t> lora, int max_new) {
            Sampling sampling{};
            sampling.seed = static_cast<uint64_t>(lora.value_or(1) + 1);
            return loop.generate(Prompt{.ids = ids, .lora = lora}, max_new, sampling, {},
                                 [](std::span<const int32_t>) { return true; });
        };
        std::vector<int32_t> shared(64, 7);
        (void)loop.warm_prefix(shared);
        for (const int32_t lora : {0, -1}) SEPPIA_TEST_EQ(run(shared, lora, 2).reused_tokens, 0);
        shared.push_back(8);
        for (const auto lora : {std::optional<int32_t>{}, std::optional{-1}, std::optional{0}}) {
            SEPPIA_TEST_CHECK(run(shared, lora, 2).reused_tokens >= 48);
        }

        SEPPIA_TEST_CHECK(!loop.set_loras({}, {}));
        runtime.can_set_loras = true;
        std::vector<int32_t> talk(40, 9);
        (void)loop.generate(Prompt{.ids = talk, .lora = -1}, 2, Sampling{}, {},
                            [&](std::span<const int32_t> tokens) {
                                talk.insert(talk.end(), tokens.begin(), tokens.end());
                                return true;
                            });
        talk.push_back(5);
        SEPPIA_TEST_CHECK(loop.set_loras({}, {22, 33}));
        SEPPIA_TEST_CHECK(run(talk, -1, 2).reuse == ReuseMode::extend);
        SEPPIA_TEST_CHECK(run(shared, 0, 2).reused_tokens >= 48);
        SEPPIA_TEST_CHECK(run(shared, -1, 2).reused_tokens >= 48);
        SEPPIA_TEST_EQ(run(shared, 1, 2).reused_tokens, 0);

        loop.clear_caches();
        int wrong_binding = 0;
        std::map<int32_t, int32_t> wanted;
        runtime.on_set_slot_modifiers = [&](int32_t slot_id, const Sampling& sampling,
                                            std::span<const int32_t>) {
            wanted[slot_id] = static_cast<int32_t>(*sampling.seed) - 1;
        };
        const auto check = [&](int32_t slot_id) {
            wrong_binding += runtime.slot_loras.at(slot_id) != wanted.at(slot_id);
        };
        runtime.on_step_batch = [&](const models::BatchRequest& req) {
            for (const auto& slot : req.slots.first(static_cast<std::size_t>(req.active_slots))) {
                check(slot.slot_id);
            }
        };
        runtime.on_prefill = [&](const models::PrefillRequest& req) { check(req.slot_id); };
        runtime.on_prefill_batch = [&](std::span<const models::PrefillRequest> reqs,
                                       std::span<models::PrefillResult>) {
            for (const auto& req : reqs) check(req.slot_id);
        };
        std::barrier start(3);
        std::vector<std::thread> clients;
        for (const int32_t lora : {-1, 0, 1}) {
            clients.emplace_back([&, lora] {
                start.arrive_and_wait();
                const std::vector<int32_t> ids(40, 100 * (lora + 2));
                SEPPIA_TEST_EQ(run(ids, lora, 200).generated_tokens, 200);
            });
        }
        for (std::thread& client : clients) client.join();
        SEPPIA_TEST_CHECK(loop.stats().preemptions > 0);
        SEPPIA_TEST_EQ(wrong_binding, 0);
    }
}

}  // namespace

int main() {
    return seppia::test::run("engine_loop", [] {
        test_loop_required_pages_after_denial();
        test_select_head_path_crossover();
        test_plan_pure_functions();
        test_plan_pool_24g_and_32g_qwen4_footprints();
        test_one_active_slot_checkpoint_reuse();
        test_suffix_ram_clamp_preserves_checkpoint_budget();
        test_plan_pool_kv_grow_batch_slots_and_solo_checkpoints();
        test_init_runtime_pool_single_shot_no_poison();
        test_loop_concurrent_c8_and_spec_verify();
        test_loop_slot_error_isolation_and_preemption();
        test_loop_checkpoint_warm_and_clear_caches();
        test_loop_sequential_shared_prefix_solo_and_paged_spec();
        test_loop_dormant_constraint_and_idle_slot0_extend();
        test_loop_3tier_warm_bg_park_force_park_and_restart();
        test_loop_disk_park_slot_state_stands_at_parked_length();
        test_loop_min_checkpoint_gate();
        test_loop_host_ram_demotion_and_no_periodic_thrash();
        test_batch_draft_overlap_cancel_safety();
        test_batch_draft_waits_for_slot0_prompt_ingest();
        test_packed_burst_prefill_scheduling();
        test_packed_burst_midburst_cancel_and_kv_pressure();
        test_loop_constrained_slot_disables_batch_draft();
        test_thinking_budget_single_step_close_no_slot_nuke();
        test_vram_budget_post_load_pool_cap_sweep();
        test_loop_namespace_isolation_matrix();
        test_loop_l123_host_spill_disk_restore_and_restart();
        test_loop_l123_concurrent_tsan();
        test_loop_terminal_finish_callback_false_matrix();
        test_checkpoint_save_rollback();
        test_loop_checkpoint_all_kv_formats();
        test_loop_want_logprobs_without_top_k();
        test_loop_spec_gate_warm_hysteresis_and_request_reset();
        test_loop_spec_gate_concurrent_slot_isolation();
        test_loop_spec_gate_confidence_early_stop_cutoff();
        test_loop_spec_gate_noisy_probe_confirm_with_clock();
        test_loop_solo_spec_policy_pause_and_paged_run2_renewal();
        test_loop_admit_error_isolation_raii_and_tier_restore_fallback();
        test_loop_tier_restore_kv_grow_budget();
        test_restore_target_epochs();
        test_loop_restore_boundaries();
        test_loop_split_classification_dedup_mod16_and_mid_ladder();
        test_worker_ready_context();
        test_loop_host_and_disk_async_bg_park_and_fast_stop();
        test_solo_verify_bucket_near_context_end();
        test_loop_seal_elastic_vmm_no_prompt_end_ckpt_self_evict_or_park();
        test_loop_two_conversations_exceed_kv_pool_no_livelock();
        test_loop_decode_preemption_monotonic_progress_and_cancel();
        test_checkpoint_idle_park_and_supersede_matrix();
        test_idle_reclaim_zero_disabled_and_partial_park_abort();
        test_tier_evict_and_replace_detaches_kv_pool();
        test_plan_pool_ranks_active_before_extra_checkpoints();
        test_park_pressure_turn_two();
        test_loop_turn2_no_redundant_idle_ckpt_park_or_cross_slot_fence();
        test_spilled_prefill_ladder_cartesian_matrix();
        test_spill_mode_prefill_budget_gating();
        test_wave_r2_kv_integrity_vision_shrink_and_tight_budget();
        test_wave_r4_device_error_health_cancel_restore_and_max_active_slots();
        test_r6b_round_h_and_wants_logprobs_ssot();
        test_r6b_forced_tokens_and_warm_prefix_and_handoff_modifiers();
        test_r6b_bonus_token_resample_no_reprefill_and_resync_unwind();
        test_loop_cache_prompt_false_invariants_and_boundaries();
        test_loop_cache_prompt_mixed_12thread_tsan();
        test_loop_seal_elastic_vmm_keeps_split_ckpts_of_running_request();
        test_loan_before_enqueue_race();
        test_tight_vram_checkpoint_slots_bind_pool_never_throws();
        test_issue568_idle_and_vision_reclaim_strict_proof();
        test_issue567_parked_gauge_all_6_exits_double_preempt_and_tsan();
        test_issue604_can_admit_incoming_ratio();
        test_issue604_no_lookahead_zero_thrash_under_exhausted();
        test_issue604_idle_slot0_followup_exhausted_no_silent_zero_token_ctx_limit();
        test_issue604_hol_cancel_compaction();
        test_issue604_loop_stop_cancels_active();
        test_issue604_loop_stop_concurrent_no_uaf();
        test_issue604_loop_stop_unblocks_bg_park();
        test_issue604_loop_stop_invalidate_kv_pages_throw_no_terminate();
        test_issue604_idle_slot0_elastic_vmm_pinned_ckpt_fallback_to_admit_one();
        test_g17_forced_close_vs_grammar_async_tsan();
        test_m2_reconcile_post_capture_and_max_prompt_tokens();
        test_m2_single_slot_exception_isolation_and_control_fairness();
        test_elastic_vmm_shrinks_without_degraded_cache_and_preserves_prefix();
        test_loop_lora_swap_reserves_one_context();
        test_loop_dynamic_lora();
    });
}
