#include "contract_runtime.h"

#include "vision/image.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace seppia::test {
namespace {

LiveStats init_contract_stats(const ContractConfig& cfg) {
    LiveStats st = cfg.initial_stats;
    if (st.model_id.empty()) st.model_id = cfg.model_id;
    if (st.gpu_name.empty()) st.gpu_name = "CPU ContractRuntime";
    if (st.gpu_cc == 0) st.gpu_cc = 89;
    if (st.gpu_sms == 0) st.gpu_sms = 128;
    if (st.vram_total_bytes == 0) st.vram_total_bytes = std::size_t{24} << 30;
    if (st.vram_used_bytes == 0) st.vram_used_bytes = std::size_t{12} << 30;
    if (st.ready_s <= 0.0) st.ready_s = 0.05;
    if (st.precision_name.empty()) st.precision_name = "int8+nvfp4+k8v4";
    if (st.dense_summary.empty()) st.dense_summary = "int8";
    if (st.kv_bytes == 0) {
        st.kv_bytes = kv::total_bytes(st.kv_format, cfg.max_ctx_tokens, ModelConfig::inkling2_mini());
    }
    st.max_ctx_tokens = cfg.max_ctx_tokens;
    if (st.prefill_chunk_tokens == 0) st.prefill_chunk_tokens = 2048;
    st.has_vision = cfg.has_vision;
    st.batch_size_max = std::max(1, cfg.max_batch);
    if (!st.parking.host.has_value()) st.parking.host = tier::Usage{0, 0, std::size_t{16} << 30};
    return st;
}

engine::LoopConfig make_loop_cfg(const ContractConfig& cfg) {
    engine::LoopConfig lc{};
    lc.prefill_chunk_tokens =
        cfg.initial_stats.prefill_chunk_tokens > 0 ? cfg.initial_stats.prefill_chunk_tokens : 2048;
    lc.idle_vmm_reclaim_ms = 0;
    lc.lora_keys = {1, 2, 3, 4};
    return lc;
}

}  // namespace

ContractRuntime::ContractRuntime(const ContractConfig& cfg) : opt_(cfg) {
    cfg_ = ModelConfig::inkling2_mini();
    const int page_toks = std::max(1, (cfg.max_ctx_tokens + 65535) / 65536);
    const int max_pages = std::max(64, (cfg.max_ctx_tokens + page_toks - 1) / page_toks + 64);
    info_.config = &cfg_;
    info_.facts = facts_;
    info_.paths = paths_;
    info_.edit_plan = &edit_;
    info_.resolved_policy = &policy_;
    info_.model_hash = 0xC0472AC7ULL;
    info_.family_name = "contract";
    info_.default_model_id = opt_.model_id;
    info_.caps.has_runtime = true;
    info_.caps.supports_logprobs = true;
    info_.vocab_size = cfg_.vocab_size;
    info_.logits_row_stride = cfg_.vocab_size;
    info_.max_ctx_tokens = opt_.max_ctx_tokens;
    info_.kv_format = kv::Format::k8v4;
    info_.has_vision = opt_.has_vision;
    info_.vision_grid = opt_.vision_grid;
    info_.supports_sliced_vision = opt_.supports_sliced_vision;
    info_.verify_widths = widths_;
    info_.batch_spec.page_tokens = page_toks;
    info_.batch_spec.min_prefix_align_tokens = page_toks;
    info_.batch_spec.max_slots = std::max(1, std::max(cfg.max_batch_slots, cfg.max_batch));
    info_.batch_spec.max_kv_pages = max_pages;
    info_.batch_spec.mapped_kv_pages = max_pages;
    info_.batch_spec.checkpoint_slots = 4;
    slot_loras_.assign(static_cast<std::size_t>(info_.batch_spec.max_slots), k_no_lora);
}

ContractRuntime::CancelScope::CancelScope(ContractRuntime& rt, CancelToken c)
    : rt_(&rt), id_(rt.add_cancel(c)) {}

ContractRuntime::CancelScope::~CancelScope() noexcept {
    if (rt_ != nullptr && id_ != 0) rt_->remove_cancel(id_);
}

uint64_t ContractRuntime::add_cancel(CancelToken c) {
    if (c.reason == nullptr) return 0;
    std::lock_guard lk(delay_mu_);
    const uint64_t id = next_cancel_id_++;
    active_cancels_.push_back(ActiveCancel{id, c});
    return id;
}

void ContractRuntime::remove_cancel(uint64_t id) noexcept {
    {
        std::lock_guard lk(delay_mu_);
        for (std::size_t i = 0; i < active_cancels_.size(); ++i) {
            if (active_cancels_[i].id == id) {
                active_cancels_.erase(active_cancels_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
    }
    delay_cv_.notify_all();
}

void ContractRuntime::stop_waits() noexcept { stopping_.store(true, std::memory_order_release); delay_cv_.notify_all(); }
int ContractRuntime::resize_kv(const models::KvResizeRequest& req) {
    auto& spec = info_.batch_spec;
    if (req.mode == models::KvResizeMode::grow) {
        spec.mapped_kv_pages =
            std::min(spec.max_kv_pages, std::max(spec.mapped_kv_pages, req.target_pages));
    } else if (req.mode == models::KvResizeMode::shrink) {
        spec.mapped_kv_pages = std::max(0, std::min(spec.mapped_kv_pages, req.target_pages));
    } else if (req.mode == models::KvResizeMode::clamp_ctx) {
        opt_.max_ctx_tokens = std::max(1, std::min(opt_.max_ctx_tokens, req.max_ctx_tokens));
        info_.max_ctx_tokens = opt_.max_ctx_tokens;
        const int pt = std::max(1, spec.page_tokens);
        const int new_max_pages =
            std::max(1, (opt_.max_ctx_tokens + pt - 1) / pt + std::max(0, req.tail_pages));
        if (spec.max_kv_pages > new_max_pages) spec.max_kv_pages = new_max_pages;
        if (spec.mapped_kv_pages > spec.max_kv_pages) spec.mapped_kv_pages = spec.max_kv_pages;
    }
    return spec.mapped_kv_pages;
}

bool ContractRuntime::wait_cancellable(double delay_s, CancelToken cancel) {
    if (delay_s <= 0.0) return !cancel.is_requested();
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(delay_s));
    std::unique_lock lk(delay_mu_);
    while (!cancel.is_requested() && !stopping_.load(std::memory_order_acquire)) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        delay_cv_.wait_for(lk, std::min<std::chrono::steady_clock::duration>(deadline - now, std::chrono::milliseconds(2)),
                           [&] { return cancel.is_requested() || stopping_.load(std::memory_order_acquire); });
    }
    return !cancel.is_requested() && !stopping_.load(std::memory_order_acquire);
}

nn::SlotSample ContractRuntime::make_sample(const nn::SlotSampling& s) {
    nn::SlotSample out{};
    out.token_id = s.forced_token_id >= 0 ? s.forced_token_id
                                          : (opt_.default_tokens.empty() ? 1 : opt_.default_tokens.front());
    if (nn::wants_logprobs(s)) {
        if (opt_.logprob_fn) out.logprob = opt_.logprob_fn(out.token_id, s.logprobs_top_k);
        else {
            TokenLogprob lp{};
            lp.token_id = out.token_id;
            lp.logprob = -0.25f;
            for (int a = 0; a < std::min(2, std::max(0, s.logprobs_top_k)); ++a)
                lp.top.push_back(TokenLogprob::Alt{(out.token_id + a) % 1000, -0.25f - 1.25f * a});
            out.logprob = std::move(lp);
        }
    }
    return out;
}

void ContractRuntime::prefill(std::span<const models::PrefillRequest> reqs,
                              std::span<models::PrefillOut> out, spec::Drafter*) {
    in_prefill_.store(true, std::memory_order_release);
    struct ClearGuard { std::atomic<bool>& f; ~ClearGuard() noexcept { f.store(false, std::memory_order_release); } } g{in_prefill_};
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        if (opt_.on_prefill_start) opt_.on_prefill_start();
        if (opt_.on_slot_run) {
            opt_.on_slot_run(slot_loras_.at(static_cast<std::size_t>(reqs[i].slot_id)),
                             reqs[i].tokens.back());
        }
        const bool ok = wait_cancellable(opt_.prefill_delay_s, reqs[i].cancel);
        out[i] = models::PrefillOut{&dummy_logit_, ok ? static_cast<int>(reqs[i].tokens.size()) : 0, !ok};
    }
}

bool ContractRuntime::wait_decode_delay() {
    if (opt_.token_delay_s <= 0.0) return !stopping_.load(std::memory_order_acquire);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(opt_.token_delay_s));
    std::unique_lock lk(delay_mu_);
    auto any_cancel = [&]() noexcept {
        for (const ActiveCancel& ac : active_cancels_) {
            if (ac.token.is_requested()) return true;
        }
        return false;
    };
    while (!stopping_.load(std::memory_order_acquire) && !any_cancel()) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        delay_cv_.wait_for(lk,
                           std::min<std::chrono::steady_clock::duration>(
                               deadline - now, std::chrono::milliseconds(2)),
                           [&] { return stopping_.load(std::memory_order_acquire) || any_cancel(); });
    }
    return !stopping_.load(std::memory_order_acquire) && !any_cancel();
}

nn::SlotSample ContractRuntime::sample_logits(const models::SampleRequest& req) {
    (void)wait_decode_delay();
    return make_sample(req.sampling);
}

nn::BatchOut ContractRuntime::step_batch(const nn::BatchRequest& req) {
    (void)wait_decode_delay();
    batch_tokens_.clear();
    batch_errors_.clear();
    batch_logprobs_.clear();
    if (opt_.on_slot_run) {
        for (const auto& slot : req.slots.first(static_cast<std::size_t>(req.active_slots))) {
            opt_.on_slot_run(slot_loras_.at(static_cast<std::size_t>(slot.slot_id)), slot.token_id);
        }
    }
    bool any_lp = false;
    for (std::size_t i = 0; i < req.slots.size(); ++i) {
        const nn::SlotSampling sp = i < req.sampling.size() ? req.sampling[i] : nn::SlotSampling{};
        const auto s = make_sample(sp);
        batch_tokens_.push_back(s.token_id);
        batch_errors_.push_back(s.error);
        if (s.logprob.has_value()) {
            any_lp = true;
            batch_logprobs_.push_back(*s.logprob);
        } else {
            batch_logprobs_.push_back(TokenLogprob{s.token_id, 0.0f, {}});
        }
    }
    nn::BatchOut res{};
    res.sampled_tokens = batch_tokens_;
    res.slot_errors = batch_errors_;
    if (any_lp) res.logprobs = batch_logprobs_;
    return res;
}

ContractEngine::ContractEngine(ContractConfig config, tier::Store* store,
                               std::unique_ptr<engine::LoopDevice> device)
    : config_(std::move(config)),
      runtime_(std::make_unique<ContractRuntime>(config_)),
      loop_(std::make_unique<engine::Loop>(*runtime_, nullptr, store, make_loop_cfg(config_),
                                           std::move(device))),
      stats_(init_contract_stats(config_)), max_batch_limit_(std::max(1, config_.max_batch)) {
    device_index_ = config_.device_index;
    if (config_.chunk_tokens <= 0) config_.chunk_tokens = 1;
}
ContractEngine::~ContractEngine() {
    if (runtime_) runtime_->stop_waits();
    if (loop_) loop_->stop();
}

std::size_t ContractEngine::resident_vram_bytes() const noexcept {
    std::lock_guard lk(mu_);
    return parked_ ? 0 : (config_.resident_vram_bytes > 0 ? config_.resident_vram_bytes : stats_.vram_used_bytes);
}
bool ContractEngine::can_sleep_to_ram() const noexcept {
    std::lock_guard lk(mu_);
    return config_.supports_ram_park;
}
bool ContractEngine::sleep_to_ram(std::size_t) {
    std::lock_guard lk(mu_);
    if (!config_.supports_ram_park) return false;
    if (!parked_) { parked_ = true; ++sleep_count_; }
    return true;
}
bool ContractEngine::wake_from_ram() {
    std::lock_guard lk(mu_);
    if (parked_) { parked_ = false; ++wake_count_; }
    return true;
}
bool ContractEngine::is_parked() const noexcept { std::lock_guard lk(mu_); return parked_; }

void ContractEngine::clear_caches(tier::TierMask mask) {
    loop_->clear_caches(mask);
    std::lock_guard lk(mu_);
    if (tier::has_tier(mask, tier::TierMask::l1_vram)) stats_.used_ctx_tokens = 0;
    if (tier::has_tier(mask, tier::TierMask::l2_ram) && stats_.parking.host.has_value()) {
        stats_.parking.host->slots_used = 0; stats_.parking.host->used_bytes = 0;
    }
    if (tier::has_tier(mask, tier::TierMask::l3_disk) && stats_.parking.disk.has_value()) {
        stats_.parking.disk->slots_used = 0; stats_.parking.disk->used_bytes = 0;
    }
    last_clear_mask_ = mask; ++clear_cache_count_;
}

bool ContractEngine::set_max_batch_limit(int max_batch) noexcept {
    std::lock_guard lk(mu_);
    if (max_batch < 1 || max_batch > std::max(1, config_.max_batch)) return false;
    max_batch_limit_ = max_batch; stats_.batch_size_max = max_batch;
    (void)loop_->set_max_active_slots(max_batch);
    return true;
}

LiveStats ContractEngine::live_stats() const {
    const engine::LoopStats ls = loop_->stats();
    std::lock_guard lk(mu_);
    LiveStats out = stats_;
    out.used_ctx_tokens = ls.used_ctx_tokens;
    out.live_prefill_tok_s = ls.live_prefill_tok_s > 0.0 ? ls.live_prefill_tok_s : (runtime_->in_prefill() ? 100.0 : 0.0);
    out.live_decode_tok_s = ls.live_decode_tok_s > 0.0 ? ls.live_decode_tok_s : (runtime_->in_decode() ? 100.0 : 0.0);
    return out;
}

GenerateStats ContractEngine::generate(const Prompt& prompt, int max_new_tokens,
                                       const Sampling& sampling, std::span<const int32_t> stop_ids,
                                       TokenStream& stream, CancelToken cancel) {
    int img_tokens = 0;
    for (const PromptImage& img : prompt.images) img_tokens += vision::tokens(img.height_px, img.width_px, config_.vision_grid);
    std::size_t call_idx = 0;
    {
        std::lock_guard lk(mu_);
        call_idx = calls_.size();
        calls_.push_back(Call{std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()), max_new_tokens,
                              sampling, static_cast<int>(prompt.images.size()), img_tokens,
                              prompt.checkpoint_splits, prompt.checkpoint_split_count, prompt.tenant_ns,
                              prompt.cache_parkable, 0, FinishReason::stop, false, false, prompt.cache_prompt,
                              prompt.lora.value_or(k_no_lora)});
    }
    std::vector<int32_t> scripted =
        !sampling.forced.empty() ? std::vector<int32_t>(sampling.forced.begin(), sampling.forced.end())
                                 : (config_.responder ? config_.responder(prompt) : config_.default_tokens);
    Sampling loop_sampling = sampling;
    if (!config_.enforce_constraints) loop_sampling.constraint.reset();
    loop_sampling.forced = scripted;
    const int eff_max_new = scripted.empty() ? 0 : std::min(max_new_tokens, static_cast<int>(scripted.size()));
    ContractRuntime::CancelScope cancel_scope(*runtime_, cancel);
    struct DecodeScope { ContractRuntime& rt; ~DecodeScope() noexcept { rt.set_in_decode(false); } } dg{*runtime_};
    std::vector<int32_t> chunk_buf;
    int yielded = 0;
    struct ContractTokenStream final : TokenStream {
        ContractEngine& self;
        std::size_t call_idx = 0;
        int max_new_tokens = 0;
        CancelToken cancel{};
        TokenStream& inner;
        std::vector<int32_t>& chunk_buf;
        int& yielded;

        ContractTokenStream(ContractEngine& s, std::size_t idx, int max_new, CancelToken c,
                            TokenStream& out_stream, std::vector<int32_t>& buf, int& y)
            : self(s),
              call_idx(idx),
              max_new_tokens(max_new),
              cancel(c),
              inner(out_stream),
              chunk_buf(buf),
              yielded(y) {}

        bool flush() {
            if (chunk_buf.empty()) return true;
            const bool keep = inner.on_tokens(chunk_buf);
            chunk_buf.clear();
            return keep;
        }
        bool on_tokens(std::span<const int32_t> toks) override {
            yielded += static_cast<int>(toks.size());
            { std::lock_guard lk(self.mu_); self.calls_[call_idx].yielded_tokens = yielded; }
            if (self.config_.chunk_tokens <= 1) return inner.on_tokens(toks);
            chunk_buf.insert(chunk_buf.end(), toks.begin(), toks.end());
            return static_cast<int>(chunk_buf.size()) >= self.config_.chunk_tokens ? flush() : true;
        }
        void on_prefill(int reused, int created) override {
            inner.on_prefill(reused, created);
            if (max_new_tokens > 0 && !cancel.is_requested()) {
                self.runtime_->set_in_decode(true);
                if (self.config_.on_start) self.config_.on_start();
            }
        }
        void on_prefill_progress(int done, int total) override {
            inner.on_prefill_progress(done, total);
        }
        void on_token_logprobs(std::span<const TokenLogprob> lps) override {
            inner.on_token_logprobs(lps);
        }
    } contract_stream(*this, call_idx, max_new_tokens, cancel, stream, chunk_buf, yielded);
    GenerateStats st =
        loop_->generate(prompt, eff_max_new, loop_sampling, stop_ids, contract_stream, cancel);
    (void)contract_stream.flush();
    const int room = std::max(0, config_.max_ctx_tokens - static_cast<int>(prompt.ids.size()));
    if (st.finish == FinishReason::length && st.generated_tokens < max_new_tokens && st.generated_tokens < room) {
        st.finish = FinishReason::stop;
    }
    {
        std::lock_guard lk(mu_);
        calls_[call_idx].finish = st.finish;
        calls_[call_idx].cancelled = (st.finish == FinishReason::cancelled);
        calls_[call_idx].done = true;
        stats_.last_request = st;
    }
    return st;
}

}  // namespace seppia::test
