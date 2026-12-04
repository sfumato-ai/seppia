#include "models/inkling2/inkling2.h"

#include "core/cuda/check.h"
#include "core/cuda/graph.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "models/common/registry.h"
#include "models/common/suffix.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/dspark.h"
#include "models/inkling2/edit.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "models/inkling2/kernels/vision/vision.h"
#include "models/inkling2/state.h"
#include "models/inkling2/vision.h"
#include "models/inkling2/weights.h"
#include "nn/attn.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::edit {
namespace {

const float* resolve_ptr(const std::byte* base, std::size_t offset) noexcept {
    if (offset == k_no_offset) return nullptr;
    return reinterpret_cast<const float*>(base + offset);
}

void delete_device_buffer(void* p) { delete static_cast<cuda::DeviceBuffer*>(p); }

}

Plan load(const Settings& settings, Stream stream, const ModelConfig&) {
    const ParsedPlan parsed = parse(settings);
    Plan plan{};
    if (parsed.kind == Kind::none || parsed.blob.empty()) return plan;

    std::unique_ptr<void, void (*)(void*)> owner(new cuda::DeviceBuffer(parsed.blob.size()),
                                                 &delete_device_buffer);
    auto* buf = static_cast<cuda::DeviceBuffer*>(owner.get());
    buf->copy_from_host_async(parsed.blob.data(), parsed.blob.size(), stream);
    cuda::sync_setup(stream);

    const auto* base = static_cast<const std::byte*>(buf->data());
    constexpr std::size_t k_v = static_cast<std::size_t>(models::inkling2::k_visits);
    plan.attn.resize(k_v);
    plan.mlp.resize(k_v);
    auto populate = [&](const std::array<VisitOffsets, models::inkling2::k_visits>& src,
                        std::vector<Visit>& dst) {
        for (std::size_t v = 0; v < k_v; ++v) {
            dst[v].ablation_dir = resolve_ptr(base, src[v].ablation_dir_off);
            dst[v].ablation_detector = resolve_ptr(base, src[v].ablation_detector_off);
            dst[v].ablation_params = resolve_ptr(base, src[v].ablation_params_off);
            dst[v].steer_vec = resolve_ptr(base, src[v].steer_vec_off);
            dst[v].steer_alpha = src[v].steer_alpha;
            dst[v].ablation = src[v].ablation;
        }
    };

    plan.kind = parsed.kind;
    plan.hash = parsed.hash;
    populate(parsed.attn, plan.attn);
    populate(parsed.mlp, plan.mlp);
    plan.device_owner = std::move(owner);
    return plan;
}

}

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace blas = kernels::blas;
namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;
namespace moe = kernels::moe;

void append_proj_layout(std::vector<int>& out, bool full, bool single_input) {
    for (int s = 0; s < num_segs(full); ++s) {
        out.push_back(k_seg_begin[static_cast<std::size_t>(s)]);
        out.push_back(k_seg_begin[static_cast<std::size_t>(s + 1)]);
        out.push_back(single_input ? 0 : k_seg_input[static_cast<std::size_t>(s)]);
    }
}

dense::Mix make_mix_args(int m, const float* const* blocks, int nblocks, const float* base,
                         const float* write, const edit::Visit& visit, float* partial_out,
                         const float* queries, int q_count, const float* norm_w, void* out_bf16,
                         float* out_f32) noexcept {
    dense::Mix p{};
    p.blocks = nblocks > 0 ? blocks : nullptr;
    p.nblocks = nblocks;
    p.base = base;
    p.write = write;
    p.visit = write != nullptr ? visit : edit::Visit{};
    p.partial_out = partial_out;
    p.queries = queries;
    p.queries_count = q_count;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.m = m;
    return p;
}

int image_token_count(const PromptImage& img) {
    SEPPIA_CHECK(img.height_px > 0 && img.width_px > 0 && img.rgb != nullptr,
                 "inkling2: invalid PromptImage");
    const int rows = math::ceil_div(img.height_px, kernels::vision::k_tile);
    const int cols = math::ceil_div(img.width_px, kernels::vision::k_tile);
    return rows * cols;
}

struct ChunkImageSpan {
    const PromptImage* img = nullptr;
    int local_row = 0;
    int token_count = 0;
};

int choose_chunk_len(int chunk_pos0, int max_end, std::span<const PromptImage> images,
                     std::vector<ChunkImageSpan>& out_imgs) {
    out_imgs.clear();
    int end = max_end;
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (e <= chunk_pos0) continue;
        if (b < chunk_pos0 && e > chunk_pos0) {
            throw std::invalid_argument("inkling2: chunk starts inside a PromptImage");
        }
        if (b >= end) continue;
        if (e > end) {
            if (b == chunk_pos0) {
                throw std::runtime_error("inkling2: single PromptImage (" + std::to_string(n) +
                                         " tokens) exceeds prefill_chunk_tokens");
            }
            end = b;
            break;
        }
    }
    for (const PromptImage& img : images) {
        const int n = image_token_count(img);
        const int b = img.token_pos;
        const int e = b + n;
        if (b >= chunk_pos0 && e <= end) {
            out_imgs.push_back(ChunkImageSpan{&img, b - chunk_pos0, n});
        }
    }
    return end - chunk_pos0;
}

struct DensePart {
    int begin;
    int end;
    int input;
};

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

head::SamplingParams make_sampling_params(const Sampling& sampling) noexcept {
    head::SamplingParams p{};
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k.value_or(0);
    p.top_p = sampling.top_p;
    p.softcap = 0.0f;
    return p;
}

int pick_host_width(int draft_count, int rem_ctx, std::span<const int> verify_widths) noexcept {
    if (draft_count <= 0 || rem_ctx < 2 || verify_widths.empty()) return 1;
    const int want = std::min(draft_count + 1, rem_ctx);
    int chosen = 1;
    for (int w : verify_widths) {
        if (w > rem_ctx) break;
        chosen = w;
        if (w >= want) return w;
    }
    return chosen;
}

void hist_ptrs_for(const DecodeOut& out, const float* (&ptrs)[4]) noexcept {
    ptrs[0] = out.hist_k;
    ptrs[1] = out.hist_v;
    ptrs[2] = out.hist_attn;
    ptrs[3] = out.hist_mlp;
}

ctrl::VerifyRecord unpack_verify_record(const MappedControlBlock* host_blk,
                                        std::array<int32_t, 8>& round_tokens) noexcept {
    ctrl::VerifyRecord rec{};
    std::memcpy(&rec, &host_blk->verify_record, sizeof(rec));
    for (int i = 0; i < rec.accepted; ++i) {
        round_tokens[static_cast<std::size_t>(i)] = rec.drafts[i];
    }
    round_tokens[static_cast<std::size_t>(rec.accepted)] = rec.next;
    return rec;
}

FinishReason finish_reason_of(bool cancel, bool stop, bool len) noexcept {
    return cancel ? FinishReason::cancelled
           : stop ? FinishReason::stop
           : len  ? FinishReason::length
                  : FinishReason::ctx_limit;
}

struct TreeSpecRuntime {
    cuda::Graph verify_graph;
    cuda::Graph accept_graph;
    cuda::MappedHost record_host;
    cuda::DeviceBuffer dev_buf;
    bool verify_ready = false;
    bool accept_ready = false;
    const void* bound_prop = nullptr;

    int32_t* branch_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()); }
    int32_t* argmax_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()) + 4; }
    void* record_host_ptr() noexcept { return record_host.data(); }
    void* record_dev_ptr() const noexcept { return record_host.device_ptr(); }
    void reset_graphs() noexcept {
        verify_graph.reset();
        accept_graph.reset();
        verify_ready = false;
        accept_ready = false;
        bound_prop = nullptr;
    }
};

struct PrunedUnembed {
    cuda::DeviceBuffer index_buf;
    cuda::DeviceBuffer ws_buf;
    head::pruned::Index index{};
    head::pruned::Workspace ws{};
    weights::Dense unpadded_weights{};
    bool ready = false;

    void reset() noexcept {
        index_buf.reset();
        ws_buf.reset();
        index = {};
        ws = {};
        unpadded_weights = {};
        ready = false;
    }
};

class Inkling2Runtime final : public ModelRuntime {
  public:
    Inkling2Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
        : cfg_(cfg), edit_(std::move(edit_plan)) {
        if (cfg_.cap_ctx_tokens < 16) {
            throw std::invalid_argument("Inkling2Runtime: cap_ctx_tokens must be at least 16");
        }
        if (cfg_.max_ctx_tokens < 16 || cfg_.max_ctx_tokens > cfg_.cap_ctx_tokens) {
            throw std::invalid_argument("Inkling2Runtime: max_ctx_tokens out of range");
        }
        if (cfg_.model.hidden == 0) cfg_.model = ModelConfig::inkling2_mini();

        stream_ = cuda::OwnedStream::create();
        capture_stream_ = cuda::OwnedStream::create();

        weights_ = load_weights(cfg_.model_path, cfg_.policy, stream_.get());
        resolved_policy_ = weights_->resolved_policy;
        model_hash_ = weights_->model_hash;

        if (cfg_.profile.has_vision) {
            if (cfg_.vision_path.has_value()) {
                vision_ = std::make_unique<VisionEncoder>(*cfg_.vision_path, cfg_.facts,
                                                          cfg_.profile.precision.paths,
                                                          cfg_.profile.precision.vision,
                                                          stream_.get());
            } else if (has_vision_weights(cfg_.model_path)) {
                vision_ = std::make_unique<VisionEncoder>(cfg_.model_path, cfg_.facts,
                                                          cfg_.profile.precision.paths,
                                                          cfg_.profile.precision.vision,
                                                          stream_.get());
            }
        }

        state_ = make_state(cfg_.cap_ctx_tokens, cfg_.profile.precision.kv, stream_.get());

        init_segments();
        const int max_chunk = std::max(1, cfg_.profile.prefill_chunk_tokens);
        const int max_m = cfg_.enable_spec ? 8 : 1;
        const std::size_t prefill_scratch_bytes = measure_prefill_scratch(max_chunk);
        const std::size_t decode_scratch_bytes = measure_decode_scratch(max_m);

        scratch_ = ScratchArena::create(cfg_.facts, cfg_.profile, *state_, cfg_.enable_spec,
                                        prefill_scratch_bytes, decode_scratch_bytes, stream_.get());

        auto mapped = cuda::try_map(sizeof(MappedControlBlock));
        if (!mapped) throw std::runtime_error("Inkling2Runtime: failed to map control block");
        chain_host_ = std::move(*mapped);
        std::memset(chain_host_.data(), 0, sizeof(MappedControlBlock));

        chain_done_[0] = cuda::Event::create();
        chain_done_[1] = cuda::Event::create();

        width_enabled_ = {true, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec};
        step_has_history_ = {false, true, true, true};
        if (cfg_.enable_spec) {
            verify_widths_.assign(k_verify_widths.begin(), k_verify_widths.end());
        }

        const gpu::Paths& paths = cfg_.profile.precision.paths;
        auto& ps = perf::state();
        ps.decode_graph.hit(cfg_.use_cuda_graphs, "disabled by config", false);
        ps.l2_hints.hit(paths.l2_hints == gpu::L2HintMode::evict_first,
                        cfg_.facts.has_l2_evict_first ? "disabled by profile" : "requires sm_89+",
                        false);
        ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                                "heuristic cuBLASLt", false);
        ps.sliding_l2_split.hit(paths.sliding_prefill == gpu::SlidingPrefillPath::split_1024_l2,
                                "whole chunk", false);
        ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a, "bf16 dequant MMA",
                       false);

        cuda::sync_setup(stream_.get());
    }

    ~Inkling2Runtime() override {
        cuda::drain_teardown(stream_.get());
        verify_switch_graph_.reset();
        greedy_step1_graph_.reset();
        for (cuda::Graph& g : step_graphs_) g.reset();
        tree_spec_.reset_graphs();
        if (scratch_ != nullptr) scratch_->greedy_accept_graph.reset();
        pruned_unembed_.reset();
        scratch_.reset();
        state_.reset();
        vision_.reset();
        weights_.reset();
    }

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return resolved_policy_; }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "inkling2"; }
    int vocab_size() const noexcept override { return k_vocab_unpadded; }
    int max_ctx_tokens() const noexcept override { return cfg_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return state_->kv_format; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }

    bool has_width(int m) const noexcept override {
        const int slot = width_slot(m);
        return slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)];
    }

    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override {
        draft::SharedWeights sw{};
        if (weights_ != nullptr) {
            sw.embed = weights_->embed;
            sw.embed_norm_dev = weights_->embed_norm;
            sw.unembed = weights_->unembed;
        }
        return sw;
    }

    void bind_drafter(draft::Drafter* drafter) override {
        drafter_ = drafter;
        if (state_ != nullptr && state_->max_ctx_tokens > 0) {
            finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
        }
    }

    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override {
        SEPPIA_CHECK(fitted_ctx_tokens >= 16 && fitted_ctx_tokens <= cfg_.cap_ctx_tokens,
                     "Inkling2Runtime::finalize_ctx_and_graphs: fitted_ctx_tokens out of range");
        cfg_.max_ctx_tokens = fitted_ctx_tokens;
        if (pruned_unembed_.ready && fitted_ctx_tokens > state_->max_ctx_tokens) {
            pruned_unembed_.reset();
        }
        state_->map_ctx(fitted_ctx_tokens, stream_.get());
        scratch_->reset_counters(stream_.get());
        inkling2::reset_state(*state_, stream_.get());

        if (cfg_.use_pruned_unembed && !pruned_unembed_.ready &&
            weights_->unembed.data != nullptr && weights_->unembed.row_map == nullptr &&
            weights_->unembed.cols == head::pruned::k_hidden &&
            (weights_->unembed.format == weights::DenseFormat::int8 ||
             weights_->unembed.format == weights::DenseFormat::fp8 ||
             weights_->unembed.format == weights::DenseFormat::bf16)) {
            const int rows = std::min(weights_->unembed.rows, k_vocab_unpadded);
            const std::size_t idx_bytes = head::pruned::index_bytes(rows, k_hidden).total_bytes;
            const std::size_t ws_bytes =
                head::pruned::workspace_bytes(head::pruned::k_max_rows, rows);
            constexpr std::size_t k_pruned_headroom_bytes = std::size_t{128} << 20;
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (idx_bytes > 0 && ws_bytes > 0 &&
                free_bytes >= idx_bytes + ws_bytes + k_pruned_headroom_bytes) {
                pruned_unembed_.index_buf = cuda::DeviceBuffer(idx_bytes);
                pruned_unembed_.ws_buf = cuda::DeviceBuffer(ws_bytes);
                pruned_unembed_.index =
                    head::pruned::bind_index(pruned_unembed_.index_buf.data(), idx_bytes, rows,
                                             k_hidden);
                pruned_unembed_.ws =
                    head::pruned::Workspace{pruned_unembed_.ws_buf.data(), ws_bytes};
                pruned_unembed_.unpadded_weights = weights_->unembed;
                pruned_unembed_.unpadded_weights.rows = rows;
                head::pruned::build(pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                                    stream_.get());
                pruned_unembed_.ready = true;
            }
        }

        verify_switch_graph_.reset();
        has_verify_switch_ = false;
        greedy_step1_graph_.reset();
        scratch_->greedy_accept_graph.reset();
        scratch_->has_greedy_accept_graph = false;
        tree_spec_.reset_graphs();
        for (cuda::Graph& g : step_graphs_) g.reset();

        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());

        if (!cfg_.use_cuda_graphs) {
            perf::state().decode_graph.hit(false, "disabled by config", false);
            if (cfg_.enable_spec) perf::state().spec_graph.hit(false, "disabled by config", false);
            cuda::sync_setup(stream_.get());
            return;
        }

        const std::array<int32_t, 8> zero_toks{};
        for (int slot = 0; slot < 4; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            if (!width_enabled_[su]) continue;
            const int m = k_decode_widths[su];
            const bool hist = step_has_history_[su];
            const DecodeOut& out = scratch_->out(m);

            ctrl::set_step_inputs(zero_toks.data(), m, 0, scratch_->token_dev, scratch_->pos_dev,
                                  stream_.get());
            for (int warm = 0; warm < 2; ++warm) {
                run_decode(m, scratch_->pos_dev, hist, record_taps, stream_.get());
            }
            if (pruned_unembed_.ready) {
                head::pruned::argmax(out.xf, m, pruned_unembed_.unpadded_weights,
                                     pruned_unembed_.index, scratch_->sampled_dev,
                                     pruned_unembed_.ws, stream_.get());
            }
            cuda::sync_setup(stream_.get());

            step_graphs_[su].capture(stream_.get(), [&] {
                run_decode(m, scratch_->pos_dev, hist, record_taps, stream_.get());
            });
            step_graphs_[su].instantiate(stream_.get());

            if (slot == 0 && pruned_unembed_.ready) {
                greedy_step1_graph_.capture(stream_.get(), [&] {
                    run_decode(1, scratch_->pos_dev, hist, record_taps, stream_.get(), nullptr,
                               nullptr, false);
                    head::pruned::argmax(out.xf, 1, pruned_unembed_.unpadded_weights,
                                         pruned_unembed_.index, scratch_->sampled_dev,
                                         pruned_unembed_.ws, stream_.get());
                });
                greedy_step1_graph_.instantiate(stream_.get());
            }

            inkling2::reset_state(*state_, stream_.get());
            scratch_->reset_counters(stream_.get());
            cuda::sync_setup(stream_.get());
        }
        perf::state().decode_graph.hit(true);

        if (cfg_.enable_spec) {
#if CUDART_VERSION >= 12080
            const bool coop_blocks =
                (cfg_.profile.precision.paths.gates_router == gpu::GatesRouterPath::coop_grid);
            const bool has_cond = cfg_.facts.has_graph_conditionals;
            const bool has_draft = (drafter_ != nullptr);
            if (has_cond && !coop_blocks && has_draft) {
                const draft::Proposal fixed_prop = drafter_->proposal_buffers();
                if (fixed_prop.tokens_dev != nullptr && fixed_prop.max_tokens >= 1) {
                    SEPPIA_CHECK(!verify_widths_.empty(), "inkling2: empty verify_widths");
                    const ctrl::Widths widths = pack_verify_widths(verify_widths_);
                    const int max_d = std::min(fixed_prop.max_tokens, ctrl::k_max_draft_tokens);
                    auto* mapped_dev = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
                    verify_switch_graph_ = cuda::Graph::capture_switch(
                        capture_stream_.get(), stream_.get(), widths.n,
                        [&](Stream s, cuda::Graph::ConditionalHandle h) {
                            ctrl::verify_select(fixed_prop.confidences_dev, fixed_prop.tokens_dev,
                                                fixed_prop.count_dev, max_d,
                                                k_default_spec_threshold, widths,
                                                scratch_->token_dev, &mapped_dev->selected_width,
                                                static_cast<ctrl::ConditionalHandle>(h), s);
                        },
                        [&](Stream s, int branch_idx) {
                            const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                            ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                              scratch_->pos_dev, 0, m, s);
                            run_decode(m, scratch_->pos_dev, true, record_taps, s, nullptr,
                                       nullptr, false);
                        });
                    has_verify_switch_ = true;
                    perf::state().spec_graph.hit(true);

                    if ((drafter_->kind() == draft::Kind::dspark ||
                         drafter_->kind() == draft::Kind::hybrid) &&
                        has_width(2) && has_width(4) && has_width(8) &&
                        tree_spec_.record_host.data() != nullptr) {
                        auto* dspark = static_cast<draft::DeviceDrafter*>(drafter_);
                        const auto* tprop = dspark->tree_proposal_dev();
                        if (tprop != nullptr) {
                            for (int wm : {4, 8}) {
                                ctrl::set_step_inputs(zero_toks.data(), wm, 0, scratch_->token_dev,
                                                      scratch_->pos_dev, stream_.get());
                                run_decode(wm, scratch_->pos_dev, true, record_taps, stream_.get(),
                                           tprop->mask, tprop->pos_delta);
                            }
                            inkling2::reset_state(*state_, stream_.get());
                            scratch_->reset_counters(stream_.get());
                            cuda::sync_setup(stream_.get());

                            tree_spec_.verify_graph = cuda::Graph::capture_switch(
                                capture_stream_.get(), stream_.get(), 5,
                                [&](Stream s, cuda::Graph::ConditionalHandle h) {
                                    kernels::draft::tree_verify_select(
                                        tprop, scratch_->token_dev, &mapped_dev->selected_width,
                                        tree_spec_.branch_dev(), static_cast<uint64_t>(h), s);
                                },
                                [&](Stream s, int br) {
                                    const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                                    const bool tree = (br >= 3);
                                    ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                                      scratch_->pos_dev, 0, bm, s);
                                    run_decode(bm, scratch_->pos_dev, true, record_taps, s,
                                               tree ? tprop->mask : nullptr,
                                               tree ? tprop->pos_delta : nullptr, false);
                                });
                            tree_spec_.verify_ready = true;
                            tree_spec_.bound_prop = tprop;
                        }
                    }
                } else {
                    perf::state().spec_graph.hit(false, "drafter has no fixed proposal buffer",
                                                 false);
                }
            } else {
                const char* reason = !has_cond    ? "requires CUDA 12.8 graph conditionals"
                                     : coop_blocks ? "coop_grid incompatible with SWITCH"
                                                   : "drafter not bound";
                perf::state().spec_graph.hit(false, reason, false);
            }
#else
            perf::state().spec_graph.hit(false, "built without CUDA 12.8 headers", false);
#endif
        }

        inkling2::reset_state(*state_, stream_.get());
        scratch_->reset_counters(stream_.get());
        cuda::sync_setup(stream_.get());
    }

    void reset_state() override {
        inkling2::reset_state(*state_, stream_.get());
        scratch_->reset_counters(stream_.get());
    }

    void set_inputs(std::span<const int32_t> tokens, int position) override {
        const int m = static_cast<int>(tokens.size());
        SEPPIA_CHECK(has_width(m), "Inkling2Runtime::set_inputs: width not enabled");
        ctrl::set_step_inputs(tokens.data(), m, position, scratch_->token_dev, scratch_->pos_dev,
                              stream_.get());
    }

    const float* run_step(int m) override {
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
        if (!cfg_.use_cuda_graphs) return run_step_eager(m);
        const int slot = width_slot(m);
        SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                     "Inkling2Runtime::run_step: width not enabled");
        const auto su = static_cast<std::size_t>(slot);
        SEPPIA_CHECK(step_graphs_[su].is_ready(), "Inkling2Runtime::run_step: graph not captured");
        step_graphs_[su].launch(stream_.get());
        return scratch_->out(m).logits;
    }

    const float* run_step_eager(int m) override {
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
        const int slot = width_slot(m);
        SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                     "Inkling2Runtime::run_step_eager: width not enabled");
        const auto su = static_cast<std::size_t>(slot);
        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
        run_decode(m, scratch_->pos_dev, step_has_history_[su], record_taps, stream_.get());
        return scratch_->out(m).logits;
    }

    void run_greedy_step1() override {
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
        if (cfg_.use_cuda_graphs && greedy_step1_graph_.is_ready()) {
            greedy_step1_graph_.launch(stream_.get());
            return;
        }
        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
        const DecodeOut& out1 = scratch_->out(1);
        run_decode(1, scratch_->pos_dev, false, record_taps, stream_.get(), nullptr, nullptr,
                   false);
        head::pruned::argmax(out1.xf, 1, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                             scratch_->sampled_dev, pruned_unembed_.ws, stream_.get());
    }

    const float* decode_logits(int32_t token, int position) override {
        const int32_t tok[1] = {token};
        set_inputs(tok, position);
        return run_step(1);
    }

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override {
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
        draft::Drafter* active_drafter = drafter != nullptr ? drafter : drafter_;
        const int total = static_cast<int>(req.tokens.size());
        if (total == 0) return PrefillResult{scratch_->checkpoint_logits_dev, 0, false};
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx_tokens,
                     "inkling2::prefill: token range exceeds max_ctx_tokens");

        const bool record_taps = req.record_taps && active_drafter != nullptr &&
                                 active_drafter->has_taps() && scratch_->enable_spec;
        std::vector<ChunkImageSpan> chunk_imgs;
        int processed = 0;

        while (processed < total) {
            if (req.cancel.is_requested()) {
                return PrefillResult{nullptr, processed, true};
            }
            const int pos0 = req.start_pos + processed;
            const int max_end = pos0 + std::min(scratch_->max_prefill_chunk, total - processed);
            const int t_len = choose_chunk_len(pos0, max_end, req.images, chunk_imgs);
            SEPPIA_CHECK(t_len >= 1 && t_len <= scratch_->max_prefill_chunk,
                         "inkling2::prefill: invalid chunk length");

            const std::span<const int32_t> chunk_tokens =
                req.tokens.subspan(static_cast<std::size_t>(processed),
                                   static_cast<std::size_t>(t_len));
            const bool is_last = (processed + t_len == total);

            nn::Ctx c =
                nn::Ctx::over(scratch_->prefill_base, scratch_->prefill_bytes, stream_.get());
            prefill_chunk(c, scratch_->max_prefill_chunk, t_len, pos0, record_taps, chunk_imgs,
                          chunk_tokens, active_drafter, is_last);

            processed += t_len;
            state_->length = req.start_pos + processed;
        }

        state_->save_checkpoint(scratch_->checkpoint_ptr, stream_.get());
        return PrefillResult{scratch_->checkpoint_logits_dev, processed, false};
    }

    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel) override {
        SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_plain_decode: null logits");
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

        SpecStats stats{};
        if (max_new_tokens <= 0) {
            stats.finish = FinishReason::length;
            return stats;
        }
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }

        const Stream s = stream_.get();
        auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
        auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
        const head::SamplingParams sp = make_sampling_params(sampling);
        head::SamplerRng rng{sampling.seed.value_or(0x9e3779b97f4a7c15ULL), 0};
        const bool forced = !sampling.forced.empty();

        if (forced) {
            int pos = start_pos;
            const float* cur_logits = first_logits_dev;
            for (int i = 0; i < max_new_tokens; ++i) {
                if (cancel.is_requested()) {
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                int32_t tok = 0;
                if (static_cast<std::size_t>(i) < sampling.forced.size()) {
                    if (i == 0) {
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                    }
                    tok = sampling.forced[static_cast<std::size_t>(i)];
                } else {
                    tok = sample_host_token(cur_logits, sp, rng, host_blk, dev_blk, chain_done_[0],
                                            s);
                }
                ++stats.generated_tokens;
                const bool keep_going = !on_tokens || on_tokens(std::span<const int32_t>(&tok, 1));
                if (!keep_going) {
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                if (is_stop_token(tok, stop_ids)) {
                    stats.finish = FinishReason::stop;
                    break;
                }
                if (stats.generated_tokens >= max_new_tokens) {
                    stats.finish = FinishReason::length;
                    break;
                }
                if (pos >= cfg_.max_ctx_tokens) {
                    stats.finish = FinishReason::ctx_limit;
                    break;
                }
                cur_logits = decode_logits(tok, pos);
                ++pos;
                state_->length = pos;
            }
            return stats;
        }

        sample_one_row(first_logits_dev, sp, rng, scratch_->sampled_dev, s);

        const bool use_pruned_greedy = (sp.temperature <= 0.0f) && pruned_unembed_.ready;
        int pos = start_pos;
        bool inflight_step = false;
        int inflight_pos = -1;

        auto launch_speculative_step = [&](int step_pos) {
            const int slot = step_pos & 1;
            ctrl::chain_advance(scratch_->sampled_dev, scratch_->token_dev, scratch_->pos_dev,
                                step_pos, &dev_blk->chain_tokens[slot], state_->control_ptrs(),
                                scratch_->undo[static_cast<std::size_t>(slot)], s);
            chain_done_[static_cast<std::size_t>(slot)].record(s);
            if (use_pruned_greedy) {
                run_greedy_step1();
            } else {
                const float* next_logits = run_step(1);
                sample_one_row(next_logits, sp, rng, scratch_->sampled_dev, s);
            }
            inflight_step = true;
            inflight_pos = step_pos;
        };

        if (max_new_tokens > 1 && pos < cfg_.max_ctx_tokens) {
            launch_speculative_step(pos);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            chain_done_[0].record(s);
            inflight_step = false;
        }

        for (int i = 0; i < max_new_tokens; ++i) {
            const int slot = inflight_step ? (inflight_pos & 1) : 0;
            chain_done_[static_cast<std::size_t>(slot)].sync();
            const int32_t tok =
                static_cast<const volatile int32_t*>(host_blk->chain_tokens)[slot];
            ++stats.generated_tokens;

            const bool keep_going = !on_tokens || on_tokens(std::span<const int32_t>(&tok, 1));
            const bool hit_stop = is_stop_token(tok, stop_ids);
            const bool hit_len = (stats.generated_tokens >= max_new_tokens);
            const bool hit_cancel = !keep_going || cancel.is_requested();
            const bool hit_ctx = (pos >= cfg_.max_ctx_tokens);

            if (hit_cancel || hit_stop || hit_len || hit_ctx) {
                if (inflight_step) {
                    ctrl::chain_undo(state_->control_ptrs(),
                                     scratch_->undo[static_cast<std::size_t>(inflight_pos & 1)],
                                     inflight_pos, s);
                    inflight_step = false;
                }
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
                state_->length = pos;
                break;
            }

            ++pos;
            state_->length = pos;

            if (stats.generated_tokens + 1 < max_new_tokens && pos < cfg_.max_ctx_tokens) {
                launch_speculative_step(pos);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                chain_done_[0].record(s);
                inflight_step = false;
            }
        }

        return stats;
    }

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel) override {
        SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_spec_decode: null logits");
        if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

        if (!cfg_.enable_spec || verify_widths_.empty()) {
            return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                    stop_ids, on_tokens, cancel);
        }

        SpecStats stats{};
        if (max_new_tokens <= 0) {
            stats.finish = FinishReason::length;
            return stats;
        }
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }

        const Stream s = stream_.get();
        auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
        auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
        const head::SamplingParams sp = make_sampling_params(sampling);
        head::SamplerRng rng{sampling.seed.value_or(0x9e3779b97f4a7c15ULL), 0};
        auto next_draft_seed = [&]() noexcept {
            return math::splitmix64(rng.seed ^ math::splitmix64(rng.counter++));
        };

        const bool forced = !sampling.forced.empty();
        const bool greedy = (sp.temperature <= 0.0f) || forced;
        const ctrl::Widths widths = pack_verify_widths(verify_widths_);
        const int max_verify_w = verify_widths_.back();

        int32_t anchor = 0;
        if (forced) {
            chain_done_[0].record(s);
            chain_done_[0].sync();
            anchor = sampling.forced[0];
        } else {
            anchor = sample_host_token(first_logits_dev, sp, rng, host_blk, dev_blk, chain_done_[0],
                                       s);
        }

        ++stats.generated_tokens;
        const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
        if (!go_initial || cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        if (is_stop_token(anchor, stop_ids)) {
            stats.finish = FinishReason::stop;
            return stats;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            return stats;
        }
        if (start_pos >= cfg_.max_ctx_tokens) {
            stats.finish = FinishReason::ctx_limit;
            return stats;
        }

        const draft::Proposal fixed_prop = drafter.proposal_buffers();
        const bool use_greedy_switch = has_verify_switch_ && greedy && (drafter_ == &drafter) &&
                                       (fixed_prop.tokens_dev != nullptr);

#if CUDART_VERSION >= 12080
        auto emit_greedy_verify_branch = [&](Stream cs, int m, const draft::Proposal& branch_prop,
                                             int32_t* argmax_dst, bool is_forced) {
            const DecodeOut& out = scratch_->out(m);
            if (pruned_unembed_.ready && !is_forced) {
                head::pruned::argmax(out.xf, m, pruned_unembed_.unpadded_weights,
                                     pruned_unembed_.index, argmax_dst, pruned_unembed_.ws, cs);
                head::verify_accept_greedy(argmax_dst, m, branch_prop, scratch_->accept_result_dev,
                                           cs);
            } else {
                if (!is_forced) {
                    dense::head(out.xf, m, weights_->unembed, out.logits, cfg_.facts,
                                cfg_.profile.precision.paths, cs);
                }
                const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f};
                head::SamplerRng dummy_rng{};
                verify_logits(out.logits, m, branch_prop, greedy_sp, dummy_rng,
                              is_forced ? dev_blk->forced_window : nullptr,
                              scratch_->accept_result_dev, cs);
            }
            const float* hist[4]{};
            hist_ptrs_for(out, hist);
            ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, scratch_->pos_dev,
                                  0, &scratch_->accept_result_dev->accepted, 0, m, cs);
        };

        if (use_greedy_switch &&
            (!scratch_->has_greedy_accept_graph || scratch_->greedy_accept_forced != forced)) {
            scratch_->greedy_accept_graph.reset();
            scratch_->greedy_accept_graph = cuda::Graph::capture_switch(
                capture_stream_.get(), s, widths.n,
                [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                    ctrl::width_select(&dev_blk->selected_width, widths,
                                       static_cast<ctrl::ConditionalHandle>(h), cs);
                },
                [&](Stream cs, int branch_idx) {
                    const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                    emit_greedy_verify_branch(cs, m, fixed_prop, scratch_->sampled_dev, forced);
                    ctrl::verify_publish(&dev_blk->selected_width,
                                         &scratch_->accept_result_dev->accepted,
                                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                                         &dev_blk->verify_record, cs);
                });
            scratch_->greedy_accept_forced = forced;
            scratch_->has_greedy_accept_graph = true;
        }
#endif

        draft::DeviceDrafter* dspark =
            (use_greedy_switch && !forced &&
             (drafter.kind() == draft::Kind::dspark || drafter.kind() == draft::Kind::hybrid))
                ? static_cast<draft::DeviceDrafter*>(&drafter)
                : nullptr;
        const bool use_tree_spec = (dspark != nullptr) && tree_spec_.verify_ready &&
                                   (tree_spec_.bound_prop == dspark->tree_proposal_dev()) &&
                                   (tree_spec_.record_host.data() != nullptr);
#if CUDART_VERSION >= 12080
        if (use_tree_spec && !tree_spec_.accept_ready) {
            const auto* tprop = dspark->tree_proposal_dev();
            tree_spec_.accept_graph = cuda::Graph::capture_switch(
                capture_stream_.get(), s, 5,
                [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                    kernels::draft::tree_branch_select(tree_spec_.branch_dev(),
                                                       static_cast<uint64_t>(h), cs);
                },
                [&](Stream cs, int br) {
                    const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                    const DecodeOut& out = scratch_->out(bm);
                    if (br < 3) {
                        draft::Proposal tree_lin_prop = fixed_prop;
                        tree_lin_prop.tokens_dev = tprop->tokens + 1;
                        emit_greedy_verify_branch(cs, bm, tree_lin_prop, tree_spec_.argmax_dev(),
                                                  false);
                        kernels::draft::tree_publish_linear(
                            &dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                            &scratch_->accept_result_dev->next, scratch_->token_dev,
                            static_cast<kernels::draft::TreeAcceptRecord*>(
                                tree_spec_.record_dev_ptr()),
                            cs);
                    } else {
                        if (pruned_unembed_.ready) {
                            head::pruned::argmax(out.xf, bm, pruned_unembed_.unpadded_weights,
                                                 pruned_unembed_.index, tree_spec_.argmax_dev(),
                                                 pruned_unembed_.ws, cs);
                        } else {
                            dense::head(out.xf, bm, weights_->unembed, out.logits, cfg_.facts,
                                        cfg_.profile.precision.paths, cs);
                            nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes,
                                                      cs);
                            nn::Sampler sampler{};
                            head::Workspace hws{};
                            hws.counters = scratch_->head_counters;
                            hws.counter_bytes = scratch_->head_counter_bytes;
                            sampler.argmax(c, {out.logits, bm, k_vocab_unpadded},
                                           tree_spec_.argmax_dev(), k_logits_stride, hws);
                        }
                        kernels::draft::tree_greedy_accept(
                            tprop, bm, tree_spec_.argmax_dev(),
                            drafter.has_taps() ? out.taps : nullptr,
                            &scratch_->accept_result_dev->accepted,
                            &scratch_->accept_result_dev->next,
                            static_cast<kernels::draft::TreeAcceptRecord*>(
                                tree_spec_.record_dev_ptr()),
                            cs);
                    }
                });
            tree_spec_.accept_ready = true;
        }
#endif
        if (dspark != nullptr) {
            kernels::draft::RoundInputs ri{};
            ri.num_widths = widths.n;
            for (int i = 0; i < widths.n; ++i) {
                ri.widths[i] = widths.w[i];
                ri.taps_bf16[i] = scratch_->out(widths.w[i]).taps;
            }
            ri.width_dev = &dev_blk->selected_width;
            ri.accepted_dev = &scratch_->accept_result_dev->accepted;
            ri.next_greedy_dev = &scratch_->accept_result_dev->next;
            ri.next_sampled_dev = &scratch_->accept_result_dev->next;
            if (!dspark->has_round_binding(ri)) {
                dspark->bind_round(ri, capture_stream_.get());
            }
        }

        int pos = start_pos;
        draft::Proposal prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), s);
        std::array<int32_t, 8> round_tokens{};

        for (;;) {
            if (cancel.is_requested()) {
                stats.finish = FinishReason::cancelled;
                break;
            }
            const int rem_ctx = cfg_.max_ctx_tokens - pos;
            if (rem_ctx <= 0) {
                stats.finish = FinishReason::ctx_limit;
                break;
            }

            const int32_t anchor_in[1] = {anchor};
            ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);

            if (forced) {
                for (int i = 0; i < 8; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(stats.generated_tokens + i);
                    host_blk->forced_window[i] =
                        idx < sampling.forced.size() ? sampling.forced[idx] : 0;
                }
            }

            const bool can_switch = has_verify_switch_ && (drafter_ == &drafter) &&
                                    (rem_ctx >= max_verify_w) && (prop.host_count < 0);

            int m = 1;
            int acc = 0;
            int32_t bonus = 0;
            bool round_is_tree = false;
            std::array<uint8_t, 8> round_path{};

            const bool crossing_tree_edge =
                (dspark != nullptr) && !dspark->tree_enabled_at(pos) &&
                dspark->tree_enabled_at(pos + max_verify_w + draft::Dspark::k_block);
            const bool overlap = can_switch && use_greedy_switch && (dspark != nullptr) &&
                                 !crossing_tree_edge &&
                                 (rem_ctx >= max_verify_w + draft::Dspark::k_block);
            const bool round_tree_active =
                use_tree_spec && tree_spec_.accept_ready && dspark->tree_enabled_at(pos);

            if (can_switch && round_tree_active) {
                tree_spec_.verify_graph.launch(s);
                tree_spec_.accept_graph.launch(s);
                chain_done_[0].record(s);
                if (overlap) prop = dspark->advance_device(pos, s);
                chain_done_[0].sync();

                kernels::draft::TreeAcceptRecord trec{};
                std::memcpy(&trec, tree_spec_.record_host_ptr(), sizeof(trec));
                m = trec.m;
                acc = trec.accepted;
                bonus = trec.next;
                round_is_tree = (trec.is_tree != 0);
                for (int k = 0; k < trec.path_len; ++k) {
                    round_path[static_cast<std::size_t>(k)] = trec.path[k];
                }
                for (int k = 0; k <= acc; ++k) {
                    round_tokens[static_cast<std::size_t>(k)] = trec.tokens[k];
                }
            } else if (can_switch && use_greedy_switch) {
                verify_switch_graph_.launch(s);
                scratch_->greedy_accept_graph.launch(s);
                chain_done_[0].record(s);
                if (overlap) prop = dspark->advance_device(pos, s);
                chain_done_[0].sync();

                const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                m = rec.m;
                acc = rec.accepted;
                bonus = rec.next;
            } else {
                bool used_pruned = false;
                if (can_switch) {
                    verify_switch_graph_.launch(s);
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                    m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                    const DecodeOut& out_m = scratch_->out(m);
                    dense::head(out_m.xf, m, weights_->unembed, out_m.logits, cfg_.facts,
                                cfg_.profile.precision.paths, s);
                } else {
                    if (prop.host_count >= 0) {
                        m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
                        if (m > 1 && prop.tokens_dev != nullptr) {
                            const int n_d = std::min(m - 1, prop.max_tokens);
                            ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                                k_default_spec_threshold, widths,
                                                scratch_->token_dev, scratch_->verify_width_dev, 0,
                                                s);
                        }
                    } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
                        const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
                        ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev,
                                            max_d, k_default_spec_threshold, widths,
                                            scratch_->token_dev, &dev_blk->selected_width, 0, s);
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                        m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                        while (m > rem_ctx) {
                            int smaller = 1;
                            for (int w : verify_widths_) {
                                if (w < m && w <= rem_ctx) smaller = w;
                            }
                            m = smaller;
                        }
                    } else {
                        m = 1;
                    }

                    host_blk->selected_width = m;
                    if (m > 1) {
                        ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                          scratch_->pos_dev, 0, m, s);
                    }
                    if (greedy && !forced && pruned_unembed_.ready && !cfg_.use_cuda_graphs) {
                        const int slot = width_slot(m);
                        const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
                        const DecodeOut& out_m = scratch_->out(m);
                        run_decode(m, scratch_->pos_dev,
                                   step_has_history_[static_cast<std::size_t>(slot)], record_taps,
                                   s, nullptr, nullptr, false);
                        head::pruned::argmax(out_m.xf, m, pruned_unembed_.unpadded_weights,
                                             pruned_unembed_.index, scratch_->sampled_dev,
                                             pruned_unembed_.ws, s);
                        used_pruned = true;
                    } else if (greedy && !forced && pruned_unembed_.ready && m == 1) {
                        run_greedy_step1();
                        used_pruned = true;
                    } else {
                        (void)run_step(m);
                    }
                }

                const DecodeOut& out_m = scratch_->out(m);
                if (m == 1) {
                    if (forced &&
                        static_cast<std::size_t>(stats.generated_tokens) < sampling.forced.size()) {
                        bonus = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
                    } else if (used_pruned) {
                        CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                        bonus = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
                    } else {
                        bonus = sample_host_token(out_m.logits, sp, rng, host_blk, dev_blk,
                                                  chain_done_[0], s);
                    }
                    acc = 0;
                    round_tokens[0] = bonus;
                } else {
                    if (used_pruned) {
                        head::verify_accept_greedy(scratch_->sampled_dev, m, prop,
                                                   scratch_->accept_result_dev, s);
                    } else {
                        verify_logits(out_m.logits, m, prop, sp, rng,
                                      forced ? dev_blk->forced_window : nullptr,
                                      scratch_->accept_result_dev, s);
                    }
                    const float* hist[4]{};
                    hist_ptrs_for(out_m, hist);
                    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist,
                                          scratch_->pos_dev, 0,
                                          &scratch_->accept_result_dev->accepted, 0, m, s);
                    ctrl::verify_publish(&dev_blk->selected_width,
                                         &scratch_->accept_result_dev->accepted,
                                         &scratch_->accept_result_dev->next, scratch_->token_dev,
                                         &dev_blk->verify_record, s);
                    chain_done_[0].record(s);
                    chain_done_[0].sync();

                    const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                    acc = rec.accepted;
                    bonus = rec.next;
                }
            }

            ++stats.rounds;
            stats.accepted_tokens += acc;

            const int round_len = acc + 1;
            int emit_n = 0;
            bool hit_stop = false;
            bool hit_len = false;
            while (emit_n < round_len) {
                const int32_t tok = round_tokens[static_cast<std::size_t>(emit_n)];
                ++emit_n;
                ++stats.generated_tokens;
                if (is_stop_token(tok, stop_ids)) {
                    hit_stop = true;
                    break;
                }
                if (stats.generated_tokens >= max_new_tokens) {
                    hit_len = true;
                    break;
                }
            }

            const bool keep_going =
                !on_tokens || on_tokens(std::span<const int32_t>(round_tokens.data(),
                                                                 static_cast<std::size_t>(emit_n)));
            const bool hit_cancel = !keep_going || cancel.is_requested();
            const bool hit_ctx = (pos + emit_n >= cfg_.max_ctx_tokens);
            const bool terminal = hit_stop || hit_len || hit_cancel || hit_ctx;

            const uint16_t* taps_m = drafter.has_taps() ? scratch_->out(m).taps : nullptr;
            auto compact_tree_path = [&](int path_len) {
                const float* hist[4]{};
                hist_ptrs_for(scratch_->out(m), hist);
                state_->compact_tree(pos, m, round_path.data(), path_len, scratch_->backup, hist,
                                     s);
            };

            if (terminal) {
                const int keep_acc = emit_n - 1;
                if (round_is_tree) {
                    compact_tree_path(keep_acc + 1);
                } else if (m > 1 && keep_acc < acc) {
                    const float* hist[4]{};
                    hist_ptrs_for(scratch_->out(m), hist);
                    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, nullptr,
                                          pos, nullptr, keep_acc + 1, m, s);
                }
                if (overlap && keep_acc == acc) {
                    dspark->finish_overlapped(
                        std::span<const int32_t>(round_tokens.data(),
                                                 static_cast<std::size_t>(keep_acc)),
                        keep_acc + 1, s);
                } else {
                    for (int i = 0; i < keep_acc; ++i) {
                        host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                    }
                    drafter.finish_round(
                        std::span<const int32_t>(round_tokens.data(),
                                                 static_cast<std::size_t>(keep_acc)),
                        keep_acc > 0 ? dev_blk->verified_tokens : nullptr, taps_m, pos + 1, s);
                }
                state_->length = pos + keep_acc + 1;
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
                break;
            }

            if (round_is_tree) compact_tree_path(acc + 1);

            if (overlap) {
                dspark->finish_overlapped(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(round_len)),
                    round_len, s);
            } else {
                for (int i = 0; i < round_len; ++i) {
                    host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                }
                prop = drafter.advance(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(round_len)),
                    dev_blk->verified_tokens, taps_m, pos + 1, sp.temperature, next_draft_seed(),
                    s);
            }

            pos += round_len;
            state_->length = pos;
            anchor = bonus;
        }

        return stats;
    }

    std::size_t checkpoint_bytes() const noexcept override {
        return state_ != nullptr ? state_->checkpoint_bytes() : 0;
    }

    std::size_t full_rows_bytes(int tokens) const noexcept override {
        if (state_ == nullptr || tokens < 0 || tokens > state_->max_ctx_tokens) return 0;
        return kv::total_bytes(state_->kv_format, tokens);
    }

    void save_device_checkpoint() override {
        state_->save_checkpoint(scratch_->checkpoint_ptr, stream_.get());
    }

    void restore_device_checkpoint() override {
        state_->restore_checkpoint(scratch_->checkpoint_ptr, stream_.get());
    }

    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override {
        return state_->park_read_spans(scratch_->checkpoint_ptr, tokens);
    }

    std::vector<DeviceSpan> park_write_spans(int tokens) override {
        return state_->park_write_spans(scratch_->checkpoint_ptr, tokens);
    }

    const float* checkpoint_logits_dev() const noexcept override {
        return scratch_ != nullptr ? scratch_->checkpoint_logits_dev : nullptr;
    }

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override {
        SEPPIA_CHECK(logits_dev != nullptr, "inkling2::copy_logits_to_host: null logits_dev");
        SEPPIA_CHECK(out_host.size() >= static_cast<std::size_t>(k_vocab_unpadded),
                     "inkling2::copy_logits_to_host: output buffer too small");
        CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                                   static_cast<std::size_t>(k_vocab_unpadded) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
    }

  private:
    void init_segments() {
        std::vector<int> segs;
        const std::size_t off0 = segs.size();
        append_proj_layout(segs, false, true);
        const std::size_t off1 = segs.size();
        append_proj_layout(segs, false, false);
        const std::size_t off2 = segs.size();
        append_proj_layout(segs, true, false);

        segments_buf_ = cuda::DeviceBuffer(segs.size() * sizeof(int));
        segments_buf_.copy_from_host_async(segs.data(), segs.size() * sizeof(int), stream_.get());
        cuda::sync_setup(stream_.get());

        const auto* base = static_cast<const int*>(segments_buf_.data());
        seg_sliding_single_ = base + off0;
        seg_sliding_multi_ = base + off1;
        seg_full_ = base + off2;

        tree_spec_.dev_buf = cuda::DeviceBuffer(64);
        if (auto mapped = cuda::try_map(sizeof(kernels::draft::TreeAcceptRecord))) {
            tree_spec_.record_host = std::move(*mapped);
            std::memset(tree_spec_.record_host.data(), 0, sizeof(kernels::draft::TreeAcceptRecord));
        }
    }

    void sample_one_row(const float* logits_dev, const head::SamplingParams& params,
                        head::SamplerRng& rng, int32_t* out_dev, Stream s) {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
        nn::Sampler sampler{params};
        head::Workspace hws{};
        hws.counters = scratch_->head_counters;
        hws.counter_bytes = scratch_->head_counter_bytes;
        if (params.temperature <= 0.0f) {
            sampler.argmax(c, {logits_dev, 1, k_vocab_unpadded}, out_dev, k_logits_stride, hws);
        } else {
            sampler.sample(c, {logits_dev, 1, k_vocab_unpadded}, rng, out_dev, k_logits_stride,
                           hws);
        }
    }

    int32_t sample_host_token(const float* logits_dev, const head::SamplingParams& sp,
                              head::SamplerRng& rng, MappedControlBlock* host_blk,
                              MappedControlBlock* dev_blk, cuda::Event& done, Stream s) {
        sample_one_row(logits_dev, sp, rng, &dev_blk->chain_tokens[0], s);
        done.record(s);
        done.sync();
        return static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
    }

    void verify_logits(const float* logits_dev, int m, const draft::Proposal& prop,
                       const head::SamplingParams& sp, head::SamplerRng& rng,
                       const int32_t* forced_target_dev, head::AcceptResult* out_dev, Stream s) {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
        nn::Sampler sampler{sp};
        head::Workspace hws{};
        hws.counters = scratch_->head_counters;
        hws.counter_bytes = scratch_->head_counter_bytes;
        head::VerifyScratch vsc{};
        vsc.forced_target_dev = forced_target_dev;
        sampler.verify(c, {logits_dev, m, k_vocab_unpadded}, prop, rng, out_dev, k_logits_stride,
                       vsc, hws);
    }

    void run_dense_prefill(nn::Ctx& c, const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                           uint16_t* y_bf16, int ldy, int m, const DensePart* parts, int nparts,
                           bool multi_wproj_scale, void* blas_ws, std::size_t blas_ws_bytes) {
        const gpu::Paths& p = cfg_.profile.precision.paths;
        auto gemm_bf16 = [&](const void* x, int ldx, const void* wt, int ldw, void* y, int y_ld,
                             bool y_f32, int gm, int gn, int gk) {
            blas::bf16_gemm(x, ldx, wt, ldw, y, y_ld, y_f32, gm, gn, gk, blas_ws, blas_ws_bytes,
                            c.stream, p.prefill_gemm, cfg_.facts.sms);
        };

        const bool can_quant = (w.row_map == nullptr && w.scales != nullptr && (w.cols % 16) == 0 &&
                                (ldy % 8) == 0);
        const bool try_fp8 =
            can_quant && cfg_.facts.has_fp8 &&
            (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8);
        const bool try_i8 = can_quant && !try_fp8 && (w.format == weights::DenseFormat::int8) &&
                            blas_ws_bytes >= (std::size_t{1} << 20);

        if (c.is_measuring()) {
            if (try_fp8) {
                auto sc = c.scope();
                if (w.format == weights::DenseFormat::int8) {
                    (void)c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols);
                }
                (void)c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
                (void)c.alloc<float>(x_slots * m, 1);
            } else if (try_i8) {
                auto sc = c.scope();
                const int w_pad_rows = math::align_up(w.rows, 16);
                const int m_pad = math::align_up(m, 16);
                (void)c.alloc_ws(static_cast<std::size_t>(w_pad_rows) * w.cols);
                (void)c.alloc_ws(static_cast<std::size_t>(x_slots) * m_pad * w.cols);
                (void)c.alloc<float>(x_slots * m_pad, 1);
            }
            if (w.format != weights::DenseFormat::bf16) {
                auto sc = c.scope();
                (void)c.alloc<uint16_t>(w.rows, w.cols);
            }
            return;
        }

        if (try_fp8) {
            auto sc = c.scope();
            const bool unpack_w = (w.format == weights::DenseFormat::int8);
            auto w_ws = unpack_w ? c.alloc_ws(static_cast<std::size_t>(w.rows) * w.cols)
                                 : nn::Workspace{};
            auto x_ws = c.alloc_ws(static_cast<std::size_t>(x_slots) * m * w.cols);
            auto x_scales = c.alloc<float>(x_slots * m, 1);

            auto* x_fp8 = static_cast<std::byte*>(x_ws.data);
            dense::quantize_act_fp8(x_bf16, x_slots * m, w.cols, x_fp8, x_scales.data, c.stream);
            const std::byte* w_fp8 = static_cast<const std::byte*>(w.data);
            if (unpack_w) {
                dense::unpack_int8_to_fp8(w, w_ws.data, c.stream);
                w_fp8 = static_cast<const std::byte*>(w_ws.data);
            }
            bool ok = true;
            for (int i = 0; i < nparts && ok; ++i) {
                const DensePart& pt = parts[i];
                ok = blas::fp8_gemm(x_fp8 + static_cast<std::size_t>(pt.input) * m * w.cols,
                                    w.cols, w_fp8 + static_cast<std::size_t>(pt.begin) * w.cols,
                                    w.cols, y_bf16 + pt.begin, ldy, false, m, pt.end - pt.begin,
                                    w.cols, false, blas_ws, blas_ws_bytes, c.stream, p.prefill_gemm,
                                    cfg_.facts.sms);
            }
            if (ok) {
                const auto* w_scales = static_cast<const float*>(w.scales);
                if (multi_wproj_scale) {
                    dense::scale_wproj_bf16(y_bf16, ldy, x_scales.data, m, w_scales, m, w.rows,
                                            c.stream);
                } else {
                    for (int i = 0; i < nparts; ++i) {
                        const DensePart& pt = parts[i];
                        dense::scale_bf16_rows_cols(
                            y_bf16 + pt.begin, ldy,
                            x_scales.data + static_cast<std::size_t>(pt.input) * m,
                            w_scales + pt.begin, m, pt.end - pt.begin, c.stream);
                    }
                }
                return;
            }
        } else if (try_i8) {
            auto sc = c.scope();
            const int w_pad_rows = math::align_up(w.rows, 16);
            const int m_pad = math::align_up(m, 16);
            auto w_ws = c.alloc_ws(static_cast<std::size_t>(w_pad_rows) * w.cols);
            auto x_ws = c.alloc_ws(static_cast<std::size_t>(x_slots) * m_pad * w.cols);
            auto x_scales = c.alloc<float>(x_slots * m_pad, 1);

            auto* w_i8 = static_cast<int8_t*>(w_ws.data);
            auto* x_i8 = static_cast<int8_t*>(x_ws.data);
            dense::quantize_act_int8(x_bf16, x_slots, m, m_pad, w.cols, x_i8, x_scales.data,
                                     c.stream);
            dense::unpack_int8_rows(w, w_i8, w_pad_rows, c.stream);

            auto* y_i32 = static_cast<int32_t*>(blas_ws);
            const std::size_t max_i32 = blas_ws_bytes / sizeof(int32_t);
            const auto* w_scales = static_cast<const float*>(w.scales);
            bool ok = true;
            for (int i = 0; i < nparts && ok; ++i) {
                const DensePart& pt = parts[i];
                const int n = pt.end - pt.begin;
                const int n_pad = math::align_up(n, 16);
                if (pt.begin + n_pad > w_pad_rows) {
                    ok = false;
                    break;
                }
                const int cap_m = static_cast<int>(std::min<std::size_t>(
                    static_cast<std::size_t>(m_pad), max_i32 / static_cast<std::size_t>(n_pad)));
                const int cap_m16 = (cap_m / 16) * 16;
                if (cap_m16 <= 0) {
                    ok = false;
                    break;
                }
                int m_tile = cap_m16;
                if (m_tile < m_pad) {
                    const int tiles = math::ceil_div(m_pad, cap_m16);
                    m_tile = std::min(cap_m16, math::align_up(math::ceil_div(m_pad, tiles), 128));
                }
                const int8_t* x_slot = x_i8 + static_cast<std::size_t>(pt.input) * m_pad * w.cols;
                const float* xs_slot = x_scales.data + static_cast<std::size_t>(pt.input) * m_pad;
                const int8_t* w_part = w_i8 + static_cast<std::size_t>(pt.begin) * w.cols;
                for (int t0 = 0; t0 < m && ok; t0 += m_tile) {
                    const int sub_m = std::min(m_tile, m - t0);
                    const int sub_m_pad = math::align_up(sub_m, 16);
                    ok = blas::int8_gemm(x_slot + static_cast<std::size_t>(t0) * w.cols, w.cols,
                                         w_part, w.cols, y_i32, n_pad, sub_m_pad, n_pad, w.cols,
                                         nullptr, 0, c.stream, p.prefill_gemm, cfg_.facts.sms);
                    if (ok) {
                        dense::scale_i32_to_bf16(
                            y_i32, n_pad, y_bf16 + static_cast<std::size_t>(t0) * ldy + pt.begin,
                            ldy, xs_slot + t0, w_scales + pt.begin, sub_m, n, c.stream);
                    }
                }
            }
            if (ok) return;
        }

        auto bf_scope = c.scope();
        const void* w_bf16 = w.data;
        if (w.format != weights::DenseFormat::bf16) {
            auto w_tmp = c.alloc<uint16_t>(w.rows, w.cols);
            dense::dequant_rows(w, w_tmp.data, c.stream);
            w_bf16 = w_tmp.data;
        }
        const auto* wp = static_cast<const uint16_t*>(w_bf16);
        const std::size_t x_stride = static_cast<std::size_t>(m) * w.cols;
        for (int i = 0; i < nparts; ++i) {
            const DensePart& pt = parts[i];
            gemm_bf16(x_bf16 + static_cast<std::size_t>(pt.input) * x_stride, w.cols,
                      wp + static_cast<std::size_t>(pt.begin) * w.cols, w.cols, y_bf16 + pt.begin,
                      ldy, false, m, pt.end - pt.begin, w.cols);
        }
    }

    void prefill_chunk(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                       const std::vector<ChunkImageSpan>& chunk_imgs,
                       std::span<const int32_t> chunk_tokens, draft::Drafter* drafter,
                       bool emit_last_logits) {
        const ResidualBlocks rb = alloc_residual_blocks(c, max_chunk);
        auto part = c.alloc<float>(t_len, k_hidden);
        auto y = c.alloc<float>(t_len, k_hidden);
        auto y2 = c.alloc<float>(t_len, k_hidden);
        auto taps =
            record_taps ? c.alloc<uint16_t>(t_len, k_num_taps * k_hidden) : nn::Tensor<uint16_t>{};
        auto blas_ws = c.alloc_ws(blas::k_default_workspace_bytes);

        const gpu::Paths& paths = cfg_.profile.precision.paths;
        gpu::Paths no_pdl_paths = paths;
        no_pdl_paths.pdl = gpu::PdlMode::off;
        const std::size_t slab = static_cast<std::size_t>(t_len) * k_hidden;

        {
            auto emb_scope = c.scope();
            auto tokens_i32 = c.alloc<int32_t>(t_len, 1);
            auto ids = c.alloc<int64_t>(t_len, 1);
            if (!c.is_measuring()) {
                const std::size_t tok_bytes = static_cast<std::size_t>(t_len) * sizeof(int32_t);
                if (scratch_->token_stage_host) {
                    if (scratch_->token_stage_busy) scratch_->token_stage_done.sync();
                    std::memcpy(scratch_->token_stage_host.data(), chunk_tokens.data(), tok_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(tokens_i32.data, scratch_->token_stage_host.data(),
                                               tok_bytes, cudaMemcpyHostToDevice, c.stream));
                    scratch_->token_stage_done.record(c.stream);
                    scratch_->token_stage_busy = true;
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(tokens_i32.data, chunk_tokens.data(), tok_bytes,
                                               cudaMemcpyHostToDevice, c.stream));
                    cuda::sync_setup(c.stream);
                }

                std::vector<cuda::DeviceBuffer> encoded_imgs;
                if (!chunk_imgs.empty()) {
                    if (vision_ == nullptr) {
                        throw std::runtime_error(
                            "inkling2: prompt contains images but vision is disabled");
                    }
                    encoded_imgs.reserve(chunk_imgs.size());
                    for (const ChunkImageSpan& ci : chunk_imgs) {
                        encoded_imgs.push_back(vision_->encode(ci.img->rgb->data(),
                                                               ci.img->height_px,
                                                               ci.img->width_px));
                    }
                }

                dense::widen_ids(tokens_i32.data, t_len, ids.data, k_image_placeholder_token_id,
                                 c.stream);
                dense::embed(ids.data, t_len, weights_->embed, weights_->embed_norm, rb.b0,
                             no_pdl_paths, c.stream);

                for (std::size_t i = 0; i < chunk_imgs.size(); ++i) {
                    dense::put_rows(encoded_imgs[i].data(), chunk_imgs[i].token_count,
                                    rb.b0 +
                                        static_cast<std::size_t>(chunk_imgs[i].local_row) * k_hidden,
                                    c.stream);
                }
                if (!encoded_imgs.empty()) {
                    cuda::sync_setup(c.stream);
                    encoded_imgs.clear();
                }
            }
        }

        const BlockTables* bt = c.is_measuring() ? nullptr : &scratch_->prefill_tables;

        auto run_gates = [&](const dense::GateRows& rows, int num_gates, const uint16_t* down,
                             const uint16_t* forget, const uint16_t* gain, const float* norm_w,
                             uint16_t* out) {
            auto g_scope = c.scope();
            auto gin = c.alloc<uint16_t>(num_gates * t_len, 2 * k_hidden);
            auto g16 = c.alloc<uint16_t>(t_len, k_gate_rank);
            auto fpre = c.alloc<float>(t_len, k_hidden);
            auto gpre = c.alloc<float>(t_len, k_hidden);
            if (c.is_measuring()) return;
            dense::gate_inputs(rows, num_gates, t_len, gin.data, c.stream);
            for (int g = 0; g < num_gates; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                blas::bf16_gemm(gin.data + gu * t_len * 2 * k_hidden, 2 * k_hidden,
                                down + gu * k_gate_rank * 2 * k_hidden, 2 * k_hidden, g16.data,
                                k_gate_rank, false, t_len, k_gate_rank, 2 * k_hidden, blas_ws.data,
                                blas_ws.bytes, c.stream, paths.prefill_gemm, cfg_.facts.sms);
                blas::bf16_gemm(g16.data, k_gate_rank, forget + gu * k_hidden * k_gate_rank,
                                k_gate_rank, fpre.data, k_hidden, true, t_len, k_hidden,
                                k_gate_rank, blas_ws.data, blas_ws.bytes, c.stream,
                                paths.prefill_gemm, cfg_.facts.sms);
                blas::bf16_gemm(g16.data, k_gate_rank, gain + gu * k_hidden * k_gate_rank,
                                k_gate_rank, gpre.data, k_hidden, true, t_len, k_hidden,
                                k_gate_rank, blas_ws.data, blas_ws.bytes, c.stream,
                                paths.prefill_gemm, cfg_.facts.sms);
                dense::gate_apply(rows.h[g], rows.msg[g], fpre.data, gpre.data,
                                  norm_w + gu * k_hidden, t_len, out + gu * slab, c.stream);
            }
        };

        const int kpos_rows = math::align_up(k_window + t_len, attn::k_prefill_key_tile);
        SEPPIA_CHECK(kpos_rows / attn::k_prefill_key_tile <= attn::k_prefill_max_tiles,
                     "inkling2: prefill_chunk_tokens exceeds attention key-tile limit");

        int prev_v = -1;
        int tap = 0;

        for (int v = 0; v < k_visits; ++v) {
            auto visit_scope = c.scope();
            const auto vu = static_cast<std::size_t>(v);
            const int l = k_visit_plan[vu].layer;
            const int p = k_visit_plan[vu].pass;
            const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
            const bool msgs = layer.loop && p > 0;
            const bool boundary = (l % k_block_layers == 0);

            auto [hid, base, write] = visit_inputs(rb, part.data, y2.data, v, l, p);
            const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};
            const float* attn_q = l > 0 ? layer.attn_query : nullptr;
            const int attn_nq = l > 0 ? layer.attn_query_count : 1;
            float* partial_out = hid != base ? hid : nullptr;

            auto msgs_buf = msgs ? c.alloc<float>(4 * t_len, k_hidden) : nn::Tensor<float>{};

            {
                auto attn_scope = c.scope();
                const int r_rows = proj_rows(layer.full);
                const bool single = !layer.full && !msgs;
                auto proj = c.alloc<uint16_t>(t_len, r_rows);

                {
                    auto proj_scope = c.scope();
                    auto xin = c.alloc<uint16_t>((single ? 1 : 3) * t_len, k_hidden);
                    if (msgs) {
                        auto mixf = c.alloc<float>(3 * t_len, k_hidden);
                        if (!c.is_measuring()) {
                            const int i = l - k_loop_start;
                            const auto pm1 = static_cast<std::size_t>(p - 1);
                            const float* src_base = i == 0 ? part.data : rb.e[pm1];
                            const float* src_write = i == 0 ? y2.data : nullptr;
                            dense::Mix msg_mix = make_mix_args(
                                t_len, bt->msg_blocks_dev[pm1], 1, src_base, src_write,
                                prev_mlp_edit, i == 0 ? rb.e[pm1] : nullptr,
                                weights_->message_queries + static_cast<std::size_t>(i) * 4 * k_hidden,
                                4, nullptr, nullptr, msgs_buf.data);
                            if (i == 0) write = nullptr;
                            dense::Mix attn_mix = make_mix_args(
                                t_len, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                                mixf.data);
                            dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, c.stream);
                        }
                        dense::GateRows grows{};
                        for (int g = 0; g < 3; ++g) {
                            grows.h[g] =
                                mixf.data + (layer.full ? static_cast<std::size_t>(g) : 0u) * slab;
                            grows.msg[g] = msgs_buf.data + static_cast<std::size_t>(g) * slab;
                        }
                        run_gates(grows, 3, layer.qkv_gate_down, layer.qkv_gate_forget,
                                  layer.qkv_gate_gain, layer.attn_norm3, xin.data);
                    } else if (!c.is_measuring()) {
                        dense::Mix ap = make_mix_args(t_len, bt->attn_blocks_dev[vu],
                                                      bt->attn_nblocks[vu], base, write,
                                                      prev_mlp_edit, partial_out, attn_q, attn_nq,
                                                      layer.attn_norm3, xin.data, nullptr);
                        dense::block_residual_prefill(ap, c.stream);
                    }

                    if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
                        if (record_taps && !c.is_measuring()) {
                            dense::store_tap(hid, t_len,
                                             taps.data + static_cast<std::size_t>(tap) * k_hidden,
                                             static_cast<int64_t>(k_num_taps) * k_hidden, c.stream);
                        }
                        ++tap;
                    }

                    constexpr DensePart k_wproj_parts[5] = {
                        {k_seg_begin[k_seg_q], k_seg_begin[k_seg_k], 0},
                        {k_seg_begin[k_seg_k], k_seg_begin[k_seg_v], 1},
                        {k_seg_begin[k_seg_v], k_seg_begin[k_seg_k_dyn], 2},
                        {k_seg_begin[k_seg_k_dyn], k_seg_begin[k_seg_v_dyn], 1},
                        {k_seg_begin[k_seg_v_dyn], k_seg_begin[k_num_segs], 2},
                    };
                    const DensePart single_part{0, r_rows, 0};
                    const int n_wproj_parts = single ? 1 : (layer.full ? 5 : 3);
                    run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj.data, r_rows,
                                      t_len, single ? &single_part : k_wproj_parts, n_wproj_parts,
                                      !single, blas_ws.data, blas_ws.bytes);
                }

                auto attn_out = c.alloc<uint16_t>(t_len, k_q_heads * k_head_dim);
                {
                    auto fa_scope = c.scope();
                    auto q = c.alloc<uint16_t>(t_len, k_q_heads * k_head_dim);
                    auto rel16 = c.alloc<uint16_t>(t_len, k_q_heads * k_d_rel);
                    const bool packed_lb = layer.full && kv::is_low_bit(state_->kv_format);
                    const bool need_kv_rows = !layer.full || packed_lb;
                    const int kv_rows = !layer.full ? kpos_rows : t_len;
                    auto krows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim)
                                              : nn::Tensor<uint16_t>{};
                    auto vrows = need_kv_rows ? c.alloc<uint16_t>(kv_rows, k_kv_dim)
                                              : nn::Tensor<uint16_t>{};
                    auto kpos = !layer.full ? c.alloc<int32_t>(kpos_rows, 1)
                                            : nn::Tensor<int32_t>{};
                    auto bounds = !layer.full
                                      ? c.alloc_ws(static_cast<std::size_t>(
                                                       kpos_rows / attn::k_prefill_key_tile) *
                                                   16)
                                      : nn::Workspace{};

                    if (!c.is_measuring()) {
                        if (!layer.full) {
                            const int tail_rows = kpos_rows - (k_window + t_len);
                            if (tail_rows > 0) {
                                const std::size_t tail_off =
                                    static_cast<std::size_t>(k_window + t_len) * k_kv_dim;
                                const std::size_t tail_bytes =
                                    static_cast<std::size_t>(tail_rows) * k_kv_dim *
                                    sizeof(uint16_t);
                                CUDA_CHECK(
                                    cudaMemsetAsync(krows.data + tail_off, 0, tail_bytes, c.stream));
                                CUDA_CHECK(
                                    cudaMemsetAsync(vrows.data + tail_off, 0, tail_bytes, c.stream));
                            }
                        }

                        attn::Prep ap{};
                        ap.proj = proj.data;
                        ap.proj_ld = r_rows;
                        ap.tokens = t_len;
                        ap.pos0 = pos0;
                        ap.full = layer.full;
                        ap.q_scale = layer.q_scale;
                        ap.r_scale = layer.r_scale;
                        ap.k_conv = layer.full ? layer.k_static : layer.k_conv;
                        ap.v_conv = layer.full ? layer.v_static : layer.v_conv;
                        ap.conv_k_state = state_->conv_k_at(v);
                        ap.conv_v_state = state_->conv_v_at(v);
                        ap.q_out = q.data;
                        ap.rel_out = rel16.data;

                        attn::Prefill at{};
                        at.q = q.data;
                        at.tokens = t_len;
                        at.pos0 = pos0;
                        at.proj = proj.data;
                        at.proj_ld = r_rows;
                        at.out = attn_out.data;

                        if (packed_lb) {
                            const int fi = k_full_index[vu];
                            const auto fiu = static_cast<std::size_t>(fi);
                            ap.k_out = krows.data;
                            ap.v_out = vrows.data;
                            ap.out_fp8 = false;
                            attn::prep(ap, c.stream);
                            attn::pack_kv(state_->kv_cache_view(), fi, krows.data, vrows.data,
                                          t_len, pos0, c.stream);
                            if (kv::is_sealed(state_->kv_format) && pos0 == 0) {
                                at.k = krows.data;
                                at.v = vrows.data;
                                at.aux = nullptr;
                                at.format = kv::Format::bf16;
                                at.kv_len = t_len;
                                at.window = 0;
                            } else {
                                at.k = state_->k_full[fiu];
                                at.v = state_->v_full[fiu];
                                at.aux = state_->aux_full[fiu];
                                if (kv::is_sealed(state_->kv_format)) {
                                    at.k_sink = state_->k_sink_at(fi);
                                    at.v_sink = state_->v_sink_at(fi);
                                    at.k_win = state_->k_win_at(fi);
                                    at.v_win = state_->v_win_at(fi);
                                }
                                at.format = state_->kv_format;
                                at.kv_len = pos0 + t_len;
                                at.window = 0;
                            }
                        } else if (layer.full) {
                            const auto fi = static_cast<std::size_t>(k_full_index[vu]);
                            const bool fp8 = state_->kv_format == kv::Format::fp8;
                            const std::size_t off =
                                static_cast<std::size_t>(pos0) * k_kv_dim * (fp8 ? 1u : 2u);
                            ap.k_out = static_cast<std::byte*>(state_->k_full[fi]) + off;
                            ap.v_out = static_cast<std::byte*>(state_->v_full[fi]) + off;
                            ap.out_fp8 = fp8;
                            attn::prep(ap, c.stream);
                            at.k = state_->k_full[fi];
                            at.v = state_->v_full[fi];
                            at.format = state_->kv_format;
                            at.kv_len = pos0 + t_len;
                            at.window = 0;
                        } else {
                            const int ri = k_ring_index[vu];
                            uint16_t* k_ring = state_->k_ring_at(ri);
                            uint16_t* v_ring = state_->v_ring_at(ri);
                            int64_t* rpos = state_->ring_pos_at(ri);
                            attn::ring_gather(k_ring, v_ring, rpos, pos0, t_len, krows.data,
                                              vrows.data, kpos.data, kpos_rows, c.stream);
                            ap.k_out = krows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                            ap.v_out = vrows.data + static_cast<std::size_t>(k_window) * k_kv_dim;
                            ap.out_fp8 = false;
                            attn::prep(ap, c.stream);
                            attn::ring_update(krows.data, vrows.data, pos0, t_len, k_ring, v_ring,
                                              rpos, c.stream);
                            attn::key_tile_bounds(kpos.data, k_window + t_len, bounds.data,
                                                  c.stream);
                            at.k = krows.data;
                            at.v = vrows.data;
                            at.format = kv::Format::bf16;
                            at.kpos = kpos.data;
                            at.bounds = bounds.data;
                            at.kv_len = k_window + t_len;
                            at.window = k_window;
                        }

                        dense::conv_state_update(state_->conv_k_at(v),
                                                 proj.data + k_seg_begin[k_seg_k], r_rows, t_len,
                                                 k_kv_dim, c.stream);
                        dense::conv_state_update(state_->conv_v_at(v),
                                                 proj.data + k_seg_begin[k_seg_v], r_rows, t_len,
                                                 k_kv_dim, c.stream);

                        at.rel = rel16.data;
                        at.rel_proj = layer.rel_proj;
                        gpu::Paths attn_paths = paths;
                        attn_paths.sliding_prefill = gpu::SlidingPrefillPath::whole_chunk;
                        attn::prefill(at, cfg_.facts, attn_paths, c.stream);
                    }
                }

                auto wo_out = c.alloc<uint16_t>(t_len, k_hidden);
                const DensePart wo_part{0, k_hidden, 0};
                run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_out.data, k_hidden, t_len,
                                  &wo_part, 1, false, blas_ws.data, blas_ws.bytes);
                if (!c.is_measuring()) {
                    dense::static_conv(wo_out.data, k_hidden, t_len, k_hidden, layer.attn_conv,
                                       state_->conv_attn_at(v), y.data, c.stream);
                    dense::conv_state_update(state_->conv_attn_at(v), wo_out.data, k_hidden, t_len,
                                             k_hidden, c.stream);
                }
            }

            {
                auto mlp_scope = c.scope();
                auto xm = c.alloc<__nv_bfloat16>(t_len, k_hidden);
                const float* mbase = boundary ? nullptr : hid;
                if (msgs) {
                    auto mixm = c.alloc<float>(t_len, k_hidden);
                    if (!c.is_measuring()) {
                        dense::Mix mp = make_mix_args(
                            t_len, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y.data,
                            edit_.attn_at(v), part.data, layer.mlp_query, 1, nullptr, nullptr,
                            mixm.data);
                        dense::block_residual_prefill(mp, c.stream);
                    }
                    dense::GateRows grows{};
                    grows.h[0] = mixm.data;
                    grows.msg[0] = msgs_buf.data + 3 * slab;
                    run_gates(grows, 1, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                              layer.mlp1_gate_gain, layer.mlp_norm,
                              reinterpret_cast<uint16_t*>(xm.data));
                } else if (!c.is_measuring()) {
                    dense::Mix mp = make_mix_args(t_len, bt->mlp_blocks_dev[vu],
                                                  bt->mlp_nblocks[vu], mbase, y.data,
                                                  edit_.attn_at(v), part.data, layer.mlp_query, 1,
                                                  layer.mlp_norm, xm.data, nullptr);
                    dense::block_residual_prefill(mp, c.stream);
                }

                auto router_logits = c.alloc<float>(t_len, k_experts);
                auto moe_sum = c.alloc<__nv_bfloat16>(t_len, k_hidden);
                if (!c.is_measuring()) {
                    blas::bf16_gemm(xm.data, k_hidden, layer.router_bf16, k_hidden,
                                    router_logits.data, k_experts, true, t_len, k_experts, k_hidden,
                                    blas_ws.data, blas_ws.bytes, c.stream, paths.prefill_gemm,
                                    cfg_.facts.sms);
                }
                nn::MoE moe_layer{};
                moe_layer.experts = layer.experts;
                moe_layer.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
                moe_layer.router_bias = layer.router_bias;
                moe_layer.facts = &cfg_.facts;
                moe_layer.paths = &paths;
                moe_layer.prefill(c, xm, router_logits.data, moe_sum);
                if (!c.is_measuring()) {
                    dense::static_conv(reinterpret_cast<const uint16_t*>(moe_sum.data), k_hidden,
                                       t_len, k_hidden, layer.mlp_conv, state_->conv_mlp_at(v),
                                       y2.data, c.stream);
                    dense::conv_state_update(state_->conv_mlp_at(v),
                                             reinterpret_cast<const uint16_t*>(moe_sum.data),
                                             k_hidden, t_len, k_hidden, c.stream);
                }
            }

            prev_v = v;
        }

        auto xf = c.alloc<uint16_t>(t_len, k_hidden);
        if (c.is_measuring()) return;

        dense::Mix fp = make_mix_args(t_len, bt->final_blocks_dev, 4, part.data, y2.data,
                                      edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                      weights_->final_norm, xf.data, nullptr);
        dense::block_residual_prefill(fp, c.stream);

        if (record_taps) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                taps.data + static_cast<std::size_t>(k_num_taps - 1) * k_hidden,
                static_cast<std::size_t>(k_num_taps) * k_hidden * sizeof(uint16_t), xf.data,
                static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
                static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
                static_cast<std::size_t>(t_len), cudaMemcpyDeviceToDevice, c.stream));
        }

        if (drafter != nullptr) {
            std::span<const int32_t> draft_toks = chunk_tokens;
            std::vector<int32_t> sanitized;
            if (draft::has_negative_tokens(chunk_tokens)) {
                draft::sanitize_tokens(chunk_tokens, sanitized, k_image_placeholder_token_id);
                draft_toks = sanitized;
            }
            drafter->note_prompt(draft_toks, record_taps ? taps.data : nullptr, pos0, c.stream);
        }

        if (emit_last_logits) {
            dense::head(xf.data + static_cast<std::size_t>(t_len - 1) * k_hidden, 1,
                        weights_->unembed, scratch_->checkpoint_logits_dev, cfg_.facts,
                        no_pdl_paths, c.stream);
        }
    }

    void decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                     const int64_t* pos_dev, bool history, bool record_taps,
                     const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev,
                     bool emit_logits) {
        SEPPIA_CHECK(m >= 1 && m <= 8, "inkling2::decode_pass: invalid m");
        const ResidualBlocks rb = alloc_residual_blocks(c, m);
        auto part = c.alloc<float>(m, k_hidden);
        auto y2 = c.alloc<float>(m, k_hidden);

        const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
        const std::size_t slab = static_cast<std::size_t>(m) * k_hidden;
        const auto dense_wb = dense::workspace_bytes(cfg_.facts, p_cfg, m);

        if (!c.is_measuring()) {
            if (kv::is_sealed(state_->kv_format)) {
                attn::SealStep ss{};
                ss.format = state_->kv_format;
                ss.pos = pos_dev;
                ss.m = m;
                for (int fi = 0; fi < k_full_visits; ++fi) {
                    const auto fiu = static_cast<std::size_t>(fi);
                    ss.k_cache[fi] = state_->k_full[fiu];
                    ss.v_cache[fi] = state_->v_full[fiu];
                    ss.aux_cache[fi] = state_->aux_full[fiu];
                    ss.k_win[fi] = state_->k_win_at(fi);
                    ss.v_win[fi] = state_->v_win_at(fi);
                }
                attn::seal_step(ss, c.stream);
            }
            dense::embed(scratch_->token_dev, m, weights_->embed, weights_->embed_norm, rb.b0,
                         p_cfg, c.stream);
        }

        int prev_v = -1;
        int tap = 0;

        for (int v = 0; v < k_visits; ++v) {
            auto v_scope = c.scope();
            const auto vu = static_cast<std::size_t>(v);
            const int l = k_visit_plan[vu].layer;
            const int p = k_visit_plan[vu].pass;
            const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
            const bool msgs = layer.loop && p > 0;
            const bool boundary = (l % k_block_layers == 0);

            auto [hid, base, write] = visit_inputs(rb, part.data, y2.data, v, l, p);
            const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};

            auto msgs_buf = msgs ? c.alloc<float>(4 * m, k_hidden) : nn::Tensor<float>{};
            const int r_rows = proj_rows(layer.full);
            auto proj_out = c.alloc<float>(m, r_rows);
            auto y = c.alloc<float>(m, k_hidden);

            {
                auto attn_scope = c.scope();
                auto xin = c.alloc<uint16_t>(3 * m, k_hidden);
                auto mixf = msgs ? c.alloc<float>(3 * m, k_hidden) : nn::Tensor<float>{};
                auto d_ws_buf = msgs ? c.alloc_ws(dense_wb.scratch_bytes) : nn::Workspace{};
                auto attn_out = c.alloc<uint16_t>(m, k_q_heads * k_head_dim);

                if (!c.is_measuring()) {
                    dense::Mix msg_mix{};
                    if (msgs) {
                        const int i = l - k_loop_start;
                        const auto pm1 = static_cast<std::size_t>(p - 1);
                        const float* src_base = i == 0 ? part.data : rb.e[pm1];
                        const float* src_write = i == 0 ? y2.data : nullptr;
                        const float* mq =
                            weights_->message_queries + static_cast<std::size_t>(i) * 4 * k_hidden;
                        msg_mix = make_mix_args(m, bt->msg_blocks_dev[pm1], 1, src_base, src_write,
                                                prev_mlp_edit, i == 0 ? rb.e[pm1] : nullptr, mq, 4,
                                                nullptr, nullptr, msgs_buf.data);
                        if (i == 0) write = nullptr;
                    }

                    const float* attn_q = l > 0 ? layer.attn_query : nullptr;
                    const int attn_nq = l > 0 ? layer.attn_query_count : 1;
                    float* partial_out = hid != base ? hid : nullptr;

                    dense::Mix ap =
                        msgs ? make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base,
                                             write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                             nullptr, nullptr, mixf.data)
                             : make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base,
                                             write, prev_mlp_edit, partial_out, attn_q, attn_nq,
                                             layer.attn_norm3, xin.data, nullptr);

                    if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
                        if (record_taps) {
                            ap.new_bf16 = out->taps + static_cast<std::size_t>(tap) * k_hidden;
                            ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
                        }
                        ++tap;
                    }

                    if (msgs) {
                        dense::Gates g{};
                        g.h = mixf.data;
                        g.h_shared = !layer.full;
                        g.msg = msgs_buf.data;
                        g.num_gates = 3;
                        g.m = m;
                        g.w_down = layer.qkv_gate_down;
                        g.w_forget = layer.qkv_gate_forget;
                        g.w_gain = layer.qkv_gate_gain;
                        g.norm_w = layer.attn_norm3;
                        g.out_bf16 = xin.data;
                        g.workspace = dense::Workspace{d_ws_buf.data, d_ws_buf.bytes,
                                                       scratch_->dense_counters,
                                                       scratch_->dense_counter_bytes};
                        dense::mix_pair_gates(ap, msg_mix, g, cfg_.facts, p_cfg, c.stream);
                    } else {
                        dense::mix(ap, p_cfg, c.stream);
                    }

                    const bool single = !layer.full && !msgs;
                    const int* segs =
                        layer.full ? seg_full_ : (single ? seg_sliding_single_ : seg_sliding_multi_);
                    dense::proj(xin.data, m, layer.wproj, segs, num_segs(layer.full), proj_out.data,
                                cfg_.facts, p_cfg, c.stream);
                } else if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
                    ++tap;
                }

                nn::Attention attn_mod{};
                attn_mod.facts = &cfg_.facts;
                attn_mod.paths = &p_cfg;
                attn_mod.max_ctx_tokens =
                    layer.full ? (state_->max_ctx_tokens > 0 ? state_->max_ctx_tokens
                                                             : state_->cap_ctx_tokens)
                               : k_window;
                attn_mod.window = layer.full ? 0 : k_window;
                attn_mod.log_scaling = layer.full;

                attn::Decode a{};
                a.proj = proj_out.data;
                a.m = m;
                a.q_scale = layer.q_scale;
                a.r_scale = layer.r_scale;
                a.rel_proj = layer.rel_proj;
                a.conv_k_state = state_->conv_k_at(v);
                a.conv_v_state = state_->conv_v_at(v);
                a.pos = pos_dev;
                a.tree_mask = tree_mask_dev;
                a.pos_delta = pos_delta_dev;
                a.out = attn_out.data;

                nn::KvView kv_view{};
                if (layer.full) {
                    const int fi = k_full_index[vu];
                    a.k_conv = layer.k_static;
                    a.v_conv = layer.v_static;
                    kv_view = nn::KvView::from_cache(state_->kv_cache_view(), fi);
                    kv_view.capacity_rows = attn_mod.max_ctx_tokens;
                } else {
                    const int ri = k_ring_index[vu];
                    a.k_conv = layer.k_conv;
                    a.v_conv = layer.v_conv;
                    kv_view.k = state_->k_ring_at(ri);
                    kv_view.v = state_->v_ring_at(ri);
                    kv_view.kpos = state_->ring_pos_at(ri);
                    kv_view.format = kv::Format::bf16;
                    kv_view.capacity_rows = k_window;
                    kv_view.window = k_window;
                }

                uint32_t* attn_ctrs = c.is_measuring() ? nullptr : scratch_->attn_counters;
                const std::size_t attn_ctr_b =
                    c.is_measuring() ? 0 : scratch_->attn_counter_bytes;
                if (c.is_measuring()) {
                    const auto wb = attn_mod.workspace_bytes(m, kv_view.format);
                    auto ws_tmp = c.scope();
                    (void)c.alloc_ws(wb.scratch_bytes);
                } else {
                    attn_mod.decode(c, a, kv_view, attn_ctrs, attn_ctr_b);
                    if (tree_mask_dev != nullptr) {
                        dense::proj_conv_tree(
                            attn_out.data, m, layer.wo, layer.attn_conv, state_->conv_attn_at(v),
                            y.data, history ? (out->hist_attn + vu * m * k_hidden) : nullptr,
                            tree_mask_dev, cfg_.facts, p_cfg, c.stream);
                    } else {
                        dense::proj_conv(attn_out.data, m, layer.wo, layer.attn_conv,
                                         state_->conv_attn_at(v), y.data,
                                         history ? (out->hist_attn + vu * m * k_hidden) : nullptr,
                                         cfg_.facts, p_cfg, c.stream);
                    }
                }
            }

            {
                auto mlp_scope = c.scope();
                auto xm = c.alloc<__nv_bfloat16>(m, k_hidden);
                auto mixm = msgs ? c.alloc<float>(m, k_hidden) : nn::Tensor<float>{};
                auto idx = c.alloc<int32_t>(m, k_top_k);
                auto wts = c.alloc<float>(m, k_top_k);
                {
                    auto rt_scope = c.scope();
                    auto d_ws_buf = c.alloc_ws(dense_wb.scratch_bytes);
                    if (!c.is_measuring()) {
                        const float* mbase = boundary ? nullptr : hid;
                        dense::Mix mp =
                            msgs ? make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu],
                                                 mbase, y.data, edit_.attn_at(v), part.data,
                                                 layer.mlp_query, 1, nullptr, nullptr, mixm.data)
                                 : make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu],
                                                 mbase, y.data, edit_.attn_at(v), part.data,
                                                 layer.mlp_query, 1, layer.mlp_norm, xm.data,
                                                 nullptr);
                        if (history) {
                            mp.copies[0] = dense::MixRowCopy{
                                proj_out.data + k_seg_begin[k_seg_k], r_rows,
                                out->hist_k + vu * m * k_kv_dim, k_kv_dim, k_kv_dim};
                            mp.copies[1] = dense::MixRowCopy{
                                proj_out.data + k_seg_begin[k_seg_v], r_rows,
                                out->hist_v + vu * m * k_kv_dim, k_kv_dim, k_kv_dim};
                        }
                        dense::Workspace dws{d_ws_buf.data, d_ws_buf.bytes,
                                             scratch_->dense_counters,
                                             scratch_->dense_counter_bytes};
                        dense::Router rt{};
                        rt.x_bf16 = xm.data;
                        rt.m = m;
                        rt.w_bf16 = layer.router_bf16;
                        rt.bias = layer.router_bias;
                        rt.idx = idx.data;
                        rt.wts = wts.data;
                        rt.workspace = dws;

                        if (msgs) {
                            dense::Gates g{};
                            g.h = mixm.data;
                            g.h_shared = false;
                            g.msg = msgs_buf.data + 3 * slab;
                            g.num_gates = 1;
                            g.m = m;
                            g.w_down = layer.mlp1_gate_down;
                            g.w_forget = layer.mlp1_gate_forget;
                            g.w_gain = layer.mlp1_gate_gain;
                            g.norm_w = layer.mlp_norm;
                            g.out_bf16 = xm.data;
                            g.workspace = dws;
                            dense::mix_gate_router(mp, g, rt, cfg_.facts, p_cfg, c.stream);
                        } else {
                            dense::mix_router(mp, rt, cfg_.facts, p_cfg, c.stream);
                        }
                    }
                }

                nn::MoE moe_mod{};
                moe_mod.experts = layer.experts;
                moe_mod.facts = &cfg_.facts;
                moe_mod.paths = &p_cfg;
                if (c.is_measuring()) {
                    const auto wb = moe_mod.workspace_bytes(m, 0);
                    auto ms = c.scope();
                    (void)c.alloc<__nv_bfloat16>(m * k_top_k, k_inter);
                    (void)c.alloc_ws(wb.scratch_bytes);
                } else {
                    moe::Workspace mws{};
                    mws.counters = scratch_->moe_counters;
                    mws.counter_bytes = scratch_->moe_counter_bytes;
                    moe_mod.decode(c, xm, idx.data, wts.data, layer.mlp_conv,
                                   state_->conv_mlp_at(v), y2.data,
                                   history ? (out->hist_mlp + vu * m * k_hidden) : nullptr,
                                   tree_mask_dev, mws);
                }
            }

            prev_v = v;
        }

        if (c.is_measuring()) return;

        dense::Mix fp = make_mix_args(m, bt->final_blocks_dev, 4, part.data, y2.data,
                                      edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                      weights_->final_norm, out->xf, nullptr);
        if (record_taps) {
            fp.out_copy = out->taps + static_cast<std::size_t>(tap) * k_hidden;
            fp.out_copy_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
        }
        dense::mix(fp, p_cfg, c.stream);
        if (emit_logits) {
            dense::head(out->xf, m, weights_->unembed, out->logits, cfg_.facts, p_cfg, c.stream);
        }
    }

    void run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps, Stream s,
                    const uint8_t* tree_mask_dev = nullptr, const int8_t* pos_delta_dev = nullptr,
                    bool emit_logits = true) {
        nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
        decode_pass(c, m, &scratch_->out(m), &scratch_->tables(m), pos_dev, history, record_taps,
                    tree_mask_dev, pos_delta_dev, emit_logits);
    }

    std::size_t measure_prefill_scratch(int max_chunk) {
        nn::Ctx m = nn::Ctx::measure();
        const std::vector<ChunkImageSpan> empty_imgs;
        prefill_chunk(m, max_chunk, max_chunk, 0, cfg_.enable_spec, empty_imgs, {}, nullptr, true);
        return m.total_bytes();
    }

    std::size_t measure_decode_scratch(int max_m) {
        std::size_t peak = 0;
        for (int wm : k_decode_widths) {
            if (wm > max_m) continue;
            nn::Ctx m = nn::Ctx::measure();
            decode_pass(m, wm, nullptr, nullptr, nullptr, wm > 1, cfg_.enable_spec, nullptr,
                        nullptr, true);
            peak = std::max(peak, m.total_bytes());
        }
        {
            nn::Ctx m = nn::Ctx::measure();
            nn::Sampler sampler{head::SamplingParams{1.0f, 0, 1.0f, 0.0f}};
            head::Workspace hws{};
            hws.counters = reinterpret_cast<uint32_t*>(0x100);
            hws.counter_bytes = 256;
            head::SamplerRng rng{};
            draft::Proposal prop{};
            sampler.verify(m, {nullptr, max_m, k_vocab_unpadded}, prop, rng, nullptr,
                           k_logits_stride, {}, hws);
            peak = std::max(peak, m.total_bytes());
        }
        return peak;
    }

    RuntimeConfig cfg_;
    weights::Policy resolved_policy_;
    uint64_t model_hash_ = 0;
    cuda::OwnedStream stream_;
    cuda::OwnedStream capture_stream_;
    std::unique_ptr<Weights> weights_;
    edit::Plan edit_;
    std::unique_ptr<State> state_;
    std::unique_ptr<ScratchArena> scratch_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    PrunedUnembed pruned_unembed_{};

    cuda::DeviceBuffer segments_buf_;
    const int* seg_sliding_single_ = nullptr;
    const int* seg_sliding_multi_ = nullptr;
    const int* seg_full_ = nullptr;
    TreeSpecRuntime tree_spec_{};

    cuda::MappedHost chain_host_;
    std::array<cuda::Event, 2> chain_done_;
    std::array<cuda::Graph, 4> step_graphs_;
    cuda::Graph greedy_step1_graph_;
    cuda::Graph verify_switch_graph_;
    bool has_verify_switch_ = false;
    std::array<bool, 4> width_enabled_{true, false, false, false};
    std::array<bool, 4> step_has_history_{false, true, true, true};
    std::vector<int> verify_widths_;
};

}

std::unique_ptr<ModelRuntime> open(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Inkling2Runtime>(cfg, std::move(edit_plan));
}

void register_family() { register_factory(ArchFamily::inkling2, &open); }

}
