#include "models/inkling2/inkling2.h"

#include "core/check.h"
#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "models/common/registry.h"
#include "vision/layout.h"
#include "models/common/reclaim.h"
#include "models/inkling2/dspark.h"
#include "models/inkling2/internal.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace ctrl = seppia::kernels::control;
namespace head = seppia::kernels::head;

void append_proj_layout(std::vector<int>& out, bool full, bool single_input,
                        const ArchParams& arch) {
    for (int s = 0; s < num_segs(full); ++s) {
        out.push_back(arch.seg_begin[static_cast<std::size_t>(s)]);
        out.push_back(arch.seg_begin[static_cast<std::size_t>(s + 1)]);
        out.push_back(single_input ? 0 : k_seg_input[static_cast<std::size_t>(s)]);
    }
}

}  // namespace

Model::Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan)
    : cfg_(cfg), edit_plan_hash_(edit_plan.hash), edit_plan_(std::move(edit_plan)) {
    if (cfg_.cap_ctx_tokens < 16) {
        throw std::invalid_argument("inkling2::Model: cap_ctx_tokens must be at least 16");
    }
    if (cfg_.max_ctx_tokens < 16 || cfg_.max_ctx_tokens > cfg_.cap_ctx_tokens) {
        throw std::invalid_argument("inkling2::Model: max_ctx_tokens out of range");
    }
    (void)kv::require_format(cfg_.profile.precision.kv, "inkling2");
    if (cfg_.model.hidden == 0) cfg_.model = ModelConfig::inkling2_mini();

    stream_ = cuda::OwnedStream::create();
    capture_stream_ = cuda::OwnedStream::create();

    weights_ = load_weights(cfg_.model_path, cfg_.policy, stream_.get(), cfg_.loras,
                            cfg_.extra_weights, cfg_.verify_pack, cfg_.model);
    arch_ = weights_->arch;
    cfg_.model = arch_.to_model_config();
    resolved_policy_ = weights_->resolved_policy;
    model_hash_ = weights_->model_hash;

    if (cfg_.vision_mode != gpu::VisionMode::off && cfg_.vision_path) {
        vision_ = std::make_unique<VisionEncoder>(
            *cfg_.vision_path, cfg_.facts, cfg_.profile.precision.paths, cfg_.profile.precision.vision,
            stream_.get(), cfg_.vision_mode == gpu::VisionMode::resident, cfg_.vision_layout,
            arch_.hidden);
    }

    state_ = State::create(cfg_.cap_ctx_tokens, cfg_.profile.precision.kv, stream_.get(), arch_);
    state_->q8_workspace = cuda::DeviceBuffer(seppia::kernels::dense::q8_workspace_bytes());
    seppia::kernels::dense::init_q8_workspace(state_->q8_workspace.data(), state_->q8_workspace.bytes(),
                                      stream_.get());

    init_segments();
    const int max_chunk =
        resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens, arch_.window);
    const int max_m = cfg_.enable_spec ? 8 : 1;
    const std::size_t prefill_scratch_bytes = measure_prefill_scratch(max_chunk);
    const std::size_t decode_scratch_bytes = measure_decode_scratch(max_m);

    scratch_ = ScratchArena::create(cfg_.facts, cfg_.profile, *state_, cfg_.enable_spec,
                                    prefill_scratch_bytes, decode_scratch_bytes, stream_.get());

    auto mapped = cuda::try_map(sizeof(MappedControlBlock));
    if (!mapped) throw std::runtime_error("inkling2::Model: failed to map control block");
    chain_host_ = std::move(*mapped);
    std::memset(chain_host_.data(), 0, sizeof(MappedControlBlock));

    chain_done_[0] = cuda::Event::create();
    chain_done_[1] = cuda::Event::create();
    step_io_.allocate(false, "inkling2: StepIn/StepOut fell back to pageable host memory");

    width_enabled_ = {true, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec, cfg_.enable_spec};
    step_has_history_ = {false, true, true, true, true};
    if (cfg_.enable_spec) {
        verify_widths_.assign(k_verify_widths.begin(), k_verify_widths.end());
    }

    const bool has_s8tc_moe = std::any_of(
        weights_->layers.begin(), weights_->layers.end(), [](const Layer& lw) noexcept {
            return lw.experts.w13_layout == weights::ExpertLayout::s8tc_16x256 ||
                   lw.experts.w2_layout == weights::ExpertLayout::s8tc_16x256;
        });
    init_perf_gates(cfg_.facts, cfg_.profile.precision.paths, cfg_.use_cuda_graphs, has_s8tc_moe,
                    true);
    perf::state().sliding_l2_split().hit(false, "whole chunk", false);

    cuda::sync_setup(stream_.get());

    kv_pool_ = &state_->kv;
    kv_resident_ = &state_->kv.resident;
    slot_sampler_ = &sampler_;
    weight_heap_ = weights_ ? &weights_->heap : nullptr;

    info_.config = &cfg_.model;
    info_.facts = cfg_.facts;
    info_.paths = cfg_.profile.precision.paths;
    info_.stream = stream_.get();
    info_.edit_plan = &edit_plan_;
    info_.resolved_policy = &resolved_policy_;
    info_.model_hash = model_hash_;
    info_.family_name = "inkling2";
    info_.default_model_id = "inkling-2-mini";
    info_.caps = family().caps;
    info_.vocab_size = arch_.vocab_unpadded;
    info_.logits_row_stride = arch_.logits_stride;
    info_.kv_format = state_->kv.format;
    info_.kv_page_tokens = k_page_tokens;
    info_.has_vision = (vision_ != nullptr);
    info_.vision_grid = vision::GridSpec{
        .tile_px = vision_ ? vision_->tile_px() : VisionArch::production().tile_px(),
    };
    info_.verify_widths = verify_widths_;
    info_.shared_weights = spec::SharedWeights{
        .embed = weights_ ? weights_->embed : weights::Dense{},
        .embed_norm_dev = weights_ ? weights_->embed_norm : nullptr,
        .unembed = weights_ ? weights_->unembed : weights::Dense{},
        .valid_vocab_size = arch_.vocab_unpadded,
        .image_placeholder_token_id = arch_.image_placeholder_token_id,
        .q8_workspace_dev = state_ ? state_->q8_workspace.data() : nullptr,
        .q8_workspace_bytes = state_ ? state_->q8_workspace.bytes() : 0,
    };
    sync_model_info();
}

void Model::sync_model_info() noexcept {
    info_.max_ctx_tokens = cfg_.max_ctx_tokens;
    info_.pruned_unembed_active = pruned_head_.ready;
    info_.has_drafter = (drafter_ != nullptr);
    info_.kv_resident_active = state_ != nullptr && state_->kv.resident.is_active();
    info_.batch_spec = build_batch_spec();
    info_.kv_bytes_per_page = info_.batch_spec.kv_page_bytes;
    if (scratch_ && state_) {
        register_working_arenas(
            {&scratch_->arena, &state_->batch_scratch_arena, &state_->batch_spec_arena});
    } else {
        register_working_arenas({});
    }
    set_effective_prefill_chunk_tokens(
        scratch_ ? scratch_->max_prefill_chunk
                 : resolve_prefill_chunk_tokens(cfg_.profile.prefill_chunk_tokens, arch_.window));
    set_kv_memory_stats(state_ ? state_->kv.kv_memory_stats() : KvMemoryStats{});
}

Model::~Model() {
    if (stream_) cuda::drain_teardown(stream_.get());
    if (capture_stream_) cuda::drain_teardown(capture_stream_.get());
    verify_switch_graph_.reset();
    step_graphs_.clear(stream_.get());
    tree_spec_.reset_graphs();
    if (scratch_ != nullptr) scratch_->greedy_accept_graph.reset();
    pruned_head_.reset();
    wide_.dev_buf.reset();
    dflash_tree_.dev_buf.reset();
    segments_buf_.reset();
    scratch_.reset();
    state_.reset();
    vision_.reset();
    weights_.reset();
    cuda::trim_device_mem_pools(stream_.get());
}

nn::Ctx Model::make_decode_ctx(Stream s) const noexcept {
    return nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes,
                         s != nullptr ? s : stream_.get(), {},
                         {state_->q8_workspace.data(), state_->q8_workspace.bytes()});
}

nn::LmHead Model::make_lm_head(const gpu::Paths* paths_override) const noexcept {
    return nn::LmHead{
        .w = weights_->unembed,
        .facts = &cfg_.facts,
        .paths = paths_override != nullptr ? paths_override : &cfg_.profile.precision.paths,
        .blas_workspace_bytes = blas_ws_bytes(arch_),
        .output_multiplier = 1.0f,
        .softcap = k_logit_softcap,
        .valid_vocab = arch_.vocab_unpadded,
    };
}

models::ElasticKvArgs Model::elastic_kv_args() {
    const bool is_wddm = cfg_.facts.is_wddm;
    const std::optional<std::size_t> retry_floor =
        cfg_.has_user_vram_limit
            ? std::nullopt
            : std::optional<std::size_t>{
                  mem::steady_floor_bytes(is_wddm, cfg_.facts.vram_bytes)};
    return models::ElasticKvArgs{
        .moe_cache = nullptr,
        .spill_moe = nullptr,
        .model = this,
        .drafter = drafter_,
        .stream = stream_.get(),
        .aux_sync_streams = {},
        .vram_floor_bytes = cfg_.vram_floor_bytes,
        .retry_vram_floor_bytes = retry_floor,
        .elastic_headroom_bytes = 0,
        .is_wddm = is_wddm,
        .log_prefix = "inkling2",
    };
}

nn::StepKey Model::make_step_key(std::uint8_t step_kind, nn::HeadSamplePath head_path, int bucket_slots,
                                    int rows, std::uint8_t flags, int top_k,
                                    int solo_slot_id) const noexcept {
    const StepKeyContext ctx{
        .pruned_ready = pruned_head_.ready,
        .kv_format = state_->kv.format,
        .kv_generation = state_->kv.generation,
        .edit_plan_hash = edit_plan_hash_,
        .max_ctx_tokens = cfg_.max_ctx_tokens,
    };
    return inkling2::make_step_key(ctx, step_kind, head_path, bucket_slots, rows, flags, top_k,
                                   solo_slot_id);
}

std::size_t Model::vision_encode_scratch_bytes(std::span<const PromptImage> images) const {
    return vision::measure_vision_request(images, vision_.get());
}

std::unique_ptr<spec::Drafter> Model::make_native_drafter(spec::Kind kind,
                                                          const spec::Settings& settings,
                                                          int max_ctx_tokens) {
    const spec::SharedWeights sw = shared_weights();
    if (sw.embed.data == nullptr) return nullptr;
    return make_inkling2_drafter(kind, settings, cfg_.facts, cfg_.use_cuda_graphs,
                                 cfg_.model_path, sw, max_ctx_tokens, stream_.get(),
                                 cfg_.vram_floor_bytes, arch_);
}

seppia::kernels::head::pruned::Handle Model::pruned_unembed() const noexcept {
    return pruned_head_.handle();
}

void Model::bind_drafter(spec::Drafter* drafter) {
    drafter_ = drafter;
    if (state_ != nullptr && state_->kv.mapped_ctx > 0) {
        bind_single_stream(cfg_.max_ctx_tokens, state_->kv.mapped_ctx);
    }
    sync_model_info();
}

void Model::invalidate_kv_graphs() {
    verify_switch_graph_.reset();
    has_verify_switch_ = false;
    if (scratch_ != nullptr) {
        scratch_->greedy_accept_graph.reset();
        scratch_->has_greedy_accept_graph = false;
    }
    tree_spec_.reset_graphs();
    dflash_tree_.warmed = false;
    step_graphs_.clear(stream_.get());
}

void Model::clear_caches(bool graphs_only) {
    invalidate_kv_graphs();
    if (graphs_only) return;
    if (drafter_) drafter_->clear_caches();
    wide_.dev_buf.reset();
    wide_.initialized = false;
}

void Model::bind_single_stream(int reserved_ctx_tokens, int initial_mapped_ctx_tokens) {
    SEPPIA_CHECK(reserved_ctx_tokens >= 16 && reserved_ctx_tokens <= cfg_.cap_ctx_tokens,
                 "inkling2::Model::bind_single_stream: reserved_ctx_tokens out of range");
    SEPPIA_CHECK(
        initial_mapped_ctx_tokens >= 16 && initial_mapped_ctx_tokens <= cfg_.cap_ctx_tokens,
        "inkling2::Model::bind_single_stream: initial_mapped_ctx_tokens out of range");
    cfg_.max_ctx_tokens = reserved_ctx_tokens;
    if (pruned_head_.ready && initial_mapped_ctx_tokens > state_->kv.mapped_ctx) {
        pruned_head_.reset();
    }
    state_->map_ctx(initial_mapped_ctx_tokens, stream_.get());
    scratch_->reset_counters(stream_.get());
    state_->reset(stream_.get());

    (void)pruned_head_.try_init(
        cfg_.use_pruned_unembed, weights_->unembed, arch_.vocab_unpadded, cfg_.facts, stream_.get(),
        cfg_.vram_floor_bytes, "inkling2: insufficient free VRAM for pruned unembed index");

    invalidate_kv_graphs();

    if (!cfg_.use_cuda_graphs) {
        perf::state().decode_graph().hit(false, "disabled by config", false);
        if (cfg_.enable_spec) perf::state().spec_graph().hit(false, "disabled by config", false);
    }
    cuda::sync_setup(stream_.get());
    sync_model_info();
}

void Model::prepare_single_stream_graphs() {
    const bool record_taps = drafter_ && drafter_->has_taps();
    const std::array<int32_t, 8> zero_toks{};
    for (int slot = 0; slot < static_cast<int>(k_decode_widths.size()); ++slot) {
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
        if (pruned_head_.ready) {
            nn::Ctx c = make_decode_ctx();
            const auto h = pruned_head_.handle();
            make_lm_head().topk(
                c, {reinterpret_cast<const __nv_bfloat16*>(out.xf), m, arch_.hidden},
                nn::HeadTopkArgs{
                    .mode = nn::FastHeadMode::pruned_argmax,
                    .top_k = 1,
                    .ids_out = scratch_->sampled_dev,
                    .pruned = &h,
                });
        }
        if (slot == 0 && (pruned_head_.ready ||
                          (weights_->unembed.format == weights::QuantFormat::bf16 &&
                           seppia::kernels::dense::supports_gemv_topk(weights_->unembed, 1, 1)))) {
            nn::Ctx c = make_decode_ctx();
            emit_topk_head1(c, pruned_head_.ready ? k_graph_top_k : 1, pruned_head_.ready);
        }
        cuda::sync_setup(stream_.get());

        const std::uint8_t base_flags =
            static_cast<std::uint8_t>((hist ? k_step_flag_history : 0u) |
                                      (record_taps ? k_step_flag_record_taps : 0u));
        const nn::StepKey dense_key =
            make_step_key(k_step_solo_decode, nn::HeadSamplePath::dense_logits, 1, m, base_flags);
        (void)cuda::prepare_graph(step_graphs_, dense_key, stream_.get(), [&] {
            nn::Ctx c = make_decode_ctx();
            forward_step(c, dense_key);
        });

        if (slot == 0 && pruned_head_.ready) {
            const std::uint8_t g_flags =
                static_cast<std::uint8_t>(record_taps ? k_step_flag_record_taps : 0u);
            const nn::StepKey greedy_key =
                make_step_key(k_step_solo_decode, nn::HeadSamplePath::pruned_argmax, 1, 1, g_flags);
            (void)cuda::prepare_graph(step_graphs_, greedy_key, stream_.get(), [&] {
                nn::Ctx c = make_decode_ctx();
                forward_step(c, greedy_key);
            });
            const nn::StepKey topk_key = make_step_key(
                k_step_solo_decode, nn::HeadSamplePath::pruned_topk, 1, 1, g_flags, k_graph_top_k);
            (void)cuda::prepare_graph(step_graphs_, topk_key, stream_.get(), [&] {
                nn::Ctx c = make_decode_ctx();
                forward_step(c, topk_key);
            });
        }

        state_->reset(stream_.get());
        scratch_->reset_counters(stream_.get());
        cuda::sync_setup(stream_.get());
    }
    perf::state().decode_graph().hit(true);

    if (cfg_.enable_spec) {
#if CUDART_VERSION >= 12080
        const bool coop_blocks =
            (cfg_.profile.precision.paths.gates_router == gpu::GatesRouterPath::coop_grid);
        const bool has_cond = cfg_.facts.has_graph_conditionals;
        const bool has_draft = (drafter_ != nullptr);
        if (has_cond && !coop_blocks && has_draft) {
            const spec::Proposal fixed_prop = drafter_->proposal_buffers();
            if (fixed_prop.tokens_dev != nullptr && fixed_prop.max_tokens >= 1) {
                SEPPIA_CHECK(!verify_widths_.empty(), "inkling2: empty verify_widths");
                const ctrl::Widths widths = pack_verify_widths(verify_widths_);
                const int max_d = std::min(fixed_prop.max_tokens, ctrl::k_max_draft_tokens);
                auto* mapped_dev = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
                ctrl::set_step_inputs(zero_toks.data(), 1, 0, scratch_->token_dev,
                                      scratch_->pos_dev, stream_.get());
                const auto proposal = drafter_->propose(0, 0, 0.0f, 0, stream_.get());
                if (proposal.tokens_dev != fixed_prop.tokens_dev) {
                    throw std::logic_error("drafter proposal changed its token binding");
                }
                const auto select_verify = [&](Stream s, cuda::Graph::ConditionalHandle h) {
                    ctrl::verify_select(fixed_prop.confidences_dev, fixed_prop.tokens_dev,
                                        fixed_prop.count_dev, max_d, k_default_spec_threshold,
                                        widths, scratch_->token_dev, &mapped_dev->selected_width,
                                        static_cast<ctrl::ConditionalHandle>(h), s);
                };
                const auto emit_verify_branch = [&](Stream s, int branch_idx) {
                    const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                    if (arch_.is_prod()) {
                        ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                          scratch_->pos_dev, 0, m, s);
                    } else {
                        kernels::verify_save(state_->control_ptrs(), scratch_->backup,
                                             scratch_->pos_dev, 0, m, arch_, s);
                    }
                    run_decode(m, scratch_->pos_dev, true, record_taps, s, nullptr, nullptr, false);
                };
                verify_switch_graph_ = cuda::Graph::capture_switch(
                    capture_stream_.get(), stream_.get(), widths.n, select_verify,
                    emit_verify_branch);
                verify_switch_graph_.launch(stream_.get());
                has_verify_switch_ = true;
                perf::state().spec_graph().hit(true);

                if (drafter_->supports_device_overlap() && has_width(2) && has_width(4) &&
                    has_width(8) && tree_spec_.record_host.data() != nullptr) {
                    const auto* tprop = static_cast<const seppia::models::inkling2::kernels::TreeProposal*>(
                        drafter_->native_tree_proposal_dev());
                    if (tprop != nullptr) {
                        for (int wm : {4, 8}) {
                            ctrl::set_step_inputs(zero_toks.data(), wm, 0, scratch_->token_dev,
                                                  scratch_->pos_dev, stream_.get());
                            run_decode(wm, scratch_->pos_dev, true, record_taps, stream_.get(),
                                       tprop->mask, tprop->pos_delta);
                        }
                        state_->reset(stream_.get());
                        scratch_->reset_counters(stream_.get());
                        cuda::sync_setup(stream_.get());

                        const auto select_tree_verify =
                            [&](Stream s, cuda::Graph::ConditionalHandle h) {
                                seppia::models::inkling2::kernels::tree_verify_select(
                                    tprop, scratch_->token_dev, &mapped_dev->selected_width,
                                    tree_spec_.branch_dev(), static_cast<uint64_t>(h), s);
                            };
                        const auto emit_tree_verify = [&](Stream s, int br) {
                            const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                            const bool tree = (br >= 3);
                            if (arch_.is_prod()) {
                                ctrl::verify_save(state_->control_ptrs(), scratch_->backup,
                                                  scratch_->pos_dev, 0, bm, s);
                            } else {
                                kernels::verify_save(state_->control_ptrs(), scratch_->backup,
                                                     scratch_->pos_dev, 0, bm, arch_, s);
                            }
                            run_decode(bm, scratch_->pos_dev, true, record_taps, s,
                                       tree ? tprop->mask : nullptr,
                                       tree ? tprop->pos_delta : nullptr, false);
                        };
                        tree_spec_.verify_graph = cuda::Graph::capture_switch(
                            capture_stream_.get(), stream_.get(), 5, select_tree_verify,
                            emit_tree_verify);
                        tree_spec_.verify_graph.launch(stream_.get());
                        tree_spec_.verify_ready = true;
                        tree_spec_.bound_prop = tprop;
                    }
                }
                drafter_->reset(stream_.get());
            } else {
                perf::state().spec_graph().hit(false, "drafter has no fixed proposal buffer", false);
            }
        } else {
            const char* reason = !has_cond    ? "requires CUDA 12.8 graph conditionals"
                                 : coop_blocks ? "coop_grid incompatible with SWITCH"
                                               : "drafter not bound";
            perf::state().spec_graph().hit(false, reason, false);
        }
#else
        perf::state().spec_graph().hit(false, "built without CUDA 12.8 headers", false);
#endif
        if (drafter_ != nullptr && drafter_->supports_tree_mode() &&
            has_width(k_inkling2_max_tree_nodes)) {
            ensure_dflash_tree(stream_.get());
            const seppia::kernels::TreeSpec linear_ts =
                seppia::kernels::make_linear_tree_spec(k_inkling2_max_tree_nodes);
            CUDA_CHECK(cudaMemcpyAsync(dflash_tree_.tree_spec_dev, &linear_ts, sizeof(linear_ts),
                                       cudaMemcpyHostToDevice, stream_.get()));
            ctrl::set_step_inputs(zero_toks.data(), 1, 0, scratch_->token_dev, scratch_->pos_dev,
                                  stream_.get());
            const SoloWarmConfig solo_cfg{
                .enable_spec = true,
                .pruned_ready = pruned_head_.ready,
                .record_taps = record_taps,
                .supports_tree = true,
                .tree_copy_in_graph = dflash_tree_.host_pinned,
            };
            for_each_solo_warm_spec(solo_cfg, [&](const SoloWarmSpec& spec) {
                if (spec.step_kind != k_step_dflash_tree) return;
                const nn::StepKey tree_key =
                    make_step_key(spec.step_kind, spec.head_path, 1, spec.rows, spec.flags,
                                  spec.top_k);
                (void)cuda::prepare_graph(step_graphs_, tree_key, stream_.get(), [&] {
                    nn::Ctx c = make_decode_ctx();
                    forward_step(c, tree_key, nullptr, dflash_tree_.tree_spec_dev);
                });
            });
            dflash_tree_.warmed = true;
            dflash_tree_.warmed_kv = state_->kv.format;
            perf::state().spec_graph().hit(true);
        }
    }

    state_->reset(stream_.get());
    scratch_->reset_counters(stream_.get());
    cuda::sync_setup(stream_.get());
}

void Model::reset_all_state() {
    const Stream stream = stream_.get();
    state_->reset(stream);
    scratch_->reset_counters(stream);
    if (sampler_.is_initialized()) {
        for (int s = 0; s < state_->slots.max_slots; ++s) sampler_.reset_slot(s, stream);
    }
}

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(has_width(m), "inkling2::Model::set_inputs: width not enabled");
    ctrl::set_step_inputs(tokens.data(), m, position, scratch_->token_dev, scratch_->pos_dev,
                          stream_.get());
}

void Model::init_segments() {
    std::vector<int> segs;
    const std::size_t off0 = segs.size();
    append_proj_layout(segs, false, true, arch_);
    const std::size_t off1 = segs.size();
    append_proj_layout(segs, false, false, arch_);
    const std::size_t off2 = segs.size();
    append_proj_layout(segs, true, false, arch_);

    segments_buf_ = cuda::DeviceBuffer(segs.size() * sizeof(int));
    segments_buf_.copy_from_host_async(segs.data(), segs.size() * sizeof(int), stream_.get());
    cuda::sync_setup(stream_.get());

    const auto* base = static_cast<const int*>(segments_buf_.data());
    seg_sliding_single_ = base + off0;
    seg_sliding_multi_ = base + off1;
    seg_full_ = base + off2;

    tree_spec_.dev_buf = cuda::DeviceBuffer(64);
    if (auto mapped = cuda::try_map(sizeof(seppia::models::inkling2::kernels::TreeAcceptRecord))) {
        tree_spec_.record_host = std::move(*mapped);
        std::memset(tree_spec_.record_host.data(), 0, sizeof(seppia::models::inkling2::kernels::TreeAcceptRecord));
    }
}

void Model::argmax_logits(const float* logits_dev, int rows, int32_t* out_dev, Stream s) {
    nn::Ctx c = make_decode_ctx(s);
    nn::Sampler sampler{};
    head::Workspace hws{};
    hws.counters = scratch_->head_counters;
    hws.counter_bytes = scratch_->head_counter_bytes;
    sampler.argmax(c, {logits_dev, rows, arch_.vocab_unpadded}, out_dev, arch_.logits_stride, hws);
}

void Model::verify_logits(const float* logits_dev, int m, const spec::Proposal& prop,
                          const head::SamplingParams& sp, head::SamplerRng& rng,
                          const int32_t* forced_target_dev, head::Acceptance* out_dev, Stream s) {
    nn::Ctx c = make_decode_ctx(s);
    nn::Sampler sampler{sp};
    head::Workspace hws{};
    hws.counters = scratch_->head_counters;
    hws.counter_bytes = scratch_->head_counter_bytes;
    head::VerifyScratch vsc{};
    vsc.forced_target_dev = forced_target_dev;
    sampler.verify(c, {logits_dev, m, arch_.vocab_unpadded}, prop, rng, out_dev,
                   arch_.logits_stride, vsc, hws);
}

namespace {
std::unique_ptr<models::Model> make_runtime(const RuntimeConfig& cfg,
                                            weights::edit::Plan edit_plan) {
    return std::make_unique<Model>(cfg, std::move(edit_plan));
}
}  // namespace

void register_family() { register_factory(ArchFamily::inkling2, &make_runtime); }

}  // namespace seppia::models::inkling2
