#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/log.h"
#include "core/host/bump.h"
#include "core/host/math.h"
#include "models/common/weight_helpers.h"
#include "core/host/perf.h"
#include "kernels/attn/attn.h"
#include "models/common/registry.h"
#include "models/qwen4/qwen4_kernels.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{24} << 20;
constexpr std::size_t k_kv_grow_headroom_bytes = std::size_t{256} << 20;
constexpr double k_mib_bytes = 1048576.0;
constexpr int32_t k_q4_ckpt_magic = 0x5134434B;
constexpr int32_t k_q4_ckpt_ver = 2;

struct KvLayoutBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;
};

KvLayoutBytes kv_layout_bytes(kv::Format fmt, int tokens, const ModelConfig& model) noexcept {
    const int ratio =
        model.indexer_compress_ratio > 0 ? model.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    return {kv::k_bytes(fmt, tokens, model), kv::v_bytes(fmt, tokens, model),
            kv::aux_bytes(fmt, tokens, model),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

std::size_t heap_grow_delta(const cuda::Heap& heap, std::size_t target_bytes) noexcept {
    if (target_bytes == 0) return 0;
    const std::size_t gran = heap.granularity_bytes();
    const std::size_t aligned = gran > 0 ? math::align_up(target_bytes, gran) : target_bytes;
    return aligned > heap.mapped_bytes() ? aligned - heap.mapped_bytes() : 0;
}

void grow_and_zero(cuda::Heap& heap, void* base, std::size_t target_bytes, std::size_t chunk_bytes,
                   Stream stream) {
    const std::size_t prev = heap.mapped_bytes();
    heap.grow(target_bytes, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w) noexcept {
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.is_backed()) continue;
        kernels::moe::cache::Stats s{};
        if (cudaMemcpy(&s, lw.moe.cache.stats, sizeof(s), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        sum.hits += s.hits;
        sum.misses += s.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "qwen4: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)",
                  100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                  sum.misses, layers);
    log::info(msg);
}

}  // namespace

bool Weights::set_moe_cache_slots(int target_slots, Stream stream) {
    if (moe_cache_planes.empty() || moe_cache_max_slots <= 0) return false;
    target_slots = std::clamp(target_slots, moe_cache_floor_slots, moe_cache_max_slots);
    if (target_slots == moe_cache_live_slots) return false;

    auto any_active = [&]() noexcept {
        for (const LayerWeights& lw : layers) {
            if (lw.moe.cache.active()) return true;
        }
        return false;
    };
    const bool was_active = any_active();

    if (target_slots < moe_cache_live_slots) {
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                kernels::moe::cache::resize(lw.moe.cache, target_slots, stream);
            }
        }
        cuda::sync_setup(stream);
        for (MoeCachePlane& mp : moe_cache_planes) {
            mp.heap.shrink(static_cast<std::size_t>(target_slots) * mp.stride_bytes);
        }
        moe_cache_live_slots = target_slots;
    } else {
        std::size_t grown = 0;
        try {
            for (; grown < moe_cache_planes.size(); ++grown) {
                MoeCachePlane& mp = moe_cache_planes[grown];
                mp.heap.grow(static_cast<std::size_t>(target_slots) * mp.stride_bytes,
                             mp.chunk_bytes);
            }
        } catch (...) {
            for (std::size_t i = 0; i < grown; ++i) {
                MoeCachePlane& mp = moe_cache_planes[i];
                mp.heap.shrink(static_cast<std::size_t>(moe_cache_live_slots) * mp.stride_bytes);
            }
            return false;
        }
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                kernels::moe::cache::resize(lw.moe.cache, target_slots, stream);
            }
        }
        moe_cache_live_slots = target_slots;
    }
    return was_active != any_active();
}

void register_family() { register_factory(ArchFamily::qwen4, &make_runtime); }

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        throw std::invalid_argument("qwen4: --ablate and --steer are not supported on Qwen4 models");
    }
    if (cfg_.policy.quant_override_dir.has_value() && !cfg_.policy.quant_override_dir->empty()) {
        throw std::invalid_argument("qwen4: --quant-override-dir is not supported on Qwen4 models");
    }
    if (cfg_.policy.embed != weights::DenseFormat::bf16) {
        throw std::invalid_argument(
            "qwen4: --layer-policy embed override is not supported on Qwen4 models");
    }
    const auto has_layer_override = [&](const std::vector<weights::DenseFormat>& fmts) {
        return std::any_of(fmts.begin(), fmts.end(), [&](weights::DenseFormat f) {
            return f != cfg_.profile.precision.dense;
        });
    };
    if (has_layer_override(cfg_.policy.wproj) || has_layer_override(cfg_.policy.wo)) {
        throw std::invalid_argument(
            "qwen4: per-layer --layer-policy overrides are not supported on Qwen4 models "
            "(only head:<fmt> is supported)");
    }

    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (!cfg_.vision_disabled) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        }
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    const bool l2_on = paths.l2_hints == gpu::L2HintMode::evict_first;
    ps.l2_hints.hit(l2_on, l2_on ? std::string{} : gpu::l2_hints_off_reason(cfg_.facts), false);
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                            "heuristic cuBLASLt", false);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a, "bf16 dequant MMA", false);
    if (weights_->exl3_lru_disabled) {
        ps.note("exl3_no_lru", "EXL3 experts bypass GPU LRU cache and run resident/mapped");
    }
    if (weights_->exl3_mtp_disabled) {
        ps.note("exl3_no_mtp", "EXL3 MTP .trellis weights are not loaded; MTP drafter inactive");
    }
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    graphs_.clear();
    vision_.reset();
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
    }
    if (state_ && state_->aux_stream) {
        cuda::drain_teardown(state_->aux_stream.get());
    }
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_);
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    graphs_.clear();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const KvLayoutBytes max_b = kv_layout_bytes(fmt, ctx_tokens, model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);

    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].release();
        state_->kv_v_heaps[fi].release();
        state_->kv_aux_heaps[fi].release();
        state_->qsa_pool_heaps[fi].release();

        state_->kv_k_heaps[fi].reserve(max_b.k);
        state_->kv_k[f] = state_->kv_k_heaps[fi].base();
        state_->kv_v_heaps[fi].reserve(max_b.v);
        state_->kv_v[f] = state_->kv_v_heaps[fi].base();
        if (max_b.aux > 0) {
            state_->kv_aux_heaps[fi].reserve(max_b.aux);
            state_->kv_aux[f] = state_->kv_aux_heaps[fi].base();
        } else {
            state_->kv_aux[f] = nullptr;
        }
        state_->qsa_pool_heaps[fi].reserve(max_b.pool);
        state_->qsa_k_pool[f] = reinterpret_cast<uint8_t*>(state_->qsa_pool_heaps[fi].base());
    }

    if (sealed) {
        Bump b = Bump::measure();
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ks_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            vs_off[fi] = model::bump_offset(b, sb, k_align_bytes);
            kw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
            vw_off[fi] = model::bump_offset(b, wb, k_align_bytes);
        }
        state_->kv_fixed_arena.resize(b.used_bytes(k_align_bytes));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->kv_k_sink[f] = state_->kv_fixed_arena.at(ks_off[fi]);
            state_->kv_v_sink[f] = state_->kv_fixed_arena.at(vs_off[fi]);
            state_->kv_k_win[f] = state_->kv_fixed_arena.at(kw_off[fi]);
            state_->kv_v_win[f] = state_->kv_fixed_arena.at(vw_off[fi]);
        }
    } else {
        for (int f = 0; f < state_->num_full; ++f) {
            state_->kv_k_sink[f] = nullptr;
            state_->kv_v_sink[f] = nullptr;
            state_->kv_k_win[f] = nullptr;
            state_->kv_v_win[f] = nullptr;
        }
    }

    {
        static_assert(k_max_decode_m == kernels::attn::k_max_decode_m);
        const std::size_t tail_stride_b = math::align_up(tail_b, k_align_bytes);
        const std::size_t pending_stride_b = math::align_up(
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(idx_hd) *
                sizeof(float),
            k_align_bytes);
        const auto layers = static_cast<std::size_t>(state_->num_full);
        state_->qsa_tail_arena.resize(layers * tail_stride_b);
        state_->qsa_pending_arena.resize(layers * pending_stride_b);
        state_->qsa_tail_stride_elems = tail_stride_b / sizeof(float);
        state_->qsa_pending_stride_elems = pending_stride_b / sizeof(float);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->qsa_k_tail[f] =
                reinterpret_cast<float*>(state_->qsa_tail_arena.at(fi * tail_stride_b));
            state_->qsa_k_pending[f] =
                reinterpret_cast<float*>(state_->qsa_pending_arena.at(fi * pending_stride_b));
        }
    }

    state_->kv_grow_active = cfg_.kv_grow && ctx_tokens > k_kv_grow_init_tokens;
    state_->init_mapped_ctx = state_->kv_grow_active ? k_kv_grow_init_tokens : ctx_tokens;
    state_->mapped_ctx = 0;
    set_kv_mapped_tokens(state_->init_mapped_ctx);
    if (state_->kv_grow_active) {
        std::size_t mapped_bytes = 0;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            mapped_bytes += state_->kv_k_heaps[fi].mapped_bytes() +
                            state_->kv_v_heaps[fi].mapped_bytes() +
                            state_->kv_aux_heaps[fi].mapped_bytes() +
                            state_->qsa_pool_heaps[fi].mapped_bytes();
        }
        const std::size_t full_bytes =
            static_cast<std::size_t>(state_->num_full) * (max_b.k + max_b.v + max_b.aux + max_b.pool);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "qwen4: kv-grow VMM %d/%d tokens mapped (%.0f/%.0f MiB)",
                      state_->mapped_ctx, state_->max_ctx,
                      static_cast<double>(mapped_bytes) / k_mib_bytes,
                      static_cast<double>(full_bytes) / k_mib_bytes);
        log::info(msg);
    }

    {
        const std::size_t conv_b = gdn_conv_layer_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(model_) * sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> c_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> r_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            c_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            r_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->gdn_arena.resize(pl);
        state_->gdn_conv.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->gdn_conv[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(c_off[static_cast<std::size_t>(g)]));
            state_->gdn_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->gdn_arena.at(r_off[static_cast<std::size_t>(g)]));
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = ple_conv_state_bytes(model_);
        state_->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes));
        state_->ple_conv = reinterpret_cast<float*>(state_->ple_state_arena.data());
    }

    const bool spec_enabled = (drafter_ != nullptr);
    if (spec_enabled) {
        constexpr int k_rec_snap_slots = k_max_decode_m - 1;
        const std::size_t conv_elems = gdn_conv_layer_elems(model_);
        const std::size_t rec_elems = gdn_rec_layer_elems(model_);
        const std::size_t conv_b =
            static_cast<std::size_t>(k_max_decode_m) * conv_elems * sizeof(float);
        const std::size_t rec_b =
            static_cast<std::size_t>(k_rec_snap_slots) * rec_elems * sizeof(__half);
        const int num_regions = 2 * state_->num_gdn + (state_->has_ple ? 1 : 0);
        Bump b = Bump::measure();
        std::vector<std::size_t> cs_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> rs_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            cs_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            rs_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        std::size_t ps_off = 0;
        if (state_->has_ple) {
            ps_off = model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * ple_conv_state_bytes(model_),
                           k_align_bytes);
        }
        const std::size_t rb_off = model::bump_offset(b, static_cast<std::size_t>(num_regions) * sizeof(kernels_q4::RollbackRegion), k_align_bytes);
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->snap_arena.resize(pl);
        state_->gdn_conv_snap.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec_snap.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->gdn_conv_snap[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->snap_arena.at(cs_off[static_cast<std::size_t>(g)]));
            state_->gdn_rec_snap[static_cast<std::size_t>(g)] =
                reinterpret_cast<__half*>(state_->snap_arena.at(rs_off[static_cast<std::size_t>(g)]));
        }
        if (state_->has_ple) {
            state_->ple_conv_snap = reinterpret_cast<float*>(state_->snap_arena.at(ps_off));
        }

        std::vector<kernels_q4::RollbackRegion> regions;
        regions.reserve(static_cast<std::size_t>(num_regions));
        uint32_t cta_cursor = 0;
        auto push_region = [&](const void* snap, float* dst, std::size_t elems, bool is_f16) {
            const uint32_t ctas = static_cast<uint32_t>(
                math::ceil_div(elems, std::size_t{kernels_q4::k_rollback_cta_elems}));
            regions.push_back(kernels_q4::RollbackRegion{
                snap, dst, elems, cta_cursor, cta_cursor + ctas, is_f16});
            cta_cursor += ctas;
        };
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            push_region(state_->gdn_conv_snap[gi], state_->gdn_conv[gi], conv_elems, false);
            push_region(state_->gdn_rec_snap[gi], state_->gdn_rec[gi], rec_elems, true);
        }
        if (state_->has_ple && state_->ple_conv_snap != nullptr) {
            push_region(state_->ple_conv_snap, state_->ple_conv, ple_conv_state_elems(model_),
                        false);
        }
        state_->dev_rollback_regions =
            reinterpret_cast<kernels_q4::RollbackRegion*>(state_->snap_arena.at(rb_off));
        state_->snap_scratch_bytes = rb_off;
        state_->rollback_regions_count = static_cast<int>(regions.size());
        state_->rollback_total_ctas = static_cast<int>(cta_cursor);
        if (!regions.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_rollback_regions, regions.data(),
                regions.size() * sizeof(kernels_q4::RollbackRegion), cudaMemcpyHostToDevice,
                stream_.get()));
            cuda::sync_setup(stream_.get());
        }
    }

    {
        const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
        const std::size_t qsa_tail_total = static_cast<std::size_t>(state_->num_full) *
                                           static_cast<std::size_t>(ratio) *
                                           static_cast<std::size_t>(idx_hd) * sizeof(float);
        const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
        Bump b = Bump::measure();
        const std::size_t o_gdn = model::bump_offset(b, state_->gdn_arena.capacity_bytes(), k_align_bytes);
        const std::size_t o_ple =
            state_->has_ple ? model::bump_offset(b, state_->ple_state_arena.capacity_bytes(), k_align_bytes)
                            : 0;
        const std::size_t o_qsa = model::bump_offset(b, qsa_tail_total, k_align_bytes);
        const std::size_t o_log = model::bump_offset(b, logits_b, k_align_bytes);
        const std::size_t ckpt_wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;
        std::vector<std::size_t> o_kw(static_cast<std::size_t>(state_->num_full), 0);
        std::vector<std::size_t> o_vw(static_cast<std::size_t>(state_->num_full), 0);
        if (ckpt_wb > 0) {
            for (int f = 0; f < state_->num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                o_kw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
                o_vw[fi] = model::bump_offset(b, ckpt_wb, k_align_bytes);
            }
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->checkpoint_arena.resize(pl);
        state_->ckpt_gdn = state_->checkpoint_arena.at(o_gdn);
        state_->ckpt_ple = state_->has_ple ? state_->checkpoint_arena.at(o_ple) : nullptr;
        state_->ckpt_qsa_tail = state_->checkpoint_arena.at(o_qsa);
        state_->ckpt_logits = reinterpret_cast<float*>(state_->checkpoint_arena.at(o_log));
        state_->ckpt_kv_win_bytes = ckpt_wb;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->ckpt_kv_k_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_kw[fi]) : nullptr;
            state_->ckpt_kv_v_win[f] = ckpt_wb > 0 ? state_->checkpoint_arena.at(o_vw[fi]) : nullptr;
        }
        state_->ckpt_bytes = pl;
        SEPPIA_CHECK(o_log + logits_b <= state_->ckpt_bytes,
                     "qwen4::allocate_state: ckpt_bytes does not cover ckpt_logits");
        if (ckpt_wb > 0 && state_->num_full > 0) {
            const auto last = static_cast<std::size_t>(state_->num_full - 1);
            SEPPIA_CHECK(o_vw[last] + ckpt_wb <= state_->ckpt_bytes,
                         "qwen4::allocate_state: ckpt_bytes does not cover ckpt_kv_win");
        }
    }

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape mshape = nn::moe_shape(model_);
        const kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_decode_m, 0, mshape);
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_pos = model::bump_offset(b, 2 * sizeof(int64_t), k_align_bytes);
        const std::size_t o_emb =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4,
                  k_align_bytes);
        const std::size_t o_arg = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_acc = model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                        k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size), k_align_bytes)
                : 0;
        const std::size_t o_ptok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t o_pen =
            model::bump_offset(b, penalty_dev_bytes(model_.vocab_size), k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0
                ? static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? model::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? model::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? model::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? model::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gdn_ct_bytes =
            state_->num_gdn > 0 ? static_cast<std::size_t>(gdn_vh) * sizeof(int32_t) : 0;
        const std::size_t o_gct =
            gdn_ct_bytes > 0 ? model::bump_offset(b, gdn_ct_bytes, k_align_bytes) : 0;

        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->fixed_io_arena.resize(pl);
        state_->dev_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tok));
        state_->dev_pos = reinterpret_cast<int64_t*>(state_->fixed_io_arena.at(o_pos));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_accept =
            reinterpret_cast<kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->verify_probs =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vp)) : nullptr;
        state_->verify_resid =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vr)) : nullptr;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
        bind_penalty_dev(state_->fixed_io_arena.at(o_pen), model_.vocab_size, state_->penalty_buf);
        state_->dev_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->fixed_io_arena.at(o_taps)) : nullptr;
        state_->moe_scratch = mwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_mws) : nullptr;
        state_->moe_scratch_bytes = mwb.scratch_bytes;
        state_->moe_counters =
            mwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_mct))
                                  : nullptr;
        state_->moe_counter_bytes = mwb.counter_bytes;
        state_->router_scratch = rwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_rws) : nullptr;
        state_->router_scratch_bytes = rwb.scratch_bytes;
        state_->router_counters =
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_rct))
                                  : nullptr;
        state_->router_counter_bytes = rwb.counter_bytes;
        state_->gdn_norm_counters =
            gdn_ct_bytes > 0 ? reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_gct))
                             : nullptr;
        state_->gdn_norm_counter_bytes = gdn_ct_bytes;
    }

    {
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words) *
                                     sizeof(uint32_t);
        const std::size_t pen_host_off = math::align_up(4096 + bm_bytes, k_align_bytes);
        const std::size_t io_bytes = pen_host_off + penalty_host_bytes();
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        std::byte* p = state_->io_pinned.data();
        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);
        state_->host_pos_pinned = reinterpret_cast<int64_t*>(p + 64);
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        constexpr std::size_t k_wide_slot_bytes =
            static_cast<std::size_t>(draft::k_suffix_wide_max_tokens + 1) * sizeof(int32_t);
        static_assert(512 + 2 * k_wide_slot_bytes <= 4096);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_wide_tokens_pinned[0] = reinterpret_cast<int32_t*>(p + 512);
        state_->host_wide_tokens_pinned[1] = reinterpret_cast<int32_t*>(p + 512 + k_wide_slot_bytes);
        state_->host_bitmask_pinned = reinterpret_cast<uint32_t*>(p + 4096);
        bind_penalty_host(p + pen_host_off, state_->penalty_buf);
    }

    if (state_->has_ple) {
        state_->ple_copy_stream = cuda::OwnedStream::create(false);
        state_->ple_ready_event = cuda::Event::create();
        state_->ple_consumed_event = cuda::Event::create();
        state_->ple_host_done[0] = cuda::Event::create();
        state_->ple_host_done[1] = cuda::Event::create();
        state_->ple_host_in_flight = {false, false};
        state_->ple_dev_in_use = false;
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int chunk_cap = std::max(k_max_decode_m, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
        const std::size_t per_tok_bytes = static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        const std::size_t want_bytes =
            std::min(k_max_ple_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes =
            math::align_up(std::max(want_bytes, static_cast<std::size_t>(k_max_decode_m) * per_tok_bytes),
                           k_align_bytes);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        for (int s = 0; s < 2; ++s) {
            auto pinned = cuda::try_pin(stage_bytes);
            if (!pinned) {
                perf::state().note("unpinned_host", "qwen4: PLE staging ring fell back to pageable");
            }
            state_->ple_host_ring[static_cast<std::size_t>(s)] =
                pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
        }
        state_->ple_dev_raw = cuda::DeviceBuffer(stage_bytes);
    }
}

void Qwen4Runtime::allocate_scratch() {
    std::size_t decode_bytes = 4096;
    for (int m_probe : {1, 3, 7, k_max_decode_m}) {
        if (m_probe > k_max_decode_m) continue;
        nn::Ctx m0 = nn::Ctx::measure();
        emit_decode_full(m0, m_probe, false);
        decode_bytes = std::max(decode_bytes, m0.total_bytes());
    }
    state_->decode_scratch.resize(decode_bytes);

    const int chunk_cap = prefill_chunk_cap();
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    const auto measure_prefill = [&](int m_chunk) -> std::size_t {
        nn::Ctx mp = nn::Ctx::measure();
        auto hc_state = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
        auto hc_norm = mp.alloc<__nv_bfloat16>(m_chunk, hc_dim);
        if (num_taps_ > 0) (void)mp.alloc<uint16_t>(m_chunk, num_taps_ * model_.hidden);
        (void)mp.alloc<int32_t>(m_chunk, 3);
        {
            auto sc = mp.scope();
            if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(m_chunk, 1);
            (void)mp.alloc<__nv_bfloat16>(m_chunk, model_.hidden);
        }
        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr,
                      true, false, false, nullptr);
        }
        {
            bool dummy_q8 = false;
            (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0,
                             -1, dummy_q8);
        }
        {
            auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(mp, final_h, {nullptr, 1, model_.vocab_size});
        }
        return mp.total_bytes();
    };
    std::size_t peak_prefill = measure_prefill(chunk_cap);
    for (int tail_m : {63, 17, 16}) {
        if (tail_m > 0 && tail_m < chunk_cap) {
            peak_prefill = std::max(peak_prefill, measure_prefill(tail_m));
        }
    }
    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));
}

void Qwen4Runtime::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens <= state_->mapped_ctx) return;
    const int target =
        std::min(state_->max_ctx, math::align_up(needed_tokens, k_kv_grow_step_tokens));
    set_kv_mapped_tokens(target);
}

void Qwen4Runtime::set_kv_mapped_tokens(int target_tokens) {
    if (state_->num_full <= 0) {
        state_->mapped_ctx = std::clamp(target_tokens, 0, state_->max_ctx);
        return;
    }
    const int clamped = std::clamp(target_tokens, state_->init_mapped_ctx, state_->max_ctx);
    if (clamped == state_->mapped_ctx) return;
    if (clamped > state_->mapped_ctx) {
        grow_kv_mapped(clamped);
    } else {
        shrink_kv_mapped(clamped);
    }
}

void Qwen4Runtime::grow_kv_mapped(int target_tokens) {
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
    const bool is_initial = state_->mapped_ctx == 0;
    const int prev_ctx = state_->mapped_ctx;
    const int prev_slots = weights_->moe_cache_live_slots;
    std::size_t need_bytes = 0;
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        need_bytes += heap_grow_delta(state_->kv_k_heaps[fi], b.k) +
                      heap_grow_delta(state_->kv_v_heaps[fi], b.v) +
                      heap_grow_delta(state_->qsa_pool_heaps[fi], b.pool);
        if (b.aux > 0) need_bytes += heap_grow_delta(state_->kv_aux_heaps[fi], b.aux);
    }
    if (!is_initial && need_bytes > 0 && weights_->moe_cache_slot_bytes > 0 &&
        weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        while (free_bytes < need_bytes + k_kv_grow_headroom_bytes &&
               weights_->moe_cache_live_slots > weights_->moe_cache_floor_slots) {
            const std::size_t deficit = (need_bytes + k_kv_grow_headroom_bytes) - free_bytes;
            const int drop = std::max(
                1, static_cast<int>(math::ceil_div(deficit, weights_->moe_cache_slot_bytes)));
            const int next_slots = std::max(weights_->moe_cache_floor_slots,
                                            weights_->moe_cache_live_slots - drop);
            if (weights_->set_moe_cache_slots(next_slots, stream_.get())) graphs_.clear();
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        }
    }
    const KvLayoutBytes step =
        is_initial ? KvLayoutBytes{} : kv_layout_bytes(state_->kv_fmt, k_kv_grow_step_tokens, model_);
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grow_and_zero(state_->kv_k_heaps[fi], state_->kv_k[f], b.k, step.k, stream_.get());
        grow_and_zero(state_->kv_v_heaps[fi], state_->kv_v[f], b.v, step.v, stream_.get());
        if (b.aux > 0) {
            grow_and_zero(state_->kv_aux_heaps[fi], state_->kv_aux[f], b.aux, step.aux,
                          stream_.get());
        }
        grow_and_zero(state_->qsa_pool_heaps[fi], state_->qsa_k_pool[f], b.pool, step.pool,
                      stream_.get());
    }
    state_->mapped_ctx = target_tokens;
    if (!is_initial && weights_->moe_cache_live_slots != prev_slots) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-grow %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

void Qwen4Runtime::shrink_kv_mapped(int target_tokens) {
    const KvLayoutBytes b = kv_layout_bytes(state_->kv_fmt, target_tokens, model_);
    const int prev_ctx = state_->mapped_ctx;
    cuda::sync_setup(stream_.get());
    for (int f = 0; f < state_->num_full; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state_->kv_k_heaps[fi].shrink(b.k);
        state_->kv_v_heaps[fi].shrink(b.v);
        if (b.aux > 0) state_->kv_aux_heaps[fi].shrink(b.aux);
        state_->qsa_pool_heaps[fi].shrink(b.pool);
    }
    state_->mapped_ctx = target_tokens;

    if (weights_->moe_cache_slot_bytes == 0 ||
        weights_->moe_cache_live_slots >= weights_->moe_cache_max_slots) {
        return;
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t avail =
        free_bytes > k_kv_grow_headroom_bytes ? free_bytes - k_kv_grow_headroom_bytes : 0;
    int next_slots = weights_->moe_cache_max_slots;
    while (next_slots > weights_->moe_cache_live_slots) {
        std::size_t regrow_bytes = 0;
        for (const MoeCachePlane& mp : weights_->moe_cache_planes) {
            regrow_bytes +=
                heap_grow_delta(mp.heap, static_cast<std::size_t>(next_slots) * mp.stride_bytes);
        }
        if (regrow_bytes <= avail) break;
        --next_slots;
    }
    if (next_slots > weights_->moe_cache_live_slots) {
        const int prev_slots = weights_->moe_cache_live_slots;
        if (weights_->set_moe_cache_slots(next_slots, stream_.get())) graphs_.clear();
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "qwen4: kv-shrink %d -> %d tokens, moe-cache %d -> %d/%d slots",
                      prev_ctx, state_->mapped_ctx, prev_slots, weights_->moe_cache_live_slots,
                      model_.experts);
        log::info(msg);
    }
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    graphs_.clear();
    allocate_state(fitted_ctx_tokens);
    allocate_scratch();
    resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    kernels::dense::q8_1_prewarm_scratch(stream_.get());
    cuda::sync_setup(stream_.get());
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr || cfg_.enable_spec) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::reset_state() {
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0,
                                   state_->gdn_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->ple_state_arena.data(), 0,
                                   state_->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->qsa_tail_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->qsa_tail_arena.data(), 0,
                                   state_->qsa_tail_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->kv_grow_active && state_->mapped_ctx > state_->init_mapped_ctx) {
        set_kv_mapped_tokens(state_->init_mapped_ctx);
    }
    for (int f = 0; f < state_->num_full; ++f) {
        const std::size_t mapped_b = state_->qsa_pool_heaps[static_cast<std::size_t>(f)].mapped_bytes();
        if (mapped_b > 0 && state_->qsa_k_pool[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->qsa_k_pool[f], 0, mapped_b, stream_.get()));
        }
    }
    if (state_->head_counters && state_->head_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, stream_.get()));
    }
    if (state_->moe_counters && state_->moe_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes, stream_.get()));
    }
    if (state_->router_counters && state_->router_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                   stream_.get()));
    }
    if (state_->gdn_norm_counters && state_->gdn_norm_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_norm_counters, 0, state_->gdn_norm_counter_bytes,
                                   stream_.get()));
    }
    state_->token_history.clear();
    state_->cur_pos = 0;
    state_->rope_pos_delta = 0;
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    return kv_cache_bytes(state_->kv_fmt, tokens, model_) + qsa_pool;
}

void Qwen4Runtime::save_device_checkpoint() {
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_gdn, state_->gdn_arena.data(),
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_ple, state_->ple_state_arena.data(),
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   state_->qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_k_win[f], state_->kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_kv_v_win[f], state_->kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_logits, state_->dev_logits,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    state_->ckpt_token_history = state_->token_history;
    state_->ckpt_pos = state_->cur_pos;
    state_->ckpt_rope_pos_delta = state_->rope_pos_delta;
}

void Qwen4Runtime::restore_device_checkpoint() {
    if (state_->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_arena.data(), state_->ckpt_gdn,
                                   state_->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->ple_state_arena.data(), state_->ckpt_ple,
                                   state_->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(state_->qsa_k_tail[f],
                                   static_cast<const std::byte*>(state_->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   tail_b, cudaMemcpyDeviceToDevice, stream_.get()));
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->ckpt_kv_win_bytes > 0) {
        for (int f = 0; f < state_->num_full; ++f) {
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_k_win[f], state_->ckpt_kv_k_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->kv_v_win[f], state_->ckpt_kv_v_win[f],
                                       state_->ckpt_kv_win_bytes, cudaMemcpyDeviceToDevice,
                                       stream_.get()));
        }
    }
    state_->token_history = state_->ckpt_token_history;
    state_->cur_pos = state_->ckpt_pos;
    state_->rope_pos_delta = state_->ckpt_rope_pos_delta;
}

std::vector<int32_t> Qwen4Runtime::checkpoint_metadata() const {
    const int hist_len = static_cast<int>(state_->ckpt_token_history.size());
    const int tail_n = std::min(hist_len, 64);
    const uint64_t rope_u = static_cast<uint64_t>(state_->ckpt_rope_pos_delta);
    std::vector<int32_t> meta;
    meta.reserve(static_cast<std::size_t>(7 + tail_n));
    meta.push_back(k_q4_ckpt_magic);
    meta.push_back(k_q4_ckpt_ver);
    meta.push_back(state_->ckpt_pos);
    meta.push_back(static_cast<int32_t>(rope_u & 0xFFFFFFFFull));
    meta.push_back(static_cast<int32_t>((rope_u >> 32) & 0xFFFFFFFFull));
    meta.push_back(hist_len);
    meta.push_back(tail_n);
    for (int i = hist_len - tail_n; i < hist_len; ++i) {
        meta.push_back(state_->ckpt_token_history[static_cast<std::size_t>(i)]);
    }
    return meta;
}

bool Qwen4Runtime::can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                               std::span<const int32_t> tokens) const {
    if (metadata.size() < 7 || tokens.empty()) return false;
    if (metadata[0] != k_q4_ckpt_magic || metadata[1] != k_q4_ckpt_ver) return false;
    const int pos = metadata[2];
    const int hist_len = metadata[5];
    const int tail_n = metadata[6];
    if (pos <= 0 || pos > state_->max_ctx) return false;
    if (static_cast<std::size_t>(pos) != tokens.size()) return false;
    if (hist_len != pos || tail_n < 0 || tail_n > hist_len) return false;
    if (metadata.size() != static_cast<std::size_t>(7 + tail_n)) return false;
    if (state_->ckpt_logits == nullptr ||
        state_->ckpt_bytes < static_cast<std::size_t>(model_.vocab_size) * sizeof(float)) {
        return false;
    }
    if (kv::is_sealed(state_->kv_fmt) && state_->num_full > 0 &&
        (state_->ckpt_kv_win_bytes != kv::seal_win_visit_bytes(model_) ||
         state_->ckpt_kv_k_win[0] == nullptr || state_->ckpt_kv_v_win[0] == nullptr)) {
        return false;
    }
    const std::size_t tail_off = static_cast<std::size_t>(hist_len - tail_n);
    for (int i = 0; i < tail_n; ++i) {
        if (tokens[tail_off + static_cast<std::size_t>(i)] !=
            metadata[static_cast<std::size_t>(7 + i)]) {
            return false;
        }
    }
    return true;
}

bool Qwen4Runtime::adopt_device_checkpoint(std::span<const int32_t> metadata,
                                           std::span<const int32_t> tokens) {
    if (!can_adopt_device_checkpoint(metadata, tokens)) return false;
    const uint64_t rope_lo = static_cast<uint32_t>(metadata[3]);
    const uint64_t rope_hi = static_cast<uint32_t>(metadata[4]);
    state_->ckpt_token_history.assign(tokens.begin(), tokens.end());
    state_->ckpt_pos = metadata[2];
    state_->ckpt_rope_pos_delta = static_cast<int64_t>((rope_hi << 32) | rope_lo);
    return true;
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    if (state_->checkpoint_arena) {
        out.push_back(ConstDeviceSpan{state_->checkpoint_arena.data(), state_->ckpt_bytes, 0, 1});
    }
    const kv::Format fmt = state_->kv_fmt;
    const KvLayoutBytes b = kv_layout_bytes(fmt, tokens, model_);

    for (int f = 0; f < state_->num_full; ++f) {
        out.push_back(ConstDeviceSpan{state_->kv_k[f], b.k, 0, 1});
        out.push_back(ConstDeviceSpan{state_->kv_v[f], b.v, 0, 1});
        if (b.aux > 0 && state_->kv_aux[f]) {
            out.push_back(ConstDeviceSpan{state_->kv_aux[f], b.aux, 0, 1});
        }
        if (kv::is_sealed(fmt)) {
            const std::size_t sb = kv::seal_sink_visit_bytes(model_);
            out.push_back(ConstDeviceSpan{state_->kv_k_sink[f], sb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->kv_v_sink[f], sb, 0, 1});
        }
        out.push_back(ConstDeviceSpan{state_->qsa_k_pool[f], b.pool, 0, 1});
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    ensure_kv_capacity(tokens);
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::models::qwen4
