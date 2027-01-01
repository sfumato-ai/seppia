#include "nn/moe.h"

#include "cuda/check.h"
#include "cuda/stream.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"
#include "nn/linear.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace seppia::nn {
namespace {

constexpr int k_prefill_stage_slots = 32;

struct StageBinding {
    weights::Expert experts{};
    kernels::moe::cache::StagePlanes planes{};
};

const kernels::moe::cache::Plane* find_plane(const kernels::moe::cache::Table& t,
                                             const void* dst_ptr) noexcept {
    if (dst_ptr == nullptr) return nullptr;
    for (int i = 0; i < t.plane_count; ++i) {
        if (t.planes[i].dst == dst_ptr) return &t.planes[i];
    }
    return nullptr;
}

void run_router_proj(Ctx& c, Tensor<const Bf16> x, const Bf16* router_w,
                     int experts, int hidden, Tensor<float> logits, std::size_t blas_ws_bytes,
                     const gpu::Facts& f, const gpu::Paths& p) {
    const int tokens = x.rows;
    const weights::Dense w{.data = router_w,
                           .rows = experts,
                           .cols = hidden,
                           .format = weights::QuantFormat::bf16};
    if (tokens >= 1 && kernels::dense::supports_gemv(w, tokens)) {
        if (!c.is_measuring()) {
            kernels::dense::gemv(x.data, tokens, hidden, w, logits.data, f, p, c.stream, c.q8_ws,
                                 kernels::dense::DenseEpilogue{.preserve_f32 = true});
        }
        return;
    }
    auto blas_scope = c.scope();
    auto blas_ws = c.alloc_ws(blas_ws_bytes);
    if (!c.is_measuring()) {
        kernels::blas::bf16_gemm(x.data, hidden, router_w, hidden, logits.data, experts, true,
                                 tokens, experts, hidden, blas_ws.data, blas_ws.bytes, c.stream,
                                 p.prefill_gemm, f.sms);
    }
}

StageBinding bind_stage(Ctx& c, const weights::Expert& cached, const kernels::moe::cache::Table& t,
                        bool is_gate_up, int stage_slots) {
    StageBinding out{cached, {}};
    auto stage_ptr = [&](const void*& ptr) {
        const kernels::moe::cache::Plane* pl = find_plane(t, ptr);
        if (pl == nullptr) return;
        const std::size_t bytes = static_cast<std::size_t>(stage_slots) * pl->stride_bytes;
        auto ws = c.alloc_ws(bytes);
        ptr = ws.data;
        out.planes.planes[out.planes.plane_count++] = kernels::moe::cache::Plane{
            pl->src, static_cast<std::byte*>(ws.data), pl->stride_bytes};
    };
    if (is_gate_up) {
        stage_ptr(out.experts.w13);
        stage_ptr(out.experts.w13_scale);
        stage_ptr(out.experts.w13_svh);
        if (out.experts.w13_format == weights::QuantFormat::exl3) {
            stage_ptr(out.experts.w2_scale);
        }
        const void* f13 = out.experts.w13_factor;
        stage_ptr(f13);
        out.experts.w13_factor = static_cast<const float*>(f13);
    } else {
        stage_ptr(out.experts.w2);
        if (out.experts.w2_format != weights::QuantFormat::exl3) {
            stage_ptr(out.experts.w2_scale);
        }
        stage_ptr(out.experts.w2_svh);
        const void* f2 = out.experts.w2_factor;
        stage_ptr(f2);
        out.experts.w2_factor = static_cast<const float*>(f2);
    }
    return out;
}

struct MissContext {
    const kernels::moe::cache::Table* cache = nullptr;
    const weights::PrefillMissStage* prefill_stage = nullptr;
    const kernels::moe::RouteWork* miss_work = nullptr;
    const std::int32_t* miss_experts = nullptr;
    const std::int32_t* miss_exp_n = nullptr;
    int max_tiles = 0;
    int max_misses = 0;
    bool active = false;
};

bool is_block_scaled_moe_fmt(weights::QuantFormat fmt) noexcept {
    return weights::has_cap(fmt, weights::QuantCap::block_scaled);
}

template <typename LaunchFn>
void dispatch_stage_with_misses(Ctx& c, const weights::Expert& experts, bool is_gate_up,
                                const kernels::moe::RouteWork& work, const MissContext* miss,
                                const kernels::moe::LaunchConfig& policy,
                                const kernels::moe::Shape& shape, LaunchFn&& launch_fn) {
    auto stage_scope = c.scope();
    const bool reserve_stage =
        (miss != nullptr && miss->cache != nullptr && miss->prefill_stage == nullptr);
    const int stage_slots =
        reserve_stage
            ? (c.is_measuring() ? std::min(k_prefill_stage_slots, shape.experts)
                                : std::min(k_prefill_stage_slots, std::max(1, miss->max_misses)))
            : 0;
    StageBinding stage{};
    kernels::moe::RouteWork batch_work = work;
    std::int32_t* batch_count = nullptr;
    if (reserve_stage) {
        stage = bind_stage(c, experts, *miss->cache, is_gate_up, stage_slots);
        const std::size_t tile_ws_bytes =
            static_cast<std::size_t>(miss->max_tiles) * sizeof(kernels::moe::TileArgs) +
            2 * sizeof(std::int32_t);
        auto bws = c.alloc_ws(tile_ws_bytes);
        if (!c.is_measuring()) {
            batch_work.tiles = static_cast<kernels::moe::TileArgs*>(bws.data);
            batch_work.tiles_n = reinterpret_cast<std::int32_t*>(batch_work.tiles + miss->max_tiles);
            batch_count = batch_work.tiles_n + 1;
        }
    }
    if (c.is_measuring()) return;
    launch_fn(experts, work);
    if (miss == nullptr || !miss->active) return;
    if (miss->prefill_stage != nullptr) {
        launch_fn(miss->prefill_stage->staged_experts, *miss->miss_work);
        return;
    }
    if (miss->max_misses <= 0) return;
    const int batches = math::ceil_div(miss->max_misses, stage_slots);
    for (int b = 0; b < batches; ++b) {
        kernels::moe::cache::stage_batch(
            shape.experts, miss->miss_work->tiles, miss->miss_work->tiles_n, miss->miss_experts,
            miss->miss_exp_n, b * stage_slots, stage_slots, batch_work.tiles, batch_work.tiles_n,
            batch_count, stage.planes, policy.sms, c.stream);
        launch_fn(stage.experts, batch_work);
    }
}

void run_prefill_stage(Ctx& c, const weights::Expert& experts, weights::QuantFormat fmt,
                       weights::GateUpLayout layout, bool is_gate_up, const std::uint16_t* in_bf16,
                       int q_rows, int q_cols, int tokens, const kernels::moe::RouteWork& work,
                       const MissContext* miss, std::uint16_t* out_bf16,
                       const kernels::moe::LaunchConfig& policy, const kernels::moe::Shape& shape,
                       bool force_bf16 = false, const Float2* delta_gu = nullptr) {
    force_bf16 = force_bf16 || (delta_gu != nullptr);
    const bool has_non_nvfp4_factor =
        (fmt != weights::QuantFormat::nvfp4) &&
        ((is_gate_up ? experts.w13_factor : experts.w2_factor) != nullptr);
    const PrefillGemmKind kind = pick_moe_path({.format = fmt,
                                                .layout = layout,
                                                .is_gate_up = is_gate_up,
                                                .rows = tokens,
                                                .launch = policy,
                                                .shape = shape,
                                                .force_bf16 = force_bf16,
                                                .has_non_nvfp4_factor = has_non_nvfp4_factor});
    const int mma_min_tokens =
        (fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::mxfp4)
            ? k_w4a4_min_tokens
            : (kernels::moe::k_max_decode_m + 1);
    if (!c.is_measuring()) {
        if (is_block_scaled_moe_fmt(fmt) && tokens >= mma_min_tokens) {
            const bool hit_120a = (kind == PrefillGemmKind::nvfp4 ||
                                   kind == PrefillGemmKind::mxfp4_120a ||
                                   kind == PrefillGemmKind::mxfp8_120a);
            if (hit_120a) {
                perf::state().moe_mma().hit(true);
            } else if (policy.block_scaled_mma) {
                perf::state().moe_mma().hit(
                    false,
                    force_bf16 ? "lora delta requires bf16"
                               : "block-scaled moe wgemm unsupported",
                    !force_bf16);
            }
        }
        if (kind == PrefillGemmKind::bf16 && fmt != weights::QuantFormat::bf16 && !force_bf16) {
            perf::state().note("moe_prefill_bf16_fallback",
                               "nn::MoE quantized prefill fell back to bf16 dequant");
        }
    }

    auto tmp = c.scope();
    auto dispatch = [&](auto&& launch_fn) {
        dispatch_stage_with_misses(c, experts, is_gate_up, work, miss, policy, shape, launch_fn);
    };

    switch (kind) {
        case PrefillGemmKind::nvfp4: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols / 2);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 16);
            auto q_factors = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_nvfp4(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             q_factors.data, c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_nvfp4 : kernels::moe::wgemm_down_nvfp4;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, q_factors.data, tokens, rw, out_bf16, policy,
                   c.stream);
            });
            return;
        }
        case PrefillGemmKind::mxfp4_120a: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols / 2);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 32);
            if (!c.is_measuring()) {
                kernels::moe::quantize_mxfp4(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_mxfp4 : kernels::moe::wgemm_down_mxfp4;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::mxfp8_120a: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 32);
            if (!c.is_measuring()) {
                kernels::moe::quantize_mxfp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             c.stream);
            }
            const auto fn = is_gate_up ? kernels::moe::wgemm_gate_up_mxfp8_120a
                                       : kernels::moe::wgemm_down_mxfp8_120a;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::fp8: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                           c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_fp8 : kernels::moe::wgemm_down_fp8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::q8: {
            auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
            auto q_ds = c.alloc<float>(q_rows, (q_cols / 32) * 2);
            if (!c.is_measuring()) {
                kernels::moe::quantize_q8(in_bf16, q_rows, q_cols, q_codes.data, q_ds.data,
                                          c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_q8 : kernels::moe::wgemm_down_q8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_ds.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::int8: {
            auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                            c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_int8 : kernels::moe::wgemm_down_int8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::bf16: {
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                if (is_gate_up) {
                    kernels::moe::wgemm_gate_up(ex, in_bf16, tokens, rw, out_bf16, policy, c.stream,
                                                delta_gu);
                } else {
                    kernels::moe::wgemm_down(ex, in_bf16, tokens, rw, out_bf16, policy, c.stream);
                }
            });
            return;
        }
    }
}

void validate_prefill_optional_tensors(const Ctx& c, const kernels::moe::Shape& shape, int tokens,
                                       Tensor<const float> router_logits,
                                       Tensor<std::int32_t> top_idx_out, const char* op) {
    const bool has_logits = !router_logits.empty() || router_logits.data != nullptr ||
                            router_logits.rows != 0 || router_logits.cols != 0;
    if (has_logits) {
        if (router_logits.rows != tokens || router_logits.cols != shape.experts) {
            throw std::invalid_argument(std::string(op) + ": router_logits shape mismatch");
        }
        if (!c.is_measuring() && !router_logits.has_data()) {
            throw std::invalid_argument(std::string(op) + ": router_logits missing data");
        }
    }
    const bool has_top_idx = !top_idx_out.empty() || top_idx_out.data != nullptr ||
                             top_idx_out.rows != 0 || top_idx_out.cols != 0;
    if (has_top_idx) {
        if (top_idx_out.rows != tokens || top_idx_out.cols != shape.top_k) {
            throw std::invalid_argument(std::string(op) + ": top_idx_out shape mismatch");
        }
        if (!c.is_measuring() && !top_idx_out.has_data()) {
            throw std::invalid_argument(std::string(op) + ": top_idx_out missing data");
        }
    }
}

void run_prefill_routed_impl(const MoE& self, Ctx& c, Tensor<const Bf16> x,
                             Tensor<const float> router_logits, Tensor<Bf16> down_out,
                             Tensor<float> wts_out, Tensor<Bf16> combine_out,
                             const kernels::moe::Workspace& ws,
                             const kernels::moe::cache::Table* cache,
                             std::optional<RouterScore> score,
                             const std::uint8_t* alt_bias_mask,
                             const weights::PrefillMissStage* prefill_miss_stage,
                             Tensor<std::int32_t> top_idx_out) {
    const gpu::Facts& f = detail::resolve_facts(self.facts);
    const gpu::Paths& p = detail::resolve_paths(self.paths);
    const int tokens = x.rows;
    const bool use_stage = (prefill_miss_stage != nullptr);
    const bool use_cache = (!use_stage && cache != nullptr && cache->active());
    const bool reserve_cache =
        (!use_stage && cache != nullptr && (c.is_measuring() ? cache->is_backed() : cache->active()));
    const bool has_lora_up = (self.lora != nullptr && self.lora->has_up());
    const bool has_lora_down = (self.lora != nullptr && self.lora->has_down());

    auto tmp = c.scope();
    Tensor<std::int32_t> idx_buf{};
    std::int32_t* idx_ptr = top_idx_out.data;
    if (top_idx_out.empty()) {
        idx_buf = c.alloc<std::int32_t>(tokens, self.shape.top_k);
        idx_ptr = idx_buf.data;
    }

    kernels::moe::Workspace route_ws = ws;
    if (route_ws.scratch == nullptr) {
        auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, self.shape));
        route_ws.scratch = rw.data;
        route_ws.scratch_bytes = rw.bytes;
    }

    const float* logits = router_logits.data;
    Tensor<float> logits_buf{};
    if (router_logits.empty() && self.router_w != nullptr) {
        logits_buf = c.alloc<float>(tokens, self.shape.experts);
        run_router_proj(c, x, self.router_w, self.shape.experts, self.shape.hidden, logits_buf,
                        self.blas_workspace_bytes, f, p);
        logits = logits_buf.data;
    }

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_out.data);
    const bool use_exl3_v2 =
        !use_stage && !has_lora_up &&
        kernels::moe::exl3_prefill_v2_supported(self.experts, self.shape);
    const kernels::moe::LaunchConfig pol = moe_launch_config(f, p);
    const bool use_mxfp4_w4a8 =
        tokens > kernels::dense::k_max_batch_decode_m &&
        !use_exl3_v2 && !has_lora_up && !has_lora_down &&
        self.experts.w13_factor == nullptr && self.experts.w2_factor == nullptr &&
        self.experts.w13_format == weights::QuantFormat::mxfp4 &&
        self.experts.w2_format == weights::QuantFormat::mxfp4 &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(self.experts.w13_format, self.experts.gate_up,
                                                 true, pol, self.shape) &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(self.experts.w2_format,
                                                 weights::GateUpLayout::nongated, false, pol,
                                                 self.shape);

    kernels::moe::RouteWork work{};
    if (!c.is_measuring()) {
        work = kernels::moe::bind_route_work(route_ws, tokens, self.shape);
        if (use_mxfp4_w4a8 && tokens > 512) work.tile_rows = 96;
        const RouterScore active_score = score.value_or(self.router_score);
        kernels::moe::topk(logits, self.router_bias, tokens, idx_ptr, wts_out.data, work.counts,
                           c.stream, self.shape, active_score, self.routed_scaling_factor,
                           self.router_bias_alt, alt_bias_mask);
        kernels::moe::route(idx_ptr, tokens, work, c.stream);
    }

    Tensor<Bf16> act{};
    if (!use_mxfp4_w4a8) {
        act = c.alloc<Bf16>(tokens * self.shape.top_k, self.shape.inter);
    }
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    if (use_exl3_v2 && !reserve_cache) {
        const bool shared_suh =
            (self.experts.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
        const bool nongated = (self.experts.gate_up == weights::GateUpLayout::nongated);
        const bool split_gu_suh =
            !shared_suh && !nongated &&
            ((self.experts.exl3_flags & weights::k_exl3_flag_shared_gu_suh) == 0u);
        {
            auto xh_sc = c.scope();
            Tensor<std::uint16_t> xh_buf{};
            std::uint16_t* xh_pairs = down_u16;
            if (shared_suh) {
                xh_buf = c.alloc<std::uint16_t>(tokens, self.shape.hidden);
            } else if (split_gu_suh) {
                auto ws_pairs = c.alloc_ws(
                    kernels::moe::exl3_prefill_rot_pairs_bytes(tokens, self.shape, true));
                xh_pairs = static_cast<std::uint16_t*>(ws_pairs.data);
            }
            if (!c.is_measuring()) {
                if (shared_suh) {
                    kernels::moe::exl3_prefill_rot_x(x_u16, tokens, self.experts.w13_scale,
                                                     xh_buf.data, self.shape.hidden, c.stream);
                    kernels::moe::exl3_wgemm_gate_up_v2(self.experts, xh_buf.data, tokens, work,
                                                        act_u16, c.stream);
                } else {
                    kernels::moe::exl3_prefill_rot_pairs(x_u16, tokens, self.experts.w13_scale,
                                                         work, xh_pairs, split_gu_suh, c.stream);
                    kernels::moe::exl3_wgemm_gate_up_v2_pairs(self.experts, xh_pairs, tokens, work,
                                                              act_u16, c.stream);
                }
            }
        }
        if (!c.is_measuring()) {
            kernels::moe::exl3_wgemm_down_v2(self.experts, act_u16, tokens, work, down_u16,
                                             c.stream);
        }
    } else {
        const bool reserve_cache_split = (!use_stage && cache != nullptr && cache->is_backed());
        const bool reserve_split = use_stage || reserve_cache_split;
        kernels::moe::RouteWork hit_work = work;
        kernels::moe::RouteWork miss_work = work;
        kernels::moe::RouteWork wave_work = work;
        MissContext miss_ctx{};
        auto split_scope = c.scope();
        if (reserve_split) {
            const int max_tiles = kernels::moe::tiles_capacity(tokens, self.shape);
            const std::size_t one_bytes =
                math::align_up(static_cast<std::size_t>(max_tiles) *
                                       sizeof(kernels::moe::TileArgs) +
                                   sizeof(std::int32_t),
                               std::size_t{256});
            auto hit_ws = c.alloc_ws(one_bytes);
            auto miss_ws = c.alloc_ws(one_bytes);
            miss_ctx.miss_work = &miss_work;
            miss_ctx.max_tiles = max_tiles;
            if (use_stage) {
                auto wave_ws = c.alloc_ws(one_bytes);
                const bool stage_active = (prefill_miss_stage->slot_table_dev != nullptr &&
                                           prefill_miss_stage->miss_slot_map_dev != nullptr);
                miss_ctx.prefill_stage = stage_active ? prefill_miss_stage : nullptr;
                miss_ctx.active = stage_active;
                if (!c.is_measuring() && stage_active) {
                    hit_work.tiles = static_cast<kernels::moe::TileArgs*>(hit_ws.data);
                    hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
                    miss_work.tiles = static_cast<kernels::moe::TileArgs*>(miss_ws.data);
                    miss_work.tiles_n =
                        reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
                    wave_work.tiles = static_cast<kernels::moe::TileArgs*>(wave_ws.data);
                    wave_work.tiles_n =
                        reinterpret_cast<std::int32_t*>(wave_work.tiles + max_tiles);
                    kernels::moe::cache::split_tiles_by_slot_map(
                        prefill_miss_stage->slot_table_dev, prefill_miss_stage->miss_slot_map_dev,
                        self.shape.experts, work, hit_work.tiles, hit_work.tiles_n, miss_work.tiles,
                        miss_work.tiles_n, c.stream);
                }
            } else {
                auto exp_ws = c.alloc_ws(static_cast<std::size_t>(self.shape.experts + 1) *
                                         sizeof(std::int32_t));
                miss_ctx.cache = cache;
                miss_ctx.active = use_cache;
                const int unique_max = std::min(self.shape.experts, tokens * self.shape.top_k);
                miss_ctx.max_misses =
                    std::min(unique_max, std::max(0, cache->experts - cache->min_occupied_slots));
                if (!c.is_measuring() && use_cache) {
                    hit_work.tiles = static_cast<kernels::moe::TileArgs*>(hit_ws.data);
                    hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
                    miss_work.tiles = static_cast<kernels::moe::TileArgs*>(miss_ws.data);
                    miss_work.tiles_n =
                        reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
                    auto* miss_exp = static_cast<std::int32_t*>(exp_ws.data);
                    auto* miss_exp_n = miss_exp + self.shape.experts;
                    miss_ctx.miss_experts = miss_exp;
                    miss_ctx.miss_exp_n = miss_exp_n;
                    kernels::moe::cache::split_tiles(*cache, work, hit_work.tiles, hit_work.tiles_n,
                                                     miss_work.tiles, miss_work.tiles_n, miss_exp,
                                                     miss_exp_n, c.stream);
                }
            }
        }
        const bool multi_wave_stage =
            use_stage && (c.is_measuring() ||
                          (miss_ctx.active && prefill_miss_stage->wave_count > 1 &&
                           prefill_miss_stage->wave_slots > 0));
        const MissContext* miss_ptr = reserve_split ? &miss_ctx : nullptr;
        if (use_exl3_v2) {
            auto exl3_sc = c.scope();
            const bool shared_suh =
                (self.experts.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
            const bool nongated = (self.experts.gate_up == weights::GateUpLayout::nongated);
            const bool split_gu_suh =
                !shared_suh && !nongated &&
                ((self.experts.exl3_flags & weights::k_exl3_flag_shared_gu_suh) == 0u);
            {
                auto xh_sc = c.scope();
                Tensor<std::uint16_t> xh_buf{};
                std::uint16_t* xh_pairs = down_u16;
                if (shared_suh) {
                    xh_buf = c.alloc<std::uint16_t>(tokens, self.shape.hidden);
                    if (!c.is_measuring()) {
                        kernels::moe::exl3_prefill_rot_x(x_u16, tokens, self.experts.w13_scale,
                                                         xh_buf.data, self.shape.hidden, c.stream);
                    }
                } else if (split_gu_suh) {
                    auto ws_pairs = c.alloc_ws(
                        kernels::moe::exl3_prefill_rot_pairs_bytes(tokens, self.shape, true));
                    xh_pairs = static_cast<std::uint16_t*>(ws_pairs.data);
                }
                dispatch_stage_with_misses(
                    c, self.experts, true, hit_work, miss_ptr, pol, self.shape,
                    [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                        if (shared_suh) {
                            kernels::moe::exl3_wgemm_gate_up_v2(ex, xh_buf.data, tokens, rw,
                                                                act_u16, c.stream);
                        } else {
                            kernels::moe::exl3_prefill_rot_pairs(x_u16, tokens, ex.w13_scale, rw,
                                                                 xh_pairs, split_gu_suh, c.stream);
                            kernels::moe::exl3_wgemm_gate_up_v2_pairs(ex, xh_pairs, tokens, rw,
                                                                      act_u16, c.stream);
                        }
                    });
            }
            dispatch_stage_with_misses(
                c, self.experts, false, hit_work, miss_ptr, pol, self.shape,
                [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                    kernels::moe::exl3_wgemm_down_v2(ex, act_u16, tokens, rw, down_u16, c.stream);
                });
        } else if (use_mxfp4_w4a8) {
            auto w4a8_sc = c.scope();
            auto x_codes = c.alloc<std::uint8_t>(tokens, self.shape.hidden);
            auto x_scales = c.alloc<std::uint8_t>(tokens, self.shape.hidden / 32);
            const int act_rows = tokens * self.shape.top_k;
            auto act_codes = c.alloc<std::uint8_t>(act_rows, self.shape.inter);
            auto act_scales = c.alloc<std::uint8_t>(act_rows, self.shape.inter / 32);
            if (!c.is_measuring()) {
                perf::state().moe_mma().hit(true);
                kernels::moe::quantize_mxfp8(x_u16, tokens, self.shape.hidden, x_codes.data,
                                             x_scales.data, c.stream);
            }
            auto run_w4a8_pair = [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                kernels::moe::wgemm_gate_up_mxfp4_w4a8_quant(ex, x_codes.data, x_scales.data,
                                                             tokens, rw, act_codes.data,
                                                             act_scales.data, pol, c.stream);
                kernels::moe::wgemm_down_mxfp4_w4a8(ex, act_codes.data, act_scales.data, tokens,
                                                    rw, down_u16, pol, c.stream);
            };
            if (multi_wave_stage) {
                if (!c.is_measuring()) {
                    run_w4a8_pair(self.experts, hit_work);
                    for (int w = 0; w < prefill_miss_stage->wave_count; ++w) {
                        const weights::Expert wave_ex =
                            (prefill_miss_stage->waves != nullptr)
                                ? prefill_miss_stage->waves->prepare_wave(w, c.stream)
                                : prefill_miss_stage->staged_experts;
                        kernels::moe::cache::filter_miss_tiles_wave(
                            miss_work, w * prefill_miss_stage->wave_slots,
                            prefill_miss_stage->wave_slots, wave_work.tiles, wave_work.tiles_n,
                            c.stream);
                        run_w4a8_pair(wave_ex, wave_work);
                        if (prefill_miss_stage->waves != nullptr) {
                            prefill_miss_stage->waves->finish_wave(w, c.stream);
                        }
                    }
                }
            } else {
                dispatch_stage_with_misses(
                    c, self.experts, true, hit_work, miss_ptr, pol, self.shape,
                    [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                        kernels::moe::wgemm_gate_up_mxfp4_w4a8_quant(
                            ex, x_codes.data, x_scales.data, tokens, rw, act_codes.data,
                            act_scales.data, pol, c.stream);
                    });
                dispatch_stage_with_misses(
                    c, self.experts, false, hit_work, miss_ptr, pol, self.shape,
                    [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                        kernels::moe::wgemm_down_mxfp4_w4a8(ex, act_codes.data, act_scales.data,
                                                            tokens, rw, down_u16, pol, c.stream);
                    });
                if (!c.is_measuring() && use_stage && miss_ctx.active &&
                    prefill_miss_stage->waves != nullptr) {
                    prefill_miss_stage->waves->finish_wave(0, c.stream);
                }
            }
        } else {
            auto up_lora_scope = c.scope();
            Tensor<Float2> delta_gu{};
            if (has_lora_up) {
                delta_gu = c.alloc<Float2>(tokens * self.shape.top_k, self.shape.inter);
                auto z_scope = c.scope();
                auto z_up = c.alloc<float>(tokens * self.shape.top_k, self.lora->max_up_rank());
                if (!c.is_measuring()) {
                    kernels::moe::lora_gate_up_prefill(x_u16, tokens, idx_ptr, work, *self.lora,
                                                       delta_gu.data, z_up.data, self.shape,
                                                       c.stream);
                }
            }
            const Float2* dgu = has_lora_up ? delta_gu.data : nullptr;
            if (multi_wave_stage) {
                if (!c.is_measuring() && !act.empty()) {
                    CUDA_CHECK(cudaMemsetAsync(act.data, 0, act.bytes(), c.stream));
                }
                auto run_pair = [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                    run_prefill_stage(c, ex, ex.w13_format, ex.gate_up, true, x_u16, tokens,
                                      self.shape.hidden, tokens, rw, nullptr, act_u16, pol,
                                      self.shape, has_lora_up, dgu);
                    run_prefill_stage(c, ex, ex.w2_format, weights::GateUpLayout::interleaved,
                                      false, act_u16, tokens * self.shape.top_k, self.shape.inter,
                                      tokens, rw, nullptr, down_u16, pol, self.shape);
                };
                run_pair(self.experts, hit_work);
                if (!c.is_measuring()) {
                    for (int w = 0; w < prefill_miss_stage->wave_count; ++w) {
                        const weights::Expert wave_ex =
                            (prefill_miss_stage->waves != nullptr)
                                ? prefill_miss_stage->waves->prepare_wave(w, c.stream)
                                : prefill_miss_stage->staged_experts;
                        kernels::moe::cache::filter_miss_tiles_wave(
                            miss_work, w * prefill_miss_stage->wave_slots,
                            prefill_miss_stage->wave_slots, wave_work.tiles, wave_work.tiles_n,
                            c.stream);
                        run_pair(wave_ex, wave_work);
                        if (prefill_miss_stage->waves != nullptr) {
                            prefill_miss_stage->waves->finish_wave(w, c.stream);
                        }
                    }
                }
            } else {
                run_prefill_stage(c, self.experts, self.experts.w13_format, self.experts.gate_up,
                                  true, x_u16, tokens, self.shape.hidden, tokens, hit_work,
                                  miss_ptr, act_u16, pol, self.shape, has_lora_up, dgu);
                up_lora_scope.rewind();
                run_prefill_stage(c, self.experts, self.experts.w2_format,
                                  weights::GateUpLayout::interleaved, false, act_u16,
                                  tokens * self.shape.top_k, self.shape.inter, tokens, hit_work,
                                  miss_ptr, down_u16, pol, self.shape);
                if (!c.is_measuring() && use_stage && miss_ctx.active &&
                    prefill_miss_stage->waves != nullptr) {
                    prefill_miss_stage->waves->finish_wave(0, c.stream);
                }
            }
        }
    }

    if (combine_out.empty()) return;
    auto* out_u16 = reinterpret_cast<std::uint16_t*>(combine_out.data);
    if (!c.is_measuring()) {
        kernels::moe::combine(down_u16, wts_out.data, tokens, out_u16, c.stream, self.shape);
    }
    if (has_lora_down) {
        auto down_lora_scope = c.scope();
        const int r_down = self.lora->max_down_rank();
        auto slot_to_pos = c.alloc<std::int32_t>(tokens * self.shape.top_k, 1);
        auto z_down = c.alloc<float>(tokens * self.shape.top_k, r_down);
        auto z_sum = c.alloc<float>(tokens, r_down);
        if (!c.is_measuring()) {
            kernels::moe::lora_down_prefill(act_u16, tokens, idx_ptr, wts_out.data, work,
                                            *self.lora, out_u16, slot_to_pos.data, z_down.data,
                                            z_sum.data, self.shape, c.stream);
        }
    }
}

}  // namespace

kernels::moe::WorkspaceBytes MoE::workspace_bytes(int max_m,
                                                  int max_prefill_tokens) const noexcept {
    kernels::moe::WorkspaceBytes wb = kernels::moe::workspace_bytes(
        moe_launch_config(detail::resolve_facts(facts), detail::resolve_paths(paths)), max_m,
        max_prefill_tokens, shape);
    if (experts.w13_format == weights::QuantFormat::nvfp4 ||
        experts.w2_format == weights::QuantFormat::nvfp4) {
        const int nv_m = std::max(max_m, std::min(max_prefill_tokens, kernels::moe::k_nvfp4_max_decode_m));
        wb.scratch_bytes =
            std::max(wb.scratch_bytes, kernels::moe::nvfp4_bf16tc_scratch_bytes(nv_m, shape));
    }
    return wb;
}

void MoE::decode(Ctx& c, const MoeDecodeArgs& args) const {
    const Tensor<const Bf16> x = args.x;
    const std::int32_t* const idx = args.idx;
    const float* const wts = args.wts;
    const float* const conv_w = args.conv_w;
    float* const conv_state = args.conv_state;
    float* const out_f32 = args.out_f32;
    float* const conv_hist_f32 = args.conv_hist_f32;
    const std::uint64_t* const tree_mask = args.tree_mask;
    const kernels::moe::Workspace& ws = args.ws;
    const Event down_ready = args.down_ready;
    const std::int32_t* const lora_idx = args.lora_idx;
    if (!weights::is_supported_moe_act_layout(experts.gate_up, shape.act) ||
        shape.act == Activation::swiglu7) {
        throw std::invalid_argument("MoE::decode: gate_up layout and activation mismatch");
    }
    if (x.rows <= 0) return;
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const int max_decode_rows = std::max(
        kernels::moe::k_max_decode_m,
        kernels::moe::decode_chunk_limit(
            experts, shape,
            {.has_conv = conv_w != nullptr,
             .has_tree_mask = tree_mask != nullptr,
             .has_lora_up = has_lora_up,
             .has_lora_down = has_lora_down}));
    if (x.rows > max_decode_rows || x.cols != shape.hidden) {
        throw std::invalid_argument("MoE::decode: shape mismatch");
    }
    const bool wide_nvfp4 =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_down &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, x.rows, shape);
    const bool use_exl3_v2 =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_up && !has_lora_down &&
        kernels::moe::exl3_supports_v2(experts, x.rows, shape);

    const kernels::moe::LaunchConfig pol =
        moe_launch_config(detail::resolve_facts(facts), detail::resolve_paths(paths));
    if (use_exl3_v2) {
        auto tmp = c.scope();
        auto exl3_ws = c.alloc_ws(kernels::moe::exl3_v2_scratch_bytes(x.rows, shape));
        if (c.is_measuring()) return;
        if (down_ready != nullptr) CUDA_CHECK(cudaStreamWaitEvent(c.stream, down_ready, 0));
        const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
        const float* slots = kernels::moe::exl3_up_down_slots(
            x_u16, x.rows, idx, wts, experts, exl3_ws.data, exl3_ws.bytes, pol, c.stream, shape);
        kernels::moe::exl3_reduce_slots_f32(slots, x.rows, shape.top_k, shape.hidden, out_f32,
                                            c.stream);
        return;
    }
    const bool fused_s8tc =
        !has_lora_down && kernels::moe::supports_fused_s8tc_decode(experts, x.rows, shape);

    auto tmp = c.scope();
    Tensor<Bf16> act{};
    if (!fused_s8tc) act = c.alloc<Bf16>(x.rows * shape.top_k, shape.inter);
    Tensor<Float2> delta_gu{};
    Tensor<float> z_up{};
    if (has_lora_up) {
        delta_gu = c.alloc<Float2>(x.rows * shape.top_k, shape.inter);
        z_up = c.alloc<float>(x.rows * shape.top_k, lora->max_up_rank());
    }
    Tensor<float> z_down{};
    Tensor<float> z_sum{};
    if (has_lora_down) {
        const int r_down = lora->max_down_rank();
        z_down = c.alloc<float>(x.rows * shape.top_k, r_down);
        z_sum = c.alloc<float>(x.rows, r_down);
    }
    kernels::moe::Workspace mws = ws;
    auto wb = kernels::moe::workspace_bytes(pol, x.rows, 0, shape);
    if (wide_nvfp4) {
        wb.scratch_bytes =
            std::max(wb.scratch_bytes, kernels::moe::nvfp4_down_slots_scratch_bytes(x.rows, shape));
    }
    if (!detail::bind_scratch(c, mws, wb)) return;

    const std::int32_t* const l_idx = lora_idx != nullptr ? lora_idx : idx;
    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    if (has_lora_up) {
        kernels::moe::lora_gate_up_decode(x_u16, x.rows, l_idx, *lora, delta_gu.data, z_up.data,
                                          shape, c.stream);
    }
    if (fused_s8tc) {
        kernels::moe::up_down_s8tc(x_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                                   conv_hist_f32, tree_mask, mws, pol, c.stream, shape,
                                   has_lora_up ? delta_gu.data : nullptr, nullptr, nullptr,
                                   down_ready);
        return;
    }
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    kernels::moe::up(x_u16, x.rows, idx, experts, act_u16, pol, c.stream, shape,
                     has_lora_up ? delta_gu.data : nullptr, &mws);
    if (down_ready != nullptr) CUDA_CHECK(cudaStreamWaitEvent(c.stream, down_ready, 0));
    if (has_lora_down) {
        if (tree_mask != nullptr) {
            kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, nullptr, nullptr, out_f32,
                                    nullptr, tree_mask, mws, pol, c.stream, shape);
        } else {
            kernels::moe::down(act_u16, x.rows, idx, wts, experts, nullptr, nullptr, out_f32,
                               nullptr, mws, pol, c.stream, shape);
        }
        kernels::moe::lora_down_decode(act_u16, x.rows, l_idx, wts, *lora, conv_w, conv_state,
                                       out_f32, conv_hist_f32, tree_mask, z_down.data, z_sum.data,
                                       shape, c.stream);
    } else if (tree_mask != nullptr) {
        kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                                conv_hist_f32, tree_mask, mws, pol, c.stream, shape);
    } else {
        kernels::moe::down(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                           conv_hist_f32, mws, pol, c.stream, shape);
    }
}

void MoE::decode_chunked(Ctx& c, const MoeDecodeArgs& args) const {
    const Tensor<const Bf16> x = args.x;
    if (x.rows <= 0) return;
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const int step = kernels::moe::decode_chunk_limit(
        experts, shape, {.has_lora_up = has_lora_up, .has_lora_down = has_lora_down});
    if (x.rows <= step) {
        decode(c, MoeDecodeArgs{
                      .x = x,
                      .idx = args.idx,
                      .wts = args.wts,
                      .out_f32 = args.out_f32,
                      .ws = args.ws,
                      .lora_idx = args.lora_idx,
                  });
        return;
    }
    for (int r0 = 0; r0 < x.rows; r0 += step) {
        auto sc = c.scope();
        const int chunk = std::min(step, x.rows - r0);
        const Tensor<const Bf16> x_slice{
            c.is_measuring() ? x.data : (x.data + static_cast<std::size_t>(r0) * x.cols), chunk,
            x.cols};
        const std::size_t pair_off =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.top_k);
        const std::size_t out_off =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.hidden);
        decode(c, MoeDecodeArgs{
                      .x = x_slice,
                      .idx = args.idx != nullptr ? (args.idx + pair_off) : nullptr,
                      .wts = args.wts != nullptr ? (args.wts + pair_off) : nullptr,
                      .out_f32 = args.out_f32 != nullptr ? (args.out_f32 + out_off) : nullptr,
                      .ws = args.ws,
                      .lora_idx = args.lora_idx != nullptr ? (args.lora_idx + pair_off) : nullptr,
                  });
    }
}

bool MoE::can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache,
                             const weights::PrefillMissStage* prefill_miss_stage) const noexcept {
    if (tokens <= 0) return false;
    const bool use_cache = (cache != nullptr && cache->active()) || (prefill_miss_stage != nullptr);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    if (has_lora_down) return false;
    const bool use_nvfp4_bf16tc =
        !use_cache && !has_lora_up && tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, tokens, shape);
    return !use_nvfp4_bf16tc;
}

void MoE::prefill_routed(Ctx& c, const MoePrefillArgs& args) const {
    const Tensor<const Bf16> x = args.x;
    const int tokens = x.rows;
    if (x.cols != shape.hidden || args.down_out.rows != tokens * shape.top_k ||
        args.down_out.cols != shape.hidden || args.wts_out.rows != tokens ||
        args.wts_out.cols != shape.top_k) {
        throw std::invalid_argument("MoE::prefill_routed: shape mismatch");
    }
    if (!weights::is_supported_moe_act_layout(experts.gate_up, shape.act)) {
        throw std::invalid_argument("MoE::prefill_routed: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    validate_prefill_optional_tensors(c, shape, tokens, args.router_logits, args.top_idx_out,
                                      "MoE::prefill_routed");
    if (!c.is_measuring() && args.router_logits.empty() && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill_routed: requires router_logits or router_w");
    }
    run_prefill_routed_impl(*this, c, x, args.router_logits, args.down_out, args.wts_out, {},
                            args.ws, args.cache, args.score, args.alt_bias_mask,
                            args.prefill_miss_stage, args.top_idx_out);
}

void MoE::prefill(Ctx& c, const MoePrefillArgs& args) const {
    const Tensor<const Bf16> x = args.x;
    const Tensor<const float> router_logits = args.router_logits;
    const Tensor<Bf16> out = args.out;
    const kernels::moe::Workspace& ws = args.ws;
    const kernels::moe::cache::Table* const cache = args.cache;
    const std::optional<RouterScore> score = args.score;
    const std::uint8_t* const alt_bias_mask = args.alt_bias_mask;
    const weights::PrefillMissStage* const prefill_miss_stage = args.prefill_miss_stage;
    const Tensor<std::int32_t> top_idx_out = args.top_idx_out;
    if (x.cols != shape.hidden || out.rows != x.rows || out.cols != shape.hidden) {
        throw std::invalid_argument("MoE::prefill: shape mismatch");
    }
    if (!weights::is_supported_moe_act_layout(experts.gate_up, shape.act)) {
        throw std::invalid_argument("MoE::prefill: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    const int tokens = x.rows;
    validate_prefill_optional_tensors(c, shape, tokens, router_logits, top_idx_out, "MoE::prefill");
    if (!c.is_measuring() && router_logits.empty() && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill: requires router_logits or router_w");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    const bool use_cache =
        (cache != nullptr && (c.is_measuring() ? cache->is_backed() : cache->active())) ||
        (prefill_miss_stage != nullptr);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const bool nvfp4_bf16tc_eligible =
        !has_lora_up && !has_lora_down && top_idx_out.empty() &&
        tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, tokens, shape);
    const bool use_nvfp4_bf16tc = !use_cache && nvfp4_bf16tc_eligible;
    if (use_nvfp4_bf16tc || (c.is_measuring() && nvfp4_bf16tc_eligible)) {
        auto tmp = c.scope();
        auto idx = c.alloc<std::int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto act = c.alloc<Bf16>(tokens * shape.top_k, shape.inter);
        auto out_f32 = c.alloc<float>(tokens, shape.hidden);
        auto counts = c.alloc<std::int32_t>(shape.experts, 1);

        const float* logits = router_logits.data;
        Tensor<float> logits_buf{};
        if (router_logits.empty() && router_w != nullptr) {
            logits_buf = c.alloc<float>(tokens, shape.experts);
            run_router_proj(c, x, router_w, shape.experts, shape.hidden, logits_buf,
                            blas_workspace_bytes, f, p);
            logits = logits_buf.data;
        }

        const kernels::moe::LaunchConfig pol = moe_launch_config(f, p);
        kernels::moe::Workspace mws = ws;
        kernels::moe::WorkspaceBytes wb{};
        wb.scratch_bytes = kernels::moe::nvfp4_down_slots_scratch_bytes(tokens, shape);
        if (!detail::bind_scratch(c, mws, wb)) {
            if (use_nvfp4_bf16tc) return;
        } else {
            const RouterScore active_score = score.value_or(router_score);
            kernels::moe::topk(logits, router_bias, tokens, idx.data, wts.data, counts.data,
                               c.stream, shape, active_score, routed_scaling_factor,
                               router_bias_alt, alt_bias_mask);
            const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
            kernels::moe::up_nvfp4_bf16tc(x_u16, tokens, idx.data, experts, act_u16, &mws, pol,
                                          c.stream, shape);
            kernels::moe::down_nvfp4_bf16tc(act_u16, tokens, idx.data, wts.data, experts, nullptr,
                                            nullptr, out_f32.data, nullptr, nullptr, mws, pol,
                                            c.stream, shape);
            kernels::norm::f32_to_bf16(out_f32.data, detail::as_bf16(out.data), out.numel(),
                                       c.stream);
            perf::state().moe_mma().hit(true);
            return;
        }
    }

    auto tmp = c.scope();
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto down_buf = c.alloc<Bf16>(tokens * shape.top_k, shape.hidden);
    run_prefill_routed_impl(*this, c, x, router_logits, down_buf, wts, out, ws, cache, score,
                            alt_bias_mask, prefill_miss_stage, top_idx_out);
}

void run_moe_layer(Ctx& c, const MoeLayerWeights& mw, const MoeLayerArgs& args) {
    auto sc = c.scope();
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const gpu::Paths& p = detail::resolve_paths(args.paths);
    const int tokens = args.x.rows;
    const int hidden = args.shape.hidden;
    const int sh_inter = args.shared_inter;
    const kernels::moe::Shape shape = args.shape;
    const auto mpol = moe_launch_config(f, p);
    const kernels::moe::cache::Table& cache = mw.cache;

    const bool has_shared = (mw.shared_down.data != nullptr && sh_inter > 0);
    const bool has_shared_gate = (has_shared && mw.shared_gate_inp.data != nullptr);
    auto shared_gate_logit = has_shared_gate ? c.alloc<Bf16>(tokens, 1) : Tensor<Bf16>{};
    auto shared_out = has_shared ? c.alloc<Bf16>(tokens, hidden) : Tensor<Bf16>{};
    auto sh_g = has_shared ? c.alloc<Bf16>(tokens, sh_inter) : Tensor<Bf16>{};
    auto sh_u = has_shared ? c.alloc<Bf16>(tokens, sh_inter) : Tensor<Bf16>{};

    const bool prefer_a16_decode = !args.is_prefill;
    auto run_shared = [&](Ctx& sh_c, bool skip_gate_logit) {
        if (!has_shared) return;
        if (has_shared_gate && !skip_gate_logit) {
            run_dense_proj(sh_c, args.x, mw.shared_gate_inp, shared_gate_logit, f, p, false, 0,
                           prefer_a16_decode);
        }
        const bool fused_mx_swiglu =
            kernels::dense::supports_mx_mma_pair(mw.shared_gate, mw.shared_up, tokens, f, p);
        const bool fused_fp8_swiglu =
            !fused_mx_swiglu && kernels::dense::supports_fp8_a16(mw.shared_gate, tokens) &&
            kernels::dense::supports_fp8_a16(mw.shared_up, tokens);
        if (fused_mx_swiglu) {
            auto sw_sc = sh_c.scope();
            const std::size_t ws_b = kernels::dense::mx_mma_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, f, true);
            auto ws = ws_b > 0 ? sh_c.alloc_ws(ws_b) : Workspace{};
            if (!sh_c.is_measuring()) {
                const kernels::dense::MxMmaWorkspace mws{ws.data, ws.bytes};
                kernels::dense::mx_mma_gate_up_bf16(detail::as_bf16(args.x.data), tokens,
                                                    mw.shared_gate, mw.shared_up,
                                                    detail::as_bf16(sh_g.data), f, p, sh_c.stream,
                                                    mws);
            }
        } else if (fused_fp8_swiglu) {
            auto sw_sc = sh_c.scope();
            const std::size_t ws_b = kernels::dense::fp8_a16_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, f, true);
            auto ws = ws_b > 0 ? sh_c.alloc_ws(ws_b) : Workspace{};
            if (!sh_c.is_measuring()) {
                const kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
                kernels::dense::fp8_a16_swiglu_bf16(detail::as_bf16(args.x.data), tokens,
                                                    mw.shared_gate, mw.shared_up,
                                                    detail::as_bf16(sh_g.data), sh_inter, fws, f,
                                                    p, sh_c.stream);
            }
        } else {
            run_dense_proj(sh_c, args.x, mw.shared_gate, sh_g, f, p, false, 0, prefer_a16_decode);
            run_dense_proj(sh_c, args.x, mw.shared_up, sh_u, f, p, false, 0, prefer_a16_decode);
            if (!sh_c.is_measuring()) {
                kernels::norm::swiglu_split(detail::as_bf16(sh_g.data), detail::as_bf16(sh_u.data),
                                            detail::as_bf16(sh_g.data),
                                            static_cast<std::size_t>(tokens) * sh_inter,
                                            sh_c.stream);
            }
        }
        run_dense_proj(sh_c, sh_g, mw.shared_down, shared_out, f, p, false, 0, prefer_a16_decode);
    };

    const bool use_spill_moe = (args.spill_moe != nullptr && mw.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && !c.is_measuring() && args.active_spill_prefill != nullptr &&
        args.active_spill_prefill->is_staged();
    const bool has_expert_lora = !mw.expert_lora.empty();
    const int decode_limit = kernels::moe::decode_chunk_limit(mw.experts, shape);
    const bool can_s8tc =
        !use_spill_moe && !has_expert_lora &&
        kernels::moe::supports_fused_s8tc_decode(mw.experts, tokens, shape);
    const bool can_nvfp4 =
        !use_spill_moe && !has_expert_lora &&
        kernels::moe::supports_nvfp4_bf16tc_decode(mw.experts, tokens, shape);
    const bool allow_chunked_decode = (mw.experts.w13_format == weights::QuantFormat::nvfp4 ||
                                       mw.experts.w13_format == weights::QuantFormat::mxfp4);
    const SpillRoute route =
        use_spill_moe
            ? route_spill_moe(c, args.is_prefill, tokens, args.active_spill_prefill)
            : [&]() noexcept -> SpillRoute {
                  const bool pf = use_prefill_moe_path({.is_prefill = args.is_prefill,
                                                        .tokens = tokens,
                                                        .decode_limit = decode_limit,
                                                        .cache_active = cache.active(),
                                                        .live_slots = cache.min_occupied_slots,
                                                        .fetch_scratch_slots = cache.fetch_scratch_slots,
                                                        .experts = shape.experts,
                                                        .top_k = shape.top_k,
                                                        .allow_chunked_decode = allow_chunked_decode});
                  return {.run_decode = !pf, .run_prefill = pf};
              }();

    auto run_decode_branch = [&]() {
        auto dec_sc = c.scope();
        auto top_idx = c.alloc<std::int32_t>(tokens, shape.top_k);
        auto top_wts = c.alloc<float>(tokens, shape.top_k);
        auto slot_idx = (cache.is_backed() || use_spill_moe)
                            ? c.alloc<std::int32_t>(tokens, shape.top_k)
                            : Tensor<std::int32_t>{};
        auto moe_acc = c.alloc<float>(tokens, hidden);
        MoE moe{mw.experts, mw.router_w, nullptr, &f, &p, shape};
        moe.lora = has_expert_lora ? &mw.expert_lora : nullptr;

        const bool piggyback_gate =
            (has_shared_gate && mw.shared_gate_inp.format == weights::QuantFormat::bf16);
        const bool aux_ready =
            args.aux_stream != nullptr && args.fork_event != nullptr && args.join_event != nullptr;
        const bool fork_shared = has_shared && aux_ready;
        Workspace shared_ws{};
        if (fork_shared) {
            Ctx sh_m = Ctx::measure();
            run_shared(sh_m, piggyback_gate);
            shared_ws = c.alloc_ws(std::max<std::size_t>(sh_m.peak_bytes, 256));
        }

        if (c.is_measuring()) {
            if (!fork_shared) run_shared(c, piggyback_gate);
            if (!can_s8tc && !can_nvfp4) {
                auto chunk_sc = c.scope();
                moe.decode_chunked(c, {.x = args.x, .ws = args.moe_ws});
            }
            if (cache.is_backed() && args.moe_cache != nullptr &&
                args.moe_cache->floor_slots < shape.experts &&
                !fits_moe_decode_cache(true, args.moe_cache->floor_slots,
                                       cache.fetch_scratch_slots, shape.experts, tokens,
                                       shape.top_k)) {
                auto pf_sc = c.scope();
                auto moe_bf16 = c.alloc<Bf16>(tokens, hidden);
                moe.prefill(c, {.x = args.x,
                                .out = moe_bf16,
                                .cache = &cache,
                                .score = args.router_score});
            }
            return;
        }

        Stream main_stream = c.stream;
        const bool use_pdl = mpol.pdl;
        const bool split_moe_fill =
            !use_spill_moe &&
            can_split_moe_fill(tokens, cache, mw.experts,
                               {.fused_s8tc = can_s8tc,
                                .aux_ready = aux_ready && *args.fork_event && *args.join_event,
                                .pdl = use_pdl});

        std::optional<cuda::StreamFork> shared_fork;
        auto launch_forked_shared = [&]() {
            shared_fork.emplace(main_stream, args.aux_stream, *args.fork_event, *args.join_event);
            Ctx aux_ctx = Ctx::over(shared_ws.data, shared_ws.bytes, shared_fork->stream(), {},
                                    c.q8_ws);
            run_shared(aux_ctx, piggyback_gate);
            if (!split_moe_fill) {
                shared_fork->mark_done();
            }
        };
        if (fork_shared && !use_spill_moe) {
            launch_forked_shared();
        }

        constexpr int k_router_strip = kernels::dense::k_max_batch_decode_m;
        for (int off = 0; off < tokens; off += k_router_strip) {
            const int n = std::min(k_router_strip, tokens - off);
            kernels::dense::router(
                {.x_bf16 = detail::as_bf16(args.x.data) +
                           static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.hidden),
                 .m = n,
                 .w_bf16 = detail::as_bf16(mw.router_w),
                 .idx = top_idx.data +
                        static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.top_k),
                 .wts = top_wts.data +
                        static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.top_k),
                 .hidden = shape.hidden,
                 .experts = shape.experts,
                 .top_k = shape.top_k,
                 .workspace = args.router_ws,
                 .score = args.router_score,
                 .extra_row_w_bf16 = piggyback_gate ? mw.shared_gate_inp.data : nullptr,
                 .extra_row_out_bf16 =
                     piggyback_gate
                         ? (detail::as_bf16(shared_gate_logit.data) + static_cast<std::size_t>(off))
                         : nullptr},
                f, p, c.stream);
        }
        if (args.active_rows_dev != nullptr && tokens > 1) {
            kernels::control::mask_inactive_router_rows(
                top_idx.data, top_wts.data, tokens, shape.top_k, args.active_rows_dev, c.stream);
        }
        const bool spill_wave_decode = use_spill_moe && tokens > moe::k_spill_max_decode_rows;
        cudaEvent_t down_ready = nullptr;
        if (use_spill_moe && !spill_wave_decode) {
            args.spill_moe->record_layer_ring(
                mw.spill_index, tokens, top_idx.data, slot_idx.data,
                reinterpret_cast<const std::uint16_t*>(args.x.data), c.stream, use_pdl);
            if (fork_shared) {
                launch_forked_shared();
            }
        } else if (cache.active()) {
            kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k, slot_idx.data,
                                       c.stream, use_pdl);
            if (split_moe_fill) {
                kernels::moe::cache::fill_split(cache, f.sms, c.stream, args.aux_stream,
                                                args.fork_event->get(), args.join_event->get());
                down_ready = args.join_event->get();
            } else {
                kernels::moe::cache::fill(cache, f.sms, c.stream, use_pdl);
            }
        }

        const std::int32_t* exec_idx =
            (use_spill_moe || cache.active()) ? slot_idx.data : top_idx.data;
        const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(args.x.data);
        const float* moe_slots_f32 = nullptr;
        bool shared_ran = false;

        if (spill_wave_decode) {
            for (int row0 = 0; row0 < tokens; row0 += moe::k_spill_max_decode_rows) {
                const int wave = moe::spill_decode_wave_rows(tokens, row0);
                const std::size_t x_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(hidden);
                const std::size_t k_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(shape.top_k);
                args.spill_moe->record_layer_ring(mw.spill_index, wave, top_idx.data + k_off,
                                                  slot_idx.data + k_off, x_u16 + x_off, c.stream,
                                                  use_pdl, row0 == 0);
                if (row0 == 0 && fork_shared) {
                    launch_forked_shared();
                }
                const Tensor<const Bf16> x_wave{args.x.data + x_off, wave, hidden};
                moe.decode_chunked(c, {.x = x_wave,
                                       .idx = slot_idx.data + k_off,
                                       .wts = top_wts.data + k_off,
                                       .out_f32 = moe_acc.data + x_off,
                                       .ws = args.moe_ws,
                                       .lora_idx = top_idx.data + k_off});
                if (row0 == 0 && !fork_shared) {
                    run_shared(c, piggyback_gate);
                    shared_ran = true;
                }
                const bool is_last_wave = (row0 + wave >= tokens);
                args.spill_moe->record_layer_merge(
                    mw.spill_index, wave, top_idx.data + k_off, top_wts.data + k_off,
                    moe_acc.data + x_off, false, is_last_wave ? args.next_prefetch_ptr : nullptr,
                    is_last_wave ? args.next_prefetch_bytes : 0, c.stream, use_pdl, is_last_wave);
            }
        } else if (can_s8tc) {
            moe_slots_f32 = kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, args.moe_ws, mpol, c.stream,
                shape, nullptr, nullptr, nullptr, nullptr, down_ready);
            if (split_moe_fill && shared_fork) {
                shared_fork->release_join();
            }
        } else if (can_nvfp4) {
            moe_slots_f32 = kernels::moe::up_down_nvfp4_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, args.moe_ws, mpol, c.stream,
                shape);
        } else {
            moe.decode_chunked(c, {.x = args.x,
                                   .idx = exec_idx,
                                   .wts = top_wts.data,
                                   .out_f32 = moe_acc.data,
                                   .ws = args.moe_ws,
                                   .lora_idx = top_idx.data});
            if (use_spill_moe) {
                if (!fork_shared) {
                    run_shared(c, piggyback_gate);
                    shared_ran = true;
                }
                args.spill_moe->record_layer_merge(
                    mw.spill_index, tokens, top_idx.data, top_wts.data, moe_acc.data, false,
                    args.next_prefetch_ptr, args.next_prefetch_bytes, c.stream, use_pdl);
            }
        }

        if (!split_moe_fill) {
            if (shared_fork) {
                shared_fork->join();
                shared_fork.reset();
            } else if (!shared_ran) {
                run_shared(c, piggyback_gate);
            }
        }

        const auto next_q8 = q8_scratch_if(c, args.want_next_q8 && args.next_norm_w != nullptr &&
                                                  args.next_norm_out.has_data() &&
                                                  tokens <= kernels::dense::k_max_batch_decode_m);
        const __nv_bfloat16* const sh_out_ptr =
            has_shared ? detail::as_bf16(shared_out.data) : nullptr;
        const __nv_bfloat16* const sh_gate_ptr =
            has_shared_gate ? detail::as_bf16(shared_gate_logit.data) : nullptr;
        const bool next_ready =
            moe_slots_f32 != nullptr
                ? kernels::norm::hc_post_combine_moe_slots(
                      detail::as_bf16(args.h.data), moe_slots_f32, exec_idx, shape.top_k,
                      shape.experts, sh_out_ptr, sh_gate_ptr, nullptr, args.next_norm_w,
                      detail::as_bf16(args.next_norm_out.data), tokens, hidden, 1,
                      args.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds, args.cvec_dir)
                : kernels::norm::hc_post_combine(
                      detail::as_bf16(args.h.data), moe_acc.data, nullptr, sh_out_ptr, sh_gate_ptr,
                      nullptr, args.next_norm_w, detail::as_bf16(args.next_norm_out.data), tokens,
                      hidden, 1, args.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds,
                      args.cvec_dir);
        if (args.next_q8_ready_out != nullptr) *args.next_q8_ready_out = next_ready;
    };
    if (route.run_decode) run_decode_branch();
    if (!route.run_prefill) return;

    auto pf_sc = c.scope();
    run_shared(c, false);
    auto moe_bf16 = c.alloc<Bf16>(tokens, hidden);
    MoE moe{mw.experts, mw.router_w, nullptr, &f, &p, shape};
    moe.lora = has_expert_lora ? &mw.expert_lora : nullptr;
    const kernels::moe::cache::Table* cache_ptr =
        (!use_spill_moe && cache.is_backed()) ? &cache : nullptr;
    SpillPrefill spill_prefill{};
    if (use_spill_moe) {
        spill_prefill = stage_spill_prefill(c, args.active_spill_prefill, mw.spill_index, tokens,
                                            shape.top_k);
    }
    moe.prefill(c, {.x = args.x,
                    .out = moe_bf16,
                    .cache = cache_ptr,
                    .score = args.router_score,
                    .prefill_miss_stage = spill_prefill.stage_ptr(),
                    .top_idx_out = spill_prefill.top_idx});
    if (spill_staged_prefill) {
        args.active_spill_prefill->record_pe128(mw.spill_index, tokens, spill_prefill.top_idx.data,
                                                c.stream);
    }
    if (!c.is_measuring()) {
        const __nv_bfloat16* const sh_out_ptr =
            has_shared ? detail::as_bf16(shared_out.data) : nullptr;
        const __nv_bfloat16* const sh_gate_ptr =
            has_shared_gate ? detail::as_bf16(shared_gate_logit.data) : nullptr;
        const bool next_ready = kernels::norm::hc_post_combine(
            detail::as_bf16(args.h.data), nullptr, detail::as_bf16(moe_bf16.data), sh_out_ptr,
            sh_gate_ptr, nullptr,
            args.next_norm_w, detail::as_bf16(args.next_norm_out.data), tokens, hidden, 1,
            args.rms_norm_eps, c.stream, nullptr, nullptr, args.cvec_dir);
        if (args.next_q8_ready_out != nullptr) *args.next_q8_ready_out = next_ready;
    }
}

}  // namespace seppia::nn
