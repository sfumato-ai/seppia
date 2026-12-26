#include "nn/moe.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

constexpr int k_prefill_stage_slots = 32;
constexpr int k_w4a4_min_tokens = 16;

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
        if (out.experts.w13_format == weights::ExpertFormat::exl3) {
            stage_ptr(out.experts.w2_scale);
        }
        const void* f13 = out.experts.w13_factor;
        stage_ptr(f13);
        out.experts.w13_factor = static_cast<const float*>(f13);
    } else {
        stage_ptr(out.experts.w2);
        if (out.experts.w2_format != weights::ExpertFormat::exl3) {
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
    const PrefillMissStage* prefill_stage = nullptr;
    const kernels::moe::RouteWork* miss_work = nullptr;
    const std::int32_t* miss_experts = nullptr;
    const std::int32_t* miss_exp_n = nullptr;
    int max_tiles = 0;
    int max_misses = 0;
    bool active = false;
};

bool is_block_scaled_moe_fmt(weights::ExpertFormat fmt) noexcept {
    return fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp4 ||
           fmt == weights::ExpertFormat::mxfp8 || fmt == weights::ExpertFormat::mxfp8_block32 ||
           fmt == weights::ExpertFormat::fp8_block;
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

void run_prefill_stage(Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                       weights::GateUpLayout layout, bool is_gate_up, const std::uint16_t* in_bf16,
                       int q_rows, int q_cols, int tokens, const kernels::moe::RouteWork& work,
                       const MissContext* miss, std::uint16_t* out_bf16,
                       const kernels::moe::LaunchConfig& policy, const kernels::moe::Shape& shape,
                       bool force_bf16 = false, const float2* delta_gu = nullptr) {
    force_bf16 = force_bf16 || (delta_gu != nullptr);
    const bool has_non_nvfp4_factor =
        (fmt != weights::ExpertFormat::nvfp4) &&
        ((is_gate_up ? experts.w13_factor : experts.w2_factor) != nullptr);
    PrefillGemmKind kind =
        pick_moe_prefill_gemm(fmt, layout, is_gate_up, tokens, policy, shape, force_bf16);
    if (has_non_nvfp4_factor &&
        (kind == PrefillGemmKind::mxfp4_120a || kind == PrefillGemmKind::mxfp8_120a)) {
        if (kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, policy, shape)) {
            kind = PrefillGemmKind::fp8;
        } else if (kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, policy, shape)) {
            kind = PrefillGemmKind::q8;
        } else if (kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, policy, shape)) {
            kind = PrefillGemmKind::int8;
        } else {
            kind = PrefillGemmKind::bf16;
        }
    }
    const int mma_min_tokens =
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp4)
            ? k_w4a4_min_tokens
            : (kernels::moe::k_max_decode_m + 1);
    if (!c.is_measuring()) {
        if (is_block_scaled_moe_fmt(fmt) && tokens >= mma_min_tokens) {
            const bool hit_120a = (kind == PrefillGemmKind::nvfp4 ||
                                   kind == PrefillGemmKind::mxfp4_120a ||
                                   kind == PrefillGemmKind::mxfp8_120a);
            if (hit_120a) {
                perf::state().moe_mma.hit(true);
            } else if (policy.block_scaled_mma) {
                perf::state().moe_mma.hit(
                    false,
                    force_bf16 ? "lora delta requires bf16"
                               : "block-scaled moe wgemm unsupported",
                    !force_bf16);
            }
        }
        if (kind == PrefillGemmKind::bf16 && fmt != weights::ExpertFormat::bf16 && !force_bf16) {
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

void run_prefill_routed_impl(const MoE& self, Ctx& c, Tensor<const __nv_bfloat16> x,
                             const float* router_logits, Tensor<__nv_bfloat16> down_out,
                             Tensor<float> wts_out, Tensor<__nv_bfloat16> combine_out,
                             const kernels::moe::Workspace& ws,
                             const kernels::moe::cache::Table* cache,
                             std::optional<RouterScore> score,
                             const std::uint8_t* alt_bias_mask,
                             const PrefillMissStage* prefill_miss_stage,
                             std::int32_t* top_idx_out) {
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
    std::int32_t* idx_ptr = top_idx_out;
    if (idx_ptr == nullptr) {
        idx_buf = c.alloc<std::int32_t>(tokens, self.shape.top_k);
        idx_ptr = idx_buf.data;
    }

    kernels::moe::Workspace route_ws = ws;
    if (route_ws.scratch == nullptr) {
        auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, self.shape));
        route_ws.scratch = rw.data;
        route_ws.scratch_bytes = rw.bytes;
    }

    const float* logits = router_logits;
    Tensor<float> logits_buf{};
    if (logits == nullptr && self.router_w != nullptr) {
        logits_buf = c.alloc<float>(tokens, self.shape.experts);
        auto blas_scope = c.scope();
        auto blas_ws = c.alloc_ws(self.blas_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, self.shape.hidden, self.router_w, self.shape.hidden,
                                     logits_buf.data, self.shape.experts, true, tokens,
                                     self.shape.experts, self.shape.hidden, blas_ws.data,
                                     blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
        }
        logits = logits_buf.data;
    }

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_out.data);
    const bool use_exl3_v2 =
        !use_stage && !has_lora_up &&
        kernels::moe::exl3_prefill_v2_supported(self.experts, self.shape);
    const kernels::moe::LaunchConfig pol = moe_policy(f, p);
    const bool use_mxfp4_w4a8 =
        !use_exl3_v2 && !has_lora_up && !has_lora_down &&
        self.experts.w13_factor == nullptr && self.experts.w2_factor == nullptr &&
        self.experts.w13_format == weights::ExpertFormat::mxfp4 &&
        self.experts.w2_format == weights::ExpertFormat::mxfp4 &&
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

    Tensor<__nv_bfloat16> act{};
    if (!use_mxfp4_w4a8) {
        act = c.alloc<__nv_bfloat16>(tokens * self.shape.top_k, self.shape.inter);
    }
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    if (use_exl3_v2 && !reserve_cache) {
        const bool shared_suh =
            (self.experts.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
        Tensor<std::uint16_t> xh_buf{};
        if (shared_suh) xh_buf = c.alloc<std::uint16_t>(tokens, self.shape.hidden);
        if (!c.is_measuring()) {
            if (shared_suh) {
                kernels::moe::exl3_prefill_rot_x(x_u16, tokens, self.experts.w13_scale, xh_buf.data,
                                                 self.shape.hidden, c.stream);
            }
            kernels::moe::exl3_wgemm_gate_up_v2(self.experts, shared_suh ? xh_buf.data : x_u16,
                                                tokens, work, act_u16, c.stream);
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
            use_stage && miss_ctx.active && prefill_miss_stage->wave_count > 1 &&
            prefill_miss_stage->wave_slots > 0;
        const MissContext* miss_ptr = reserve_split ? &miss_ctx : nullptr;
        if (use_exl3_v2) {
            auto exl3_sc = c.scope();
            const bool shared_suh =
                (self.experts.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
            Tensor<std::uint16_t> xh_buf{};
            if (shared_suh) {
                xh_buf = c.alloc<std::uint16_t>(tokens, self.shape.hidden);
                if (!c.is_measuring()) {
                    kernels::moe::exl3_prefill_rot_x(x_u16, tokens, self.experts.w13_scale,
                                                     xh_buf.data, self.shape.hidden, c.stream);
                }
            }
            const std::uint16_t* gu_in = shared_suh ? xh_buf.data : x_u16;
            dispatch_stage_with_misses(
                c, self.experts, true, hit_work, miss_ptr, pol, self.shape,
                [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                    kernels::moe::exl3_wgemm_gate_up_v2(ex, gu_in, tokens, rw, act_u16, c.stream);
                });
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
                perf::state().moe_mma.hit(true);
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
                            (prefill_miss_stage->prepare_wave != nullptr)
                                ? prefill_miss_stage->prepare_wave(prefill_miss_stage->wave_ctx, w,
                                                                   c.stream)
                                : prefill_miss_stage->staged_experts;
                        kernels::moe::cache::filter_miss_tiles_wave(
                            miss_work, w * prefill_miss_stage->wave_slots,
                            prefill_miss_stage->wave_slots, wave_work.tiles, wave_work.tiles_n,
                            c.stream);
                        run_w4a8_pair(wave_ex, wave_work);
                        if (prefill_miss_stage->finish_wave != nullptr) {
                            prefill_miss_stage->finish_wave(prefill_miss_stage->wave_ctx, w,
                                                            c.stream);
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
                    prefill_miss_stage->finish_wave != nullptr) {
                    prefill_miss_stage->finish_wave(prefill_miss_stage->wave_ctx, 0, c.stream);
                }
            }
        } else if (multi_wave_stage) {
            auto up_lora_scope = c.scope();
            Tensor<float2> delta_gu{};
            if (has_lora_up) {
                delta_gu = c.alloc<float2>(tokens * self.shape.top_k, self.shape.inter);
                auto z_up = c.alloc<float>(tokens * self.shape.top_k, self.lora->max_up_rank());
                if (!c.is_measuring()) {
                    kernels::moe::lora_gate_up_prefill(x_u16, tokens, idx_ptr, work, *self.lora,
                                                       delta_gu.data, z_up.data, self.shape,
                                                       c.stream);
                }
            }
            const float2* dgu = has_lora_up ? delta_gu.data : nullptr;
            auto run_pair = [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                run_prefill_stage(c, ex, ex.w13_format, ex.gate_up, true, x_u16, tokens,
                                  self.shape.hidden, tokens, rw, nullptr, act_u16, pol, self.shape,
                                  has_lora_up, dgu);
                run_prefill_stage(c, ex, ex.w2_format, weights::GateUpLayout::interleaved, false,
                                  act_u16, tokens * self.shape.top_k, self.shape.inter, tokens, rw,
                                  nullptr, down_u16, pol, self.shape);
            };
            run_pair(self.experts, hit_work);
            if (!c.is_measuring()) {
                for (int w = 0; w < prefill_miss_stage->wave_count; ++w) {
                    const weights::Expert wave_ex =
                        (prefill_miss_stage->prepare_wave != nullptr)
                            ? prefill_miss_stage->prepare_wave(prefill_miss_stage->wave_ctx, w,
                                                               c.stream)
                            : prefill_miss_stage->staged_experts;
                    kernels::moe::cache::filter_miss_tiles_wave(
                        miss_work, w * prefill_miss_stage->wave_slots,
                        prefill_miss_stage->wave_slots, wave_work.tiles, wave_work.tiles_n,
                        c.stream);
                    run_pair(wave_ex, wave_work);
                    if (prefill_miss_stage->finish_wave != nullptr) {
                        prefill_miss_stage->finish_wave(prefill_miss_stage->wave_ctx, w, c.stream);
                    }
                }
            }
        } else {
            {
                auto up_lora_scope = c.scope();
                Tensor<float2> delta_gu{};
                if (has_lora_up) {
                    delta_gu = c.alloc<float2>(tokens * self.shape.top_k, self.shape.inter);
                    auto z_up = c.alloc<float>(tokens * self.shape.top_k, self.lora->max_up_rank());
                    if (!c.is_measuring()) {
                        kernels::moe::lora_gate_up_prefill(x_u16, tokens, idx_ptr, work,
                                                           *self.lora, delta_gu.data, z_up.data,
                                                           self.shape, c.stream);
                    }
                }
                const float2* dgu = has_lora_up ? delta_gu.data : nullptr;
                run_prefill_stage(c, self.experts, self.experts.w13_format, self.experts.gate_up,
                                  true, x_u16, tokens, self.shape.hidden, tokens, hit_work,
                                  miss_ptr, act_u16, pol, self.shape, has_lora_up, dgu);
            }
            run_prefill_stage(c, self.experts, self.experts.w2_format,
                              weights::GateUpLayout::interleaved, false, act_u16,
                              tokens * self.shape.top_k, self.shape.inter, tokens, hit_work,
                              miss_ptr, down_u16, pol, self.shape);
            if (!c.is_measuring() && use_stage && miss_ctx.active &&
                prefill_miss_stage->finish_wave != nullptr) {
                prefill_miss_stage->finish_wave(prefill_miss_stage->wave_ctx, 0, c.stream);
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

PrefillGemmKind pick_moe_prefill_gemm(weights::ExpertFormat fmt, weights::GateUpLayout layout,
                                      bool is_gate_up, int tokens,
                                      const kernels::moe::LaunchConfig& policy,
                                      const kernels::moe::Shape& shape, bool force_bf16) noexcept {
    if (force_bf16) return PrefillGemmKind::bf16;
    if (tokens >= k_w4a4_min_tokens &&
        kernels::moe::wgemm_nvfp4_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::nvfp4;
    }
    if (tokens >= k_w4a4_min_tokens &&
        kernels::moe::wgemm_mxfp4_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::mxfp4_120a;
    }
    if (tokens > kernels::moe::k_max_decode_m &&
        kernels::moe::wgemm_mxfp8_120a_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::mxfp8_120a;
    }
    if (kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::fp8;
    }
    if (kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::q8;
    }
    if (kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::int8;
    }
    return PrefillGemmKind::bf16;
}

kernels::moe::WorkspaceBytes MoE::workspace_bytes(int max_m,
                                                  int max_prefill_tokens) const noexcept {
    kernels::moe::WorkspaceBytes wb = kernels::moe::workspace_bytes(
        moe_policy(detail::resolve_facts(facts), detail::resolve_paths(paths)), max_m,
        max_prefill_tokens, shape);
    if (experts.w13_format == weights::ExpertFormat::nvfp4 ||
        experts.w2_format == weights::ExpertFormat::nvfp4) {
        const int nv_m = std::max(max_m, std::min(max_prefill_tokens, kernels::moe::k_nvfp4_max_decode_m));
        wb.scratch_bytes =
            std::max(wb.scratch_bytes, kernels::moe::nvfp4_bf16tc_scratch_bytes(nv_m, shape));
    }
    return wb;
}

void MoE::decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
                 const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                 const std::uint64_t* tree_mask, const kernels::moe::Workspace& ws,
                 cudaEvent_t down_ready, const std::int32_t* lora_idx) const {
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::decode: gate_up layout and activation mismatch");
    }
    if (x.rows <= 0) return;
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const int max_decode_rows = std::max(
        kernels::moe::k_max_decode_m,
        kernels::moe::decode_chunk_limit(experts, shape, conv_w != nullptr, tree_mask != nullptr,
                                         has_lora_up, has_lora_down));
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
        moe_policy(detail::resolve_facts(facts), detail::resolve_paths(paths));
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
    Tensor<__nv_bfloat16> act{};
    if (!fused_s8tc) act = c.alloc<__nv_bfloat16>(x.rows * shape.top_k, shape.inter);
    Tensor<float2> delta_gu{};
    Tensor<float> z_up{};
    if (has_lora_up) {
        delta_gu = c.alloc<float2>(x.rows * shape.top_k, shape.inter);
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

void MoE::decode_chunked(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx,
                         const float* wts, float* out_f32, const kernels::moe::Workspace& ws,
                         const std::int32_t* lora_idx) const {
    if (x.rows <= 0) return;
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const int step =
        kernels::moe::decode_chunk_limit(experts, shape, false, false, has_lora_up, has_lora_down);
    if (x.rows <= step) {
        decode(c, x, idx, wts, nullptr, nullptr, out_f32, nullptr, nullptr, ws, nullptr, lora_idx);
        return;
    }
    for (int r0 = 0; r0 < x.rows; r0 += step) {
        auto sc = c.scope();
        const int chunk = std::min(step, x.rows - r0);
        const Tensor<const __nv_bfloat16> x_slice{
            c.is_measuring() ? x.data : (x.data + static_cast<std::size_t>(r0) * x.cols), chunk,
            x.cols};
        const std::size_t pair_off =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.top_k);
        const std::size_t out_off =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(shape.hidden);
        decode(c, x_slice, idx != nullptr ? (idx + pair_off) : nullptr,
               wts != nullptr ? (wts + pair_off) : nullptr, nullptr, nullptr,
               out_f32 != nullptr ? (out_f32 + out_off) : nullptr, nullptr, nullptr, ws, nullptr,
               lora_idx != nullptr ? (lora_idx + pair_off) : nullptr);
    }
}

bool MoE::can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache,
                             const PrefillMissStage* prefill_miss_stage) const noexcept {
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

void MoE::prefill_routed(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                         Tensor<__nv_bfloat16> down_out, Tensor<float> wts_out,
                         const kernels::moe::Workspace& ws,
                         const kernels::moe::cache::Table* cache,
                         std::optional<RouterScore> score,
                         const std::uint8_t* alt_bias_mask,
                         const PrefillMissStage* prefill_miss_stage,
                         std::int32_t* top_idx_out) const {
    const int tokens = x.rows;
    if (x.cols != shape.hidden || down_out.rows != tokens * shape.top_k ||
        down_out.cols != shape.hidden || wts_out.rows != tokens || wts_out.cols != shape.top_k) {
        throw std::invalid_argument("MoE::prefill_routed: shape mismatch");
    }
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::prefill_routed: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    if (!c.is_measuring() && router_logits == nullptr && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill_routed: requires router_logits or router_w");
    }
    run_prefill_routed_impl(*this, c, x, router_logits, down_out, wts_out, {}, ws, cache, score,
                            alt_bias_mask, prefill_miss_stage, top_idx_out);
}

void MoE::prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                  Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws,
                  const kernels::moe::cache::Table* cache, std::optional<RouterScore> score,
                  const std::uint8_t* alt_bias_mask,
                  const PrefillMissStage* prefill_miss_stage,
                  std::int32_t* top_idx_out) const {
    if (x.cols != shape.hidden || out.rows != x.rows || out.cols != shape.hidden) {
        throw std::invalid_argument("MoE::prefill: shape mismatch");
    }
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::prefill: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    if (!c.is_measuring() && router_logits == nullptr && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill: requires router_logits or router_w");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    const int tokens = x.rows;

    const bool use_cache =
        (cache != nullptr && (c.is_measuring() ? cache->is_backed() : cache->active())) ||
        (prefill_miss_stage != nullptr);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const bool nvfp4_bf16tc_eligible =
        !has_lora_up && !has_lora_down && top_idx_out == nullptr &&
        tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, tokens, shape);
    const bool use_nvfp4_bf16tc = !use_cache && nvfp4_bf16tc_eligible;
    if (use_nvfp4_bf16tc || (c.is_measuring() && nvfp4_bf16tc_eligible)) {
        auto tmp = c.scope();
        auto idx = c.alloc<std::int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto out_f32 = c.alloc<float>(tokens, shape.hidden);
        auto counts = c.alloc<std::int32_t>(shape.experts, 1);

        const float* logits = router_logits;
        Tensor<float> logits_buf{};
        if (logits == nullptr && router_w != nullptr) {
            logits_buf = c.alloc<float>(tokens, shape.experts);
            auto blas_scope = c.scope();
            auto blas_ws = c.alloc_ws(blas_workspace_bytes);
            if (!c.is_measuring()) {
                kernels::blas::bf16_gemm(x.data, shape.hidden, router_w, shape.hidden,
                                         logits_buf.data, shape.experts, true, tokens,
                                         shape.experts, shape.hidden, blas_ws.data, blas_ws.bytes,
                                         c.stream, p.prefill_gemm, f.sms);
            }
            logits = logits_buf.data;
        }

        const kernels::moe::LaunchConfig pol = moe_policy(f, p);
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
            kernels::norm::f32_to_bf16(out_f32.data, out.data, out.numel(), c.stream);
            perf::state().moe_mma.hit(true);
            return;
        }
    }

    auto tmp = c.scope();
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.hidden);
    run_prefill_routed_impl(*this, c, x, router_logits, down_buf, wts, out, ws, cache, score,
                            alt_bias_mask, prefill_miss_stage, top_idx_out);
}

void MoE::prefill_staged_wave_chunk(Ctx& c, Tensor<const __nv_bfloat16> x,
                                    const std::int32_t* idx_dev, const float* wts_dev,
                                    const weights::Expert& wave_experts,
                                    const std::int32_t* slot_map_dev, int slot_begin, int slot_end,
                                    bool is_hit_pass, float* out_f32,
                                    const kernels::moe::Workspace& ws,
                                    const PrefillMissStage& stage) const {
    const int tokens = x.rows;
    if (tokens <= 0) return;
    SEPPIA_CHECK(idx_dev != nullptr && wts_dev != nullptr && out_f32 != nullptr &&
                     slot_map_dev != nullptr && stage.slot_table_dev != nullptr &&
                     stage.miss_slot_map_dev != nullptr,
                 "MoE::prefill_staged_wave_chunk: null pointer");
    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    const kernels::moe::LaunchConfig pol = moe_policy(f, p);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const bool use_mxfp4_w4a8 =
        !has_lora_up && !has_lora_down && experts.w13_factor == nullptr &&
        experts.w2_factor == nullptr && experts.w13_format == weights::ExpertFormat::mxfp4 &&
        experts.w2_format == weights::ExpertFormat::mxfp4 &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(experts.w13_format, experts.gate_up, true, pol,
                                                 shape) &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(experts.w2_format,
                                                 weights::GateUpLayout::nongated, false, pol,
                                                 shape);

    auto tmp = c.scope();
    kernels::moe::Workspace route_ws = ws;
    if (route_ws.scratch == nullptr) {
        auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
        route_ws.scratch = rw.data;
        route_ws.scratch_bytes = rw.bytes;
    }

    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.hidden);
    auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_buf.data);
    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);

    const int max_tiles = kernels::moe::tiles_capacity(tokens, shape);
    const std::size_t one_bytes =
        math::align_up(static_cast<std::size_t>(max_tiles) * sizeof(kernels::moe::TileArgs) +
                           sizeof(std::int32_t),
                       std::size_t{256});
    auto hit_ws = c.alloc_ws(one_bytes);
    auto miss_ws = c.alloc_ws(one_bytes);
    auto wave_ws = c.alloc_ws(one_bytes);

    kernels::moe::RouteWork active_work{};
    if (!c.is_measuring()) {
        kernels::moe::RouteWork work = kernels::moe::bind_route_work(route_ws, tokens, shape);
        if (use_mxfp4_w4a8 && tokens > 512) work.tile_rows = 96;
        kernels::moe::route(idx_dev, tokens, work, c.stream);

        kernels::moe::RouteWork hit_work = work;
        kernels::moe::RouteWork miss_work = work;
        hit_work.tiles = static_cast<kernels::moe::TileArgs*>(hit_ws.data);
        hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
        miss_work.tiles = static_cast<kernels::moe::TileArgs*>(miss_ws.data);
        miss_work.tiles_n = reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
        kernels::moe::cache::split_tiles_by_slot_map(
            stage.slot_table_dev, stage.miss_slot_map_dev, shape.experts, work, hit_work.tiles,
            hit_work.tiles_n, miss_work.tiles, miss_work.tiles_n, c.stream);
        if (is_hit_pass) {
            active_work = hit_work;
        } else {
            kernels::moe::RouteWork wave_work = work;
            wave_work.tiles = static_cast<kernels::moe::TileArgs*>(wave_ws.data);
            wave_work.tiles_n = reinterpret_cast<std::int32_t*>(wave_work.tiles + max_tiles);
            kernels::moe::cache::filter_miss_tiles_wave(miss_work, slot_begin,
                                                        slot_end - slot_begin, wave_work.tiles,
                                                        wave_work.tiles_n, c.stream);
            active_work = wave_work;
        }
    }

    if (use_mxfp4_w4a8) {
        auto w4a8_sc = c.scope();
        auto x_codes = c.alloc<std::uint8_t>(tokens, shape.hidden);
        auto x_scales = c.alloc<std::uint8_t>(tokens, shape.hidden / 32);
        const int act_rows = tokens * shape.top_k;
        auto act_codes = c.alloc<std::uint8_t>(act_rows, shape.inter);
        auto act_scales = c.alloc<std::uint8_t>(act_rows, shape.inter / 32);
        if (!c.is_measuring()) {
            perf::state().moe_mma.hit(true);
            kernels::moe::quantize_mxfp8(x_u16, tokens, shape.hidden, x_codes.data, x_scales.data,
                                         c.stream);
            kernels::moe::wgemm_gate_up_mxfp4_w4a8_quant(wave_experts, x_codes.data, x_scales.data,
                                                         tokens, active_work, act_codes.data,
                                                         act_scales.data, pol, c.stream);
            kernels::moe::wgemm_down_mxfp4_w4a8(wave_experts, act_codes.data, act_scales.data,
                                                tokens, active_work, down_u16, pol, c.stream);
        }
    } else {
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
        run_prefill_stage(c, wave_experts, wave_experts.w13_format, wave_experts.gate_up, true,
                          x_u16, tokens, shape.hidden, tokens, active_work, nullptr, act_u16, pol,
                          shape);
        run_prefill_stage(c, wave_experts, wave_experts.w2_format,
                          weights::GateUpLayout::interleaved, false, act_u16, tokens * shape.top_k,
                          shape.inter, tokens, active_work, nullptr, down_u16, pol, shape);
    }

    if (!c.is_measuring()) {
        kernels::moe::combine_masked_add_f32(down_u16, wts_dev, idx_dev, slot_map_dev, slot_begin,
                                             slot_end, tokens, out_f32, is_hit_pass, c.stream,
                                             shape);
    }
}

}  // namespace seppia::nn
