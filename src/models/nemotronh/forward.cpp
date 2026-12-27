#include "models/nemotronh/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/moe/moe.h"
#include "nn/embedding.h"
#include "nn/norm.h"

#include <cstdint>

namespace seppia::models::nemotronh {
namespace {

using Tensor = nn::Tensor<Bf>;
using Route = kernels::mul1::Routing;
constexpr kernels::attn::GqaShape k_shape{k_heads, k_kv_heads, k_head_dim};
constexpr kernels::moe::Shape k_moe{
    .hidden = k_hidden,
    .inter = k_padded_inter,
    .experts = k_experts,
    .top_k = k_top_k,
    .softcap_act = false,
    .act = kernels::MoeAct::squared_relu_tanh,
};

void linear(nn::Ctx& c, const Matrix& matrix, Tensor x, Tensor y, int relu2 = 0,
            Route route = {}) {
    SEPPIA_CHECK(x.cols == matrix.inputs && y.cols == matrix.outputs &&
                     y.rows == x.rows * route.input_repeat,
                 "nemotronh: inconsistent projection dimensions");
    auto scope = c.scope();
    auto rotated = c.alloc<uint16_t>(y.rows, matrix.inputs);
    auto sums = c.alloc<float>(y.rows, matrix.outputs);
    if (!c.is_measuring()) {
        kernels::mul1::project(matrix, x.data, y.rows, route, rotated.data, sums.data, y.data,
                               relu2, c.stream);
    }
}

void staged_linear(nn::Ctx& c, Matrix matrix, const kernels::moe::cache::Plane* planes,
                   Tensor x, Tensor y, int relu2, Route route) {
    auto scope = c.scope();
    const std::size_t tr = planes[0].stride_bytes * k_experts;
    const std::size_t su = planes[1].stride_bytes * k_experts;
    const auto stage = c.alloc_ws(tr + su + planes[2].stride_bytes * k_experts);
    if (!c.is_measuring()) {
        auto* data = static_cast<std::byte*>(stage.data);
        CUDA_CHECK(cudaMemcpyAsync(data, planes[0].src, stage.bytes, cudaMemcpyDefault, c.stream));
        matrix.trellis = reinterpret_cast<const uint32_t*>(data);
        matrix.suh = reinterpret_cast<const uint16_t*>(data + tr);
        matrix.svh = reinterpret_cast<const uint16_t*>(data + tr + su);
    }
    linear(c, matrix, x, y, relu2, route);
}

void mix_experts(nn::Ctx& c, const Layer& layer, Tensor x, Tensor out, const gpu::Facts& facts,
                 const gpu::Paths& paths, bool verify) {
    const int rows = x.rows;
    const int pairs = rows * k_top_k;
    {
        auto scope = c.scope();
        auto indices = c.alloc<int32_t>(rows, k_top_k);
        auto scores = c.alloc<float>(rows, k_top_k);
        const bool grouped = rows >= 32;
        kernels::moe::RouteWork work{};
        if (grouped) {
            const auto scratch = c.alloc_ws(kernels::moe::route_scratch_bytes(rows, k_moe));
            if (!c.is_measuring()) {
                work = kernels::moe::bind_route_work({scratch.data, scratch.bytes}, rows, k_moe);
            }
        }
        {
            auto router_scope = c.scope();
            const auto logits = c.alloc<float>(rows, k_experts);
            const auto ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
            if (!c.is_measuring()) {
                const int step = verify ? 1 : rows;
                for (int i = 0; i < rows; i += step) {
                    kernels::blas::bf16_gemm(
                        x.data + i * k_hidden, k_hidden, layer.gate, k_hidden,
                        logits.data + i * k_experts, k_experts, true, step, k_experts, k_hidden,
                        ws.data, ws.bytes, c.stream, paths.prefill_gemm, facts.sms);
                }
                kernels::moe::topk(logits.data, layer.correction, rows, indices.data, scores.data,
                                   work.counts, c.stream, k_moe, k_router_score, k_routed_scale);
                if (grouped) kernels::moe::route(indices.data, rows, work, c.stream);
            }
        }
        const auto slots = c.alloc<Bf>(pairs, k_hidden);
        const auto up = c.alloc<Bf>(pairs, k_padded_inter);
        const auto* routes = grouped ? &work : nullptr;
        const auto& cache = layer.experts;
        if (!cache.active()) {
            linear(c, layer.in, x, up, k_inter, {indices.data, k_top_k, routes, verify});
            linear(c, layer.out, up, slots, 0, {indices.data, 1, routes, verify});
        } else if (!verify && pairs > cache.live_slots) {
            if (layer.window && !c.is_measuring()) layer.window->stage_all(c.stream);
            staged_linear(c, layer.in, cache.planes, x, up, k_inter, {indices.data, k_top_k, routes});
            staged_linear(c, layer.out, cache.planes + 3, up, slots, 0, {indices.data, 1, routes});
        } else {
            // Spill slots stay pinned through both projections before the next remap.
            const int chunk = cache.live_slots / k_top_k;
            const auto mapped = c.alloc<int32_t>(rows, k_top_k);
            for (int i = 0; i < rows; i += chunk) {
                const int n = std::min(rows - i, chunk);
                const int count = n * k_top_k;
                if (!c.is_measuring()) {
                    kernels::moe::cache::remap(cache, indices.data + i * k_top_k, count,
                                               mapped.data, c.stream);
                    if (layer.window) layer.window->stage_misses(c.stream);
                    kernels::moe::cache::fill(cache, facts.sms, c.stream);
                }
                auto u = up.slice(i * k_top_k, count);
                linear(c, layer.in, x.slice(i, n), u, k_inter, {mapped.data, k_top_k, nullptr, verify});
                linear(c, layer.out, u, slots.slice(i * k_top_k, count), 0,
                       {mapped.data, 1, nullptr, verify});
            }
        }
        if (!c.is_measuring()) {
            kernels::moe::combine(reinterpret_cast<const uint16_t*>(slots.data), scores.data,
                                  rows, reinterpret_cast<uint16_t*>(out.data), c.stream, k_moe);
        }
    }
    auto shared = c.alloc<Bf>(rows, k_shared_inter);
    auto down = c.alloc<Bf>(rows, k_hidden);
    linear(c, layer.shared_up, x, shared, k_shared_inter);
    linear(c, layer.shared_down, shared, down);
    nn::add_inplace(c, out, down);
}

void attend(nn::Ctx& c, const Layer& layer, Tensor x, Tensor out, const Cache& cache,
            kv::Format fmt, const int64_t* position, int pos, int ctx, const int32_t* table,
            int sms, bool verify) {
    const int rows = x.rows;
    const int pages = math::ceil_div(ctx, k_page);
    const auto q = c.alloc<Bf>(rows, k_query);
    const auto k = c.alloc<Bf>(rows, k_kv);
    const auto v = c.alloc<Bf>(rows, k_kv);
    const auto y = c.alloc<Bf>(rows, k_query);
    linear(c, layer.in, x, q);
    linear(c, layer.k, x, k);
    linear(c, layer.v, x, v);
    const bool decode = rows == 1 || verify;
    const auto ws = c.alloc_ws(decode ? kernels::attn::gqa_decode_scratch_bytes(1, k_shape) : 0);
    if (!c.is_measuring()) {
        const auto page = page_layout(fmt);
        kernels::attn::gqa_pack_kv(
            {.format = fmt, .k = k.data, .v = v.data, .tokens = rows, .pos0 = pos,
             .pos_dev = decode ? position : nullptr, .k_cache = cache.k, .v_cache = cache.v,
             .aux_cache = cache.aux, .block_table = table, .max_pages = pages, .shape = k_shape},
            c.stream);
        if (decode) {
            for (int i = 0; i < rows; ++i) {
                kernels::attn::gqa_decode(
                    {.q = q.data + i * k_query, .m = 1, .format = fmt, .k_cache = cache.k,
                     .v_cache = cache.v, .aux_cache = cache.aux, .pos_dev = position + i,
                     .max_ctx_tokens = ctx, .scratch = ws.data, .scratch_bytes = ws.bytes,
                     .out = y.data + i * k_query, .block_table = table, .max_pages = pages,
                     .shape = k_shape, .sms = sms}, c.stream);
            }
        } else {
            kernels::attn::gqa_prefill(
                {.q = q.data, .format = fmt, .k_cache = cache.k, .v_cache = cache.v,
                 .aux_cache = cache.aux, .tokens = rows, .pos0 = pos, .kv_len = pos + rows,
                 .out = y.data, .shape = k_shape, .block_table = table, .max_pages = pages,
                 .k_page_stride_bytes = static_cast<int64_t>(page.k),
                 .v_page_stride_bytes = static_cast<int64_t>(page.v),
                 .aux_page_stride_bytes = static_cast<int64_t>(page.aux)}, c.stream);
        }
    }
    linear(c, layer.out, y, out);
}

}  // namespace

void Runtime::forward(nn::Ctx& c, int rows, bool want_logits, bool verify) {
    const nn::Embedding embedding{
        .table = {.data = embed_, .rows = k_vocab, .cols = k_hidden, .format = weights::DenseFormat::bf16},
        .paths = &paths(),
    };
    const auto* position = static_cast<const int64_t*>(inputs_.data());
    auto h = embedding(c, reinterpret_cast<const int32_t*>(position + k_verify_rows), rows);
    int ssm = 0;
    int attn = 0;
    std::size_t tap = 0;
    for (int i = 0; i < k_layers; ++i) {
        auto scope = c.scope();
        const Layer& l = layers_[i];
        auto x = nn::RmsNorm<Bf>{l.norm, k_eps}(c, h);
        auto y = c.alloc<Bf>(rows, k_hidden);
        switch (k_pattern[i]) {
            case 'M': {
                auto proj = verify && !c.is_measuring()
                                ? Tensor{projection(ssm), rows, k_mamba_projection_cols}
                                : c.alloc<Bf>(rows, k_mamba_projection_cols);
                auto mixed = c.alloc<Bf>(rows, k_mamba_output_cols);
                linear(c, l.in, x, proj);
                mamba(c, l.ssm, states_[ssm++], proj.data, mixed.data, rows);
                linear(c, l.out, mixed, y);
                break;
            }
            case '*':
                attend(c, l, x, y, kv_[attn++], kv_format(), position, position_, ctx_tokens_,
                       static_cast<const int32_t*>(page_table_.data()), facts().sms, verify);
                break;
            case 'E':
                mix_experts(c, l, x, y, facts(), paths(), verify);
                break;
        }
        nn::add_inplace(c, h, y);
        if (taps_ && tap < k_tap_layers.size() && i == k_tap_layers[tap]) {
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaMemcpy2DAsync(taps() + tap * k_hidden, k_tap_cols * sizeof(Bf),
                                             h.data, k_hidden * sizeof(Bf), k_hidden * sizeof(Bf),
                                             rows, cudaMemcpyDeviceToDevice, c.stream));
            }
            ++tap;
        }
    }
    if (want_logits) {
        const int n = verify ? rows : 1;
        const auto z = nn::RmsNorm<Bf>{final_norm_, k_eps}(c, h.slice(rows - n, n));
        auto rotated = c.alloc<uint16_t>(n, k_hidden);
        if (!c.is_measuring()) {
            kernels::mul1::project(head_, z.data, n, {}, rotated.data,
                                   verify ? verified() : logits(), nullptr, 0, c.stream);
        }
    }
}

}  // namespace seppia::models::nemotronh
