#include "nn/attn.h"

#include "nn/nn_internal.h"

#include <stdexcept>

namespace seppia::nn {
namespace {

void bind_kv_decode(kernels::attn::Decode& dst, const KvView& kv, int default_window,
                    bool default_log_scaling) noexcept {
    dst.k_cache = kv.k;
    dst.v_cache = kv.v;
    dst.aux_cache = kv.aux;
    dst.k_sink = kv.k_sink;
    dst.v_sink = kv.v_sink;
    dst.k_win = kv.k_win;
    dst.v_win = kv.v_win;
    dst.format = kv.format;
    dst.cache_rows = kv.capacity_rows;
    dst.kpos = kv.kpos;
    dst.window = kv.window > 0 ? kv.window : default_window;
    dst.log_scaling = default_log_scaling;
}

void bind_kv_prefill(kernels::attn::Prefill& dst, const KvView& kv, int default_window) noexcept {
    dst.k = kv.k;
    dst.v = kv.v;
    dst.aux = kv.aux;
    dst.k_sink = kv.k_sink;
    dst.v_sink = kv.v_sink;
    dst.k_win = kv.k_win;
    dst.v_win = kv.v_win;
    dst.format = kv.format;
    dst.window = kv.window > 0 ? kv.window : default_window;
}

}

kernels::attn::WorkspaceBytes Attention::workspace_bytes(int max_m,
                                                         kv::Format format) const noexcept {
    return kernels::attn::workspace_bytes(detail::resolve_facts(facts), detail::resolve_paths(paths),
                                          max_m, max_ctx_tokens, format, shape);
}

void Attention::decode(Ctx& c, const kernels::attn::Decode& args) const {
    if (args.m <= 0) return;
    if (args.m > kernels::attn::k_max_decode_m) {
        throw std::invalid_argument("Attention::decode: m exceeds k_max_decode_m");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    kernels::attn::Decode call = args;
    auto tmp = c.scope();
    const int ctx_rows = call.cache_rows > 0 ? static_cast<int>(call.cache_rows) : max_ctx_tokens;
    const auto wb = kernels::attn::workspace_bytes(f, p, call.m, ctx_rows, call.format, call.shape);
    if (!detail::bind_scratch(c, call.workspace, wb)) return;
    kernels::attn::decode(call, f, p, c.stream);
}

void Attention::decode(Ctx& c, const kernels::attn::Decode& args, const KvView& kv,
                       std::uint32_t* counters, std::size_t counter_bytes) const {
    kernels::attn::Decode call = args;
    call.shape = shape;
    bind_kv_decode(call, kv, window, log_scaling);
    if (counters != nullptr) {
        call.workspace.counters = counters;
        call.workspace.counter_bytes = counter_bytes;
    }
    decode(c, call);
}

void Attention::prefill(Ctx& c, const kernels::attn::Prefill& args) const {
    if (args.tokens <= 0 || c.is_measuring()) return;
    kernels::attn::prefill(args, detail::resolve_facts(facts), detail::resolve_paths(paths),
                           c.stream);
}

void Attention::prefill(Ctx& c, const kernels::attn::Prefill& args, const KvView& kv) const {
    kernels::attn::Prefill call = args;
    call.shape = shape;
    bind_kv_prefill(call, kv, window);
    prefill(c, call);
}

}
