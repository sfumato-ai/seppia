#include "nn/attn.h"

#include "core/cuda/check.h"

#include <cuda_runtime_api.h>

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
  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;
  return kernels::attn::workspace_bytes(f, p, max_m, max_ctx_tokens, format, shape);
}

void Attention::decode(Ctx& c, const kernels::attn::Decode& args) const {
  if (args.m <= 0) return;
  if (args.m > kernels::attn::k_max_decode_m)
    throw std::invalid_argument("Attention::decode: m exceeds k_max_decode_m");

  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;

  kernels::attn::Decode call = args;
  auto tmp = c.scope();
  if (call.workspace.scratch == nullptr) {
    const int ctx_rows =
        call.cache_rows > 0 ? static_cast<int>(call.cache_rows) : max_ctx_tokens;
    const auto wb = kernels::attn::workspace_bytes(f, p, call.m, ctx_rows, call.format, call.shape);
    auto scratch = c.alloc_ws(wb.scratch_bytes);
    Workspace ctr{};
    const bool alloc_ctr = (call.workspace.counters == nullptr && wb.counter_bytes > 0);
    if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
    if (c.is_measuring()) return;
    if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
    call.workspace.scratch = scratch.data;
    call.workspace.scratch_bytes = scratch.bytes;
    if (alloc_ctr) {
      call.workspace.counters = static_cast<std::uint32_t*>(ctr.data);
      call.workspace.counter_bytes = ctr.bytes;
    }
  } else if (c.is_measuring()) {
    return;
  }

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
  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;
  kernels::attn::prefill(args, f, p, c.stream);
}

void Attention::prefill(Ctx& c, const kernels::attn::Prefill& args, const KvView& kv) const {
  kernels::attn::Prefill call = args;
  call.shape = shape;
  bind_kv_prefill(call, kv, window);
  prefill(c, call);
}

void Attention::pack_kv(Ctx& c, const KvView& kv, const void* k_bf16, const void* v_bf16,
                        int tokens, std::int64_t pos0) const {
  if (tokens <= 0 || c.is_measuring()) return;
  kernels::attn::PackKv call{};
  call.format = kv.format;
  call.k = k_bf16;
  call.v = v_bf16;
  call.tokens = tokens;
  call.pos0 = pos0;
  call.k_cache = kv.k;
  call.v_cache = kv.v;
  call.aux_cache = kv.aux;
  call.k_sink = kv.k_sink;
  call.v_sink = kv.v_sink;
  call.k_win = kv.k_win;
  call.v_win = kv.v_win;
  call.shape = shape;
  kernels::attn::pack_kv(call, c.stream);
}

void Attention::seal_step(Ctx& c, const kernels::attn::SealStep& args) const {
  if (args.m <= 0 || c.is_measuring()) return;
  kernels::attn::seal_step(args, c.stream);
}

}
