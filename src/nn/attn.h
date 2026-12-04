#pragma once

#include "kernels/attn/attn.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct KvView {
  void* k = nullptr;
  void* v = nullptr;
  void* aux = nullptr;
  void* k_sink = nullptr;
  void* v_sink = nullptr;
  void* k_win = nullptr;
  void* v_win = nullptr;
  std::int64_t* kpos = nullptr;
  kv::Format format = kv::Format::bf16;
  std::int64_t capacity_rows = 0;
  int window = 0;

  constexpr bool is_sliding() const noexcept { return window > 0; }
  constexpr bool is_sealed() const noexcept { return kv::is_sealed(format); }

  static constexpr KvView from_cache(const kv::CacheView& cache, int full_visit_idx) noexcept {
    KvView view{};
    view.k = cache.k[full_visit_idx];
    view.v = cache.v[full_visit_idx];
    view.aux = cache.aux[full_visit_idx];
    view.k_sink = cache.k_sink[full_visit_idx];
    view.v_sink = cache.v_sink[full_visit_idx];
    view.k_win = cache.k_win[full_visit_idx];
    view.v_win = cache.v_win[full_visit_idx];
    view.format = cache.format;
    view.capacity_rows = cache.capacity_tokens;
    return view;
  }
};

struct Attention {
  const gpu::Facts* facts = nullptr;
  const gpu::Paths* paths = nullptr;
  kernels::attn::Shape shape{};
  int max_ctx_tokens = 0;
  int window = 0;
  bool log_scaling = false;

  kernels::attn::WorkspaceBytes workspace_bytes(int max_m, kv::Format format) const noexcept;

  void decode(Ctx& c, const kernels::attn::Decode& args) const;
  void decode(Ctx& c, const kernels::attn::Decode& args, const KvView& kv,
              std::uint32_t* counters = nullptr, std::size_t counter_bytes = 0) const;

  void prefill(Ctx& c, const kernels::attn::Prefill& args) const;
  void prefill(Ctx& c, const kernels::attn::Prefill& args, const KvView& kv) const;

  void pack_kv(Ctx& c, const KvView& kv, const void* k_bf16, const void* v_bf16, int tokens,
               std::int64_t pos0) const;

  void seal_step(Ctx& c, const kernels::attn::SealStep& args) const;
};

static_assert(std::is_trivially_copyable_v<KvView>);
static_assert(!std::is_polymorphic_v<KvView>);
static_assert(std::is_trivially_copyable_v<Attention>);
static_assert(!std::is_polymorphic_v<Attention>);

}
