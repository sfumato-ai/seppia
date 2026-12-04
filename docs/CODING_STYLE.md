# Seppia C++20 and CUDA Coding Style

Seppia is a pure C++20/CUDA inference engine organized into `core/`, `weights/`, `gpu/`, `kernels/`, `nn/`, `models/`, `tier/`, `draft/`, `edit/`, `engine/`, `text/`, `image/`, `serve/`, and `cli/`.
This guide distills proven systems discipline from **TigerBeetle `TIGER_STYLE`**, **Go / Rust / Abseil**, and **FlashInfer / llama.cpp / vLLM** for explicit bounds, zero-stutter naming, RAII GPU ownership, and zero hot-loop stalls.

---

## 1. Architecture and File Layout

**Acyclic six-layer dependency graph in `src/`:**

```text
core/ -> kernels/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/
  |         |                  ^
  +-> weights/, gpu/ ----------+
  +-> tier/, draft/, edit/ ----+
```

- **Strict layer boundaries:**
  1. `core/`: OS abstraction, `Bump`, layout, math, GGUF, Safetensors, Perf, CUDA RAII, `Arena`, `Heap`, `Graph`, and `PinnedUploader`. Zero ML or model concepts.
  2. `kernels/`: Hand-tuned CUDA/PTX primitives under `attn/`, `blas/`, `control/`, `dense/`, `draft/`, `head/`, `moe/`, `norm/`, and `vision/`. Never includes `nn/` or `models/`.
  3. `nn/`: Model-agnostic PyTorch-style building blocks. **One primitive per file pair**: `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`. Never dump primitives into a kitchen-sink `nn.cpp`. Keep headers NVCC-free, trivially copyable, and zero-`virtual` with `static_assert(!std::is_polymorphic_v<...>)`.
  4. `models/`:
     - `models/common/`: Shared, 100% model-agnostic runtime orchestration such as `graph.{h,cpp}`. Never includes `models/<family>/`.
     - `models/<family>/`: One self-contained folder per model family. Family-specific `.cu` and `.cuh` kernels live inside `models/<family>/kernels/`.
  5. `engine/`, `serve/`, `cli/`: Session scheduling, OpenAI-compatible HTTP serving, and CLI commands.
- **Explicit CMake targets:** List sources explicitly for `seppia_kernels_norm`, `seppia_nn`, `seppia_models_common`, and every model target. Zero `GLOB` or `GLOB_RECURSE` on `nn/` or `models/`.
- **Rewrite, never wrap:** When `nn::Ctx`, `nn::Linear`, `nn::Mlp`, or `models/common/` replaces manual scratch structs or raw CUDA handles, delete the legacy allocator, buffers, and shims in the same change. Never pass a fake 0-byte `nn::Ctx::over(ptr, 0, stream)`.
- **Single-source-of-truth scratch sizing:** Size every scratch arena through `nn::Ctx::measure()` and execute through `nn::Ctx::over(ptr, bytes, stream)` with scoped `c.scope()` LIFO lifetimes.

## 2. Structs, Headers, Portability, and Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs such as `gpu::Facts`, `layout::Slot`, `weights::Dense`, `weights::Expert`, `Bump`, `nn::Tensor<T>`, and `nn::RmsNorm<ActT, WeightT>` over class hierarchies. Zero virtual dispatch or RTTI on inference hot paths.
- **No wrapper classes, no `utils/` dumps.** Put shared helpers in the owning module and deduplicate before adding a second copy.
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` compiled by `g++`, `clang++`, or `cl`, and `__device__` or PTX templates in `.cuh` included only by `.cu`.
- **Windows MSVC `/W4` and CUDA 12.8 portability.** Keep designated initializers in strict declaration order, avoid unused parameters, use explicit `int` and `std::size_t` conversions without narrowing, and never capture `constexpr` locals inside nested generic lambdas in `.cu` files because CUDA 12.8 `nvcc` rejects them.
- **Explicit bounds everywhere.** Every arena, ring, cache, KV tier, and loop carries an explicit byte or count bound such as `Bump::limit`, `budget_bytes`, `max_ctx_tokens`, or `k_max_*`. Zero unbounded host or VRAM allocations inside decode or prefill loops.
- **Short functions around 60 lines max.** Split by execution phase: validate, plan, and launch, not arbitrary one-line wrappers.
- **Runtime hardware dispatch and device-only ISA guards.** Select kernels, tiles, and precision at runtime from `gpu::Facts`. Never `#ifdef` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` and `#if defined(__CUDA_ARCH_FEAT_SM120_ALL)` are allowed only inside low-level `.cu` or `.cuh` PTX leaves.

## 3. Naming, Types, and Units

- **Namespace = noun, function = 1 to 2 word verb.** Never repeat the module or type name, never use vague verbs such as `put`, `place`, or `do_work`, and never write opaque booleans such as `fast_lagged`.
- **Avoid `std::` and C collisions.** Keep 1-word verbs as methods like `heap.trim()` and `graph.launch()` or sub-namespace-qualified calls like `layout::pack_slots()`, `kv::visit_bytes()`, `gpu::pick()`, and `tier::make()`. Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols keep the flat `seppia_*` prefix.
- **Units last, descending significance.** Attach `_bytes`, `_s`, `_ms`, `_rows`, `_elems`, `_px`, or `_tokens` when units are non-obvious, with qualifiers before the unit: `vram_max_bytes`, `step_ms`, `stride_bytes`, `workspace_bytes`, `max_ctx_tokens`.
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions, sequence positions, and loop indices. Promote to `std::size_t` before multiplying for byte offsets like `std::size_t(rows) * cols * sizeof(T)` to prevent 32-bit overflow on 512K-context KV caches or padded vocab tables.
- **Casing:** `PascalCase` types and enums, `snake_case` functions, variables, and enum values, `member_` trailing underscore for private fields, and `k_...` for `constexpr` constants.

```cpp
// BAD
bool fast_lagged = false;
Placement place(std::span<const Slot> slots);
void ResidencyManagerEnsureVramBudget(size_t s);

// GOOD
bool reuse_kv_stats = false;
layout::Placement layout::pack_slots(std::span<const layout::Slot> slots, std::size_t align_bytes = 256);
void tier::evict_to_fit(std::size_t need_bytes);
```

## 4. CUDA and Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `cuda::Heap`, `cuda::Arena`, `Bump`, `cuda::DeviceBuffer`, `cuda::PinnedHost`, `cuda::MappedHost`, `cuda::OwnedStream`, `cuda::Event`, `cuda::Graph`, or local RAII cuBLASLt descriptor guards with deleted copy and explicit move. No paired raw `cudaMalloc` and `cudaFree` in engine or kernel code.
- **Zero stalls, pageable copies, or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, pageable `cudaMemcpyAsync`, `std::map` lookups, or uncached `cublasLtMatmulAlgoGetHeuristic` per decode step or prefill visit. Pass non-owning views like `nn::Tensor<T>`, `std::span<const T>`, or raw pointers plus counts.
- **Zero mutable static `__device__` mailboxes.** Pass caller-owned Arena workspace pointers into kernels instead of global `__device__` scratch arrays.
- **Cache cuBLASLt plans in `kernels::blas`.** Route GEMMs through `kernels::blas::gemm` rather than re-running heuristics per call.
- **Check every CUDA call and kernel launch.** Wrap CUDA runtime APIs in `CUDA_CHECK(...)` and cuBLASLt calls in `kernels::blas::check(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())`. It is asynchronous and catches invalid grid or SMEM configs immediately.
- **Cold-Path Primitives Over Inline Linter Pragmas.** `scripts/perf_lint.py` enforces every rule strictly across `src/` and `include/` with zero baseline file and zero file-level exemptions. Never sprinkle `// perf-lint-ok:` or `// NOLINT` tags for routine cold-path operations. Route them through explicit semantic helpers in `src/core/`:
  - **One-time env reads:** `seppia::env::{str, integer, integer_or, floating, floating_or, flag}` in `core/host/os.h`.
  - **Cold-path stream drains:** `seppia::cuda::sync_download`, `seppia::cuda::sync_setup`, `seppia::cuda::sync_diagnostic`, and `noexcept` `seppia::cuda::drain_teardown` in `core/cuda/check.h`.
  - **Bounded host and device allocations:** `cuda::Arena` plus `Bump` or `nn::Ctx` for device scratch, and `cuda::try_pin` after an explicit `os::ram_available_bytes` budget check in `core/cuda/memory.h`.
  - **Irreducible raw barriers only:** Reserve inline `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers such as VMM unmap teardown in `src/core/cuda/heap.cpp` and benchmark timing fences in `src/cli/bench.cpp`.
- **Zero silent fallbacks.** Every degraded path must emit one structured `[seppia:perf]` or `perf::state().note(...)` entry stating reason and impact, latched per request or via `std::call_once`.
- **Device kernel hygiene.** Mark non-aliasing pointers `__restrict__`, pass tile and head dims as `template <int ...>` constants, use vectorized loads like `float4` and `uint4`, and never use STL containers on device.

## 5. Safety, Assertions, and Error Contract

- **Three-tier assertions:**
  1. **Compile-time `static_assert`:** Struct sizes, alignments, trivial copyability, non-polymorphism, tile divisibility, and warp counts on host and device.
  2. **Host boundaries:** Always check non-null pointers, positive dims, alignment, file bounds, and non-overlapping workspaces before kernel launch.
  3. **Device hot loops:** Zero runtime `assert()` in Release `__global__` or `__device__` kernels because it injects `__assertfail` branches and register spills. Gate device-side invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation:**
  - Runtime, CUDA, I/O, and invalid-input errors throw `std::runtime_error`, `std::invalid_argument`, `std::out_of_range`, or `std::logic_error`. Never throw from destructors or across `extern "C"`.
  - Corrupted internal engine invariants fail fast immediately.
- **Test oracle discipline:** Derive numeric tolerances strictly from measured FP64 or FP32 oracles and measured logit ties. Prove every new test once by breaking the code it guards.

## 6. Comments and Pre-Merge Unslop

- **Zero explanatory prose comments.** Code must be self-documenting via crisp names and types. Delete every comment that narrates C++, explains obvious behavior, draws section banners, or drifts from code.
- **Keep ONLY rare, verified non-obvious invariants of 1 to 2 lines:**
  1. **Hardware, PTX, MMA, SMEM, or compiler-spill invariants:** Every `asm volatile`, PDL fenced wait, MMA fragment lane map, SMEM bank-conflict swizzle, or `cp.async` pipeline depth states the exact invariant and what breaks if removed.
  2. **Irreducible raw barrier guards:** `// perf-lint-ok: <reason>` strictly for `cudaDeviceSynchronize()` in VMM unmap teardown or benchmark timing fences.
- **Pre-merge `unslop` checklist:** Before merging, audit your full diff for stale or restating comments, vague or stuttering names, unchecked CUDA or cuBLAS calls, raw syncs or allocs outside `core/` helpers, silent fallbacks missing `[seppia:perf]`, duplicated kernel or host boilerplate, and net LOC reduction.
