# Development Guide

`seppia` is a native C++20/CUDA LLM inference engine built around an acyclic layer stack. Model code reads top-to-bottom like PyTorch while compiling down to fused BF16, FP8, INT8, INT4, EXL3, and NVFP4 Tensor Core kernels with zero heap allocations on the hot path.

## Architecture

Dependencies flow strictly downward across 14 folders (Folder = Namespace Law: `src/<folder>/` = `seppia::<folder>`):
`core/ -> mem/ -> cuda/ -> kernels/ -> lora/ -> nn/ -> spec/ & vision/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`
(with pure-CPU side-branches `weights/`, `tier/`, and `text/` feeding upward cleanly).

```text
src/
├── core/              # Pure-CPU OS (os.h + os/{direct_io,fs,mapped,mem,proc,term}.cpp), Bump, layout, math, parse, json, url, dma_wave, load_plan, perf (Metrics), log
├── mem/               # Pure-CPU memory admission, headroom, capacity, profile, planner & VMM solver (ONE seppia::mem namespace + gpu:: hardware profile policy)
├── cuda/              # ML-free CUDA RAII (check, error, stream, doorbell, pinned_ring, device, l2_window, probe, nvml, heap, vmm, arena, buffer, dma, uploader, graph)
├── weights/           # Dense/expert weight policies, checkpoint I/O (GGUF, Safetensors, pack_v3), EXL3/NVFP4/MXFP4/s8tc repacking, qcache, host tables, activation edits
├── kernels/           # Hand-tuned CUDA/PTX kernels (common, attn, blas, control, dense, gdn, head, moe, norm, rope)
├── lora/              # Model-agnostic LoRA/DoRA/Kronecker/LoHa parsing, stacking, and GPU folding
├── nn/                # Composable primitives: one primitive per file pair (dispatch, tensor, ctx, norm, linear, mlp, embedding, attn, moe, head)
├── spec/              # Unified speculative decoding (dflash2/, gate, mtp, mtp_pool, pending_commits, policy, suffix, suffix_drafter, suffix_hybrid, verify, window)
├── vision/            # Native image decode/resize + shared ViT-merger vision encoder & CUDA kernels
├── models/
│   ├── common/        # 100% model-agnostic runtime (registry, elastic, reclaim, kv_lifecycle, kv_resident, footprint, loader, sampler, step_graph, hybrid/, spill/)
│   └── <family>/      # Self-contained model family folder (scaffolded via scripts/new_model.py) + kernels/, mtp/, dspark/ subdirs only
├── tier/              # KV and weight residency tiers (budget, prefix, slab, chunked_slab, disk, host_ram, make)
├── engine/            # Loop (virtual LoopDevice + TokenStream), KvPool/KvState, schedule, scheduler, memory_map, options, sources, fake, live, validate
├── text/              # Tokenizer, Jinja chat templates, streaming UTF-8, channels, tool_args, XGrammar
├── serve/             # OpenAI/Anthropic/Responses/Admin HTTP/SSE server, router, metrics, telemetry, and web UI
└── cli/               # CLI binary (serve, bench, ppl, validate, warmup, suffix-build, doctor, plan), HUD, and bench suite
```

Rules of thumb:
- Put one primitive per file pair in `src/nn/`.
- Keep `src/weights/`, `src/models/common/`, `src/spec/`, `src/vision/`, `src/lora/`, and `src/text/` free of model-specific tensor names, layer counts, or special token IDs (only `src/models/common/registry.cpp` includes family headers).
- Put every model family in its own self-contained `src/models/<family>/` folder with family-only CUDA kernels under `src/models/<family>/kernels/`.
- List sources explicitly in [CMakeLists.txt](../CMakeLists.txt) with zero `GLOB` or `GLOB_RECURSE` on `src/weights/`, `src/nn/`, `src/lora/`, `src/spec/`, `src/vision/`, or `src/models/`.
- See [docs/CODING_STYLE.md](CODING_STYLE.md) for Code Judo, Folder = Namespace Law, naming, RAII, portability, and comment hygiene.

## Host SDK memory checks

SDK consumers can use `find_package(Seppia REQUIRED)` and link `seppia::sdk`. All public memory
accounting and simulation types live in ONE unified namespace `seppia::mem` across
`<seppia/mem.h>`, `<seppia/admission.h>`, and `<seppia/memory_plan.h>`.

`<seppia/memory_plan.h>` exposes `mem::simulate(snapshot, costs)`. Supply an observed limit per
resource and an ordered sequence of physical acquisitions and completed returns. Each acquisition
increases ownership. A detached handle stays charged until its physical return. Charge each device
once and include its process limit, if applicable. Unified memory devices also debit shared host
limits. Express each direct host quota independently. Supply rounded byte counts and unique owner
steps that identify an acquisition in diagnostics.

A successful `Fit` contains the projected balances. A refusal names the limiting phase, step,
resource and shortfall where known. `FitStatus::unresolved` indicates a missing observation.
This host operation checks only the supplied geometry. A live engine must separately load,
exercise its dispatches, fence and verify its backing before reporting readiness.

## Adding a New LLM Family

1. **Scaffold the canonical family skeleton first** using `scripts/new_model.py` (mandatory — enforces the **[Canonical `src/models/<family>/` File Map](CODING_STYLE.md#2-architecture--layer-boundaries)** and passes `style_scan.py --strict` + `perf_lint.py --strict` out of the box):

```bash
python3 scripts/new_model.py <family> --arch <dense|moe> [--drafter mtp|dflash2|dspark|none] [--vision] [--multi-phase-forward]
```

This creates the canonical CPU files (`arch.h`, `probe.{h,cpp}`, `prompt.{h,cpp}`, `names.{h,cpp}`), CUDA files (`<family>.{h,cpp}`, `internal.h`, `load.cpp`, `state.cpp`, `forward.cpp` or `{decode,prefill}.cpp`, optional `mtp.h` + `mtp/{load,forward}.cpp` backed by `spec::MtpDrafter` or `dspark.h` + `dspark/{load,forward}.cpp` + `spec.cpp` backed by `spec::VerifyModel`/`spec::run_verify`/`spec::PendingCommits`, optional `vision.{h,cpp}`), and `tests/common/synthetic/<family>.{h,cpp}`, and prints exact copy-pasteable registration snippets for `include/seppia/types.h`, `src/models/common/model.h`, and `CMakeLists.txt`. Add the family to `SEPPIA_RUNTIME_FAMILIES` once. CMake generates both CPU probe and runtime factory registrations in that order. Put **all** family-only `.cu`/`.cuh` files inside `src/models/<family>/kernels/`.
2. **Use `nn::Ctx` for single-source-of-truth scratch sizing and execution.** Run the exact same forward function once with `nn::Ctx::measure()` to compute peak bytes, allocate once in a `cuda::Arena`, and execute with `nn::Ctx::over(ptr, bytes, stream)`:

```cpp
void run_block(nn::Ctx& c, const BlockWeights& blk, nn::Tensor<__nv_bfloat16> h) {
  {
    auto s = c.scope();
    auto x_norm = blk.input_norm(c, h);
    auto attn_out = run_attention(c, blk, x_norm);
    nn::add_inplace(c, h, attn_out);
  }
  {
    auto s = c.scope();
    auto x_norm = blk.post_norm(c, h);
    auto mlp_out = run_mlp(c, blk, x_norm);
    nn::add_inplace(c, h, mlp_out);
  }
}

nn::Ctx mc = nn::Ctx::measure();
run_block(mc, dummy_blk, {nullptr, rows, hidden});
arena.resize(mc.total_bytes());

nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), stream);
run_block(ctx, live_blk, h);
```

3. **Reuse `src/models/common/` and `src/nn/`** for all shared family plumbing:
   - `models::Model` (`src/models/common/model.h`) with flat concrete `<family>::Model final : public models::Model` holding `models::PagedKv` + `models::KvSlots` (`src/models/common/kv_lifecycle.{h,cpp}`), `cuda::GraphCache<nn::StepKey>` + `nn::StepKey` (`src/cuda/graph_cache.h`, `src/nn/batch.h`) + `models::warm_runtime_graphs` (`.seal()`, `src/models/common/warm.{h,cpp}`) + `moe::SpillWindow` (`src/moe/spill.h`), `models::Loader` (`src/models/common/loader.{h,cpp}`, RAII teardown drain), `models::finalize_family_footprint` (`src/models/common/footprint.{h,cpp}`), `nn::LmHead` + `nn::PrunedHead::try_init` (`src/nn/head.{h,cpp}`, `src/nn/pruned_head.h`), and `weights::checkpoint::read_meta`/`try_read_meta` (`src/weights/io/checkpoint.{h,cpp}`).
   - Register the family once in `SEPPIA_RUNTIME_FAMILIES`.
4. **Register explicit CMake targets** (append `{names,probe,prompt}.cpp` to `seppia_models_probe`, add `seppia_model_<family>`) in [CMakeLists.txt](../CMakeLists.txt) and add CPU tests in `tests/cpu/<domain>/` plus L0 GPU parity tests in `tests/l0/<domain>/`.

## Build and Verification Commands (`CMakePresets.json`)

Always build inside the worktree matching [CMakePresets.json](../CMakePresets.json) (`cpu-tests` -> `build-cpu/`, `cpu-asan`/`cpu-tsan`/`sm86`/`sm89`/`sm120`/`sm121`/`dev`/`release` -> `build/<preset>/`) so cross-worktree `ccache` stays hot. For when to run each gate (Tier-1 inner loop, Tier-2 PR merge gate, cloud/`truetok` triggers, and Tier-3 parallel release gate), follow **[AGENTS.md](../AGENTS.md#development-verification--release-workflow-ssot)** as the single source of truth:

```bash
# 1. CPU-only build + single-command pre-merge gate (--mode cpu runs lint + 0-skip -L cpu + 5x -L mt)
cmake --preset cpu-tests && cmake --build --preset cpu-tests --parallel
python3 scripts/premerge_gate.py --build build-cpu --mode cpu

# 2. Host sanitizer workflows (no GPU required)
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan
python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5

# 3. GPU Release build (--preset sm89/sm86/sm120 for local iteration; --preset dev for 86;89;120 + sm_120a)
cmake --preset sm89
cmake --build --preset sm89 --parallel 4

# 4. L0 GPU tests, Law 4 zero-spill audit & diff-scoped CUDA sanitizers
ctest --test-dir build/sm89 --output-on-failure -L l0
python3 scripts/check_spills.py build/dev --strict-hot
python3 scripts/check_cuda_sanitizers.py --build build/sm89 --filter "<touched_regex>"
```
