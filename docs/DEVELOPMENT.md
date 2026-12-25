# Development Guide

`seppia` is a native C++20/CUDA LLM inference engine built around an acyclic layer stack. Model code reads top-to-bottom like PyTorch while compiling down to fused BF16, FP8, INT8, INT4, EXL3, and NVFP4 Tensor Core kernels with zero heap allocations on the hot path.

## Architecture

Dependencies flow strictly downward:
`core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`
(with `weights/`, `gpu/`, `tier/`, `edit/`, `text/`, and `image/` feeding upward cleanly).

```text
src/
├── core/              # OS (os.h + os/{fs,mem,proc,term}.cpp), Bump, layout, math, GGUF, Safetensors, Perf, CUDA RAII (cuda_check.h, stream.h, Arena, Heap, Graph, Uploader)
├── weights/           # Dense and expert weight policies, storage descriptors, and host s8tc MoE repacking (policy.cpp, repack_moe.{h,cpp})
├── gpu/               # Hardware facts and runtime precision/path selection (profile.cpp, device.cpp, cluster_probe.cu)
├── kernels/           # Hand-tuned CUDA/PTX kernels (common w/ s8tc_moe_layout.h, attn, blas, control, dense, gdn, head, moe w/ repack.cu & s8tc.cu, norm, rope)
├── lora/              # Model-agnostic LoRA/DoRA/Kronecker/LoHa parsing, stacking, and GPU folding (lora.h, keys.cpp, stack.cpp, fold.cu)
├── edit/              # Model-agnostic activation ablation/steering parser and uploader (edit.h, parse.cpp, upload.cpp)
├── nn/                # Composable primitives: one primitive per file pair (tensor.h, ctx.h, norm, linear, mlp, embedding, attn, moe, head)
├── models/
│   ├── common/        # 100% model-agnostic runtime (root seams + 5 cohesive subdirs: dflash2/, spill/, spec/, vision/, hybrid/; zero *_helpers.*)
│   └── <family>/      # Self-contained model family folder (scaffolded via scripts/new_model.py) + kernels/, mtp/, dspark/ subdirs only
├── tier/              # KV and weight residency tiers (slab, disk, host_ram, make)
├── engine/            # Session lifecycle, scheduler, options, validate, fake, live
├── text/              # Tokenizer, Jinja chat templates, streaming UTF-8, XGrammar
├── image/             # Native image decode for multimodal prompts
├── serve/             # OpenAI-compatible HTTP/SSE server and web UI
└── cli/               # CLI binary (serve, bench, ppl, validate, warmup, suffix-build, doctor), HUD, and bench suite
```

Rules of thumb:
- Put one primitive per file pair in `src/nn/`.
- Keep `src/models/common/`, `src/lora/`, `src/edit/`, and `src/text/` free of model-specific tensor names, layer counts, or special token IDs (only `src/models/common/registry.cpp` includes family headers).
- Put every model family in its own self-contained `src/models/<family>/` folder with family-only CUDA kernels under `src/models/<family>/kernels/`.
- List sources explicitly in [CMakeLists.txt](../CMakeLists.txt) for `seppia_core_{host,cuda}`, `seppia_edit_{host,}`, `seppia_lora_{host,}`, `seppia_kernels_{common,attn,gdn,head,norm,rope}`, `seppia_nn`, `seppia_models_common{_host,}`, and every model target (`seppia_model_<family>{_host,}`). Never use `GLOB` or `GLOB_RECURSE` on `src/nn/`, `src/lora/`, `src/edit/`, or `src/models/`.
- See [docs/CODING_STYLE.md](CODING_STYLE.md) for Code Judo, naming, RAII, portability, and comment hygiene.

## Host SDK memory checks

Rebuild beta SDK consumers with matching 0.8.4 headers and archives. CMake consumers can use
`find_package(Seppia 0.8.4 EXACT REQUIRED)` and link `seppia::sdk`. The library exports the changed
memory API in the inline namespace `seppia::gpu::v084`. The previous aggregate model estimator has
left the SDK. Executable plans and model layouts are private to the engine.

`<seppia/memory_plan.h>` exposes `gpu::plan_memory(snapshot, costs)`. Supply an observed limit per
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

This creates the exact `_host` files (`arch.h`, `probe.{h,cpp}`, `prompt.{h,cpp}`, `names.{h,cpp}`, plus `load_host.{h,cpp}` for `--arch moe`), CUDA files (`<family>.{h,cpp}`, `internal.h`, `load.cpp`, `state.cpp`, `forward.cpp` or `{decode,prefill}.cpp`, optional `mtp.h` + `mtp/{load,forward,slots}.cpp` or `dspark.h` + `dspark/{load,forward}.cpp` + `spec.cpp`, optional `vision.{h,cpp}`), and `tests/cpu/models/<family>.cpp`, and prints exact copy-pasteable registration snippets for `include/seppia/types.h`, `src/models/common/model.h`, and `CMakeLists.txt`. Add the family to `SEPPIA_RUNTIME_FAMILIES` once. CMake generates both host probe and runtime factory registrations in that order. Put **all** family-only `.cu`/`.cuh` files inside `src/models/<family>/kernels/`.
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

3. **Reuse `src/models/common/`** for CUDA Graph capture and LRU replay via `model::GraphCache` and `model::capture_or_replay` (`src/models/common/graph.h`), and register the family in `SEPPIA_RUNTIME_FAMILIES`.
4. **Register explicit CMake targets** (`seppia_model_<family>_host`, `seppia_model_<family>`) in [CMakeLists.txt](../CMakeLists.txt) and add CPU tests in `tests/cpu/` plus L0 GPU parity tests in `tests/l0/`.

## Build and Verification Commands (`CMakePresets.json`)

Always build inside a nested `<wt>/build/<preset>` directory matching [CMakePresets.json](../CMakePresets.json) (`cpu-tests`, `cpu-asan`, `cpu-tsan`, `sm86`, `sm89`, `sm120`, `sm121`, `native`, `native-win`, `custom-win`, `dev`, `release`) so cross-worktree `ccache` stays hot:

```bash
# 1. Static lint & style gates (must exit 0 with 0 violations)
python3 scripts/perf_lint.py --strict
python3 scripts/style_scan.py . --include-tests --strict

# 2. CPU-only and sanitizer workflows (no GPU required)
cmake --workflow --preset cpu-tests
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan

# 3. GPU Release build (--preset sm89 on RTX 4090, --preset sm86 on RTX 3090, --preset dev for 86;89;120 + sm_120a)
cmake --preset dev
cmake --build --preset dev --parallel 4

# 3b. Native Linux single-GPU build: auto GPU-arch detection (nvidia-smi), -march=native
#     host tuning, LTO; installs a stripped binary (user-level unit: deploy/systemd/seppia.service)
cmake --preset native
cmake --build --preset native --parallel 4
cmake --install build/native --prefix ~/.local

# 3c. Custom single-GPU build: same auto-detection, but an explicit CPU target
#     instead of -march=native (SEPPIA_CPU_ARCH -> -march, SEPPIA_CPU_TUNE ->
#     -mtune, SEPPIA_LTO_MODE=auto|off|thin|full for link-time optimization)
cmake -B build/custom -DSEPPIA_ENABLE_LEGACY_ARCH=OFF -DSEPPIA_CPU_ARCH=x86-64-v3
cmake --build build/custom --parallel 4

# 3d. Native Windows build (MSVC/clang-cl): /arch:AVX2 host tuning, /GL + /LTCG
#     LTO, nvidia-smi auto-detection; custom-win takes an explicit /arch value
cmake --preset native-win
cmake --build --preset native-win --parallel 4

# 4. Test tiers: CPU-only, L0 GPU kernels/primitives, L1 full-model checks
CUDA_VISIBLE_DEVICES="" ctest --test-dir build/dev --output-on-failure -L cpu
ctest --test-dir build/dev --output-on-failure -L l0
ctest --test-dir build/dev --output-on-failure -L l1

# 5. Law 4 zero-spill audit & multi-warp CUDA sanitizer
python3 scripts/check_spills.py build/dev --strict-hot
python3 scripts/check_cuda_sanitizers.py build/dev
```
