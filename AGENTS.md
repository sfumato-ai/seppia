# `seppia` Agent Instructions

## Coding Style and Performance Engineering

Before editing `src/`, `include/`, or `tests/`, follow the core engineering guides plus [DESIGN.md](DESIGN.md):
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): six-layer architecture, adding a new LLM family under `src/models/<family>/`, and build/test/spill commands.
- [docs/CODING_STYLE.md](docs/CODING_STYLE.md): C++20/CUDA architecture, zero-stutter naming, `nn::Ctx` single-source scratch sizing, Rewrite Never Wrap, Windows MSVC `/W4` plus CUDA 12.8 rules, RAII GPU resources, and zero prose comments.
- [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md): runtime `[seppia:perf]` telemetry, static `perf_lint` CI rules, and Nsight Systems profiling.
- [docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md): first-try implementation standard for all production C++20/CUDA work.
- [docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md): mandatory persona for `unslop` audits and refactors. Unless specified otherwise, every `unslop` pass MUST be run by `BIG_CHIEF_UNSLOP`.
- [docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md): mandatory persona for PR reviews scoring 0 to 10 across four gates.

## Canonical `src/` Layout

Keep the six-layer dependency DAG strictly acyclic:
`core/ -> kernels/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`

- Put one primitive per file pair in `src/nn/`: `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`.
- Keep `src/models/common/` 100% model-agnostic with zero family includes.
- Put each LLM family in `src/models/<family>/` with family-only kernels in `src/models/<family>/kernels/`.
- Declare explicit CMake targets in [CMakeLists.txt](CMakeLists.txt) with zero `GLOB` or `GLOB_RECURSE` on `src/nn/` or `src/models/`.

## Performance Engineering and Verification Tools

Every PR touching `src/` or `include/` must pass CPU tests, verify runtime `[seppia:perf]` telemetry on GPU, and pass static perf-lint.

### 1. Static Perf-Lint

```bash
# CI gate: fails with exit 1 on ANY violation (zero baseline, zero exemptions)
python3 scripts/perf_lint.py --strict

# Full breakdown by rule and file (exits 0)
python3 scripts/perf_lint.py --report
```

Red flags blocked unless routed through `core/` semantic helpers, reserving `// perf-lint-ok:` strictly for irreducible raw `cudaDeviceSynchronize` barriers:
- `cudaDeviceSynchronize()` anywhere in `src/` or `include/`.
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in `src/nn/`, `src/models/`, `src/kernels/`, `src/tier/`, or `src/engine/{live,session,validate}.*`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp`.
- Uncached `getenv()` or `std::getenv()` anywhere in `src/` or `include/` outside `src/cli/`, `src/engine/options.cpp`, and `src/core/os/`.
- Mutable `__device__` global mailboxes in `src/kernels/`. Pass caller-owned Arena workspace pointers instead.
- Unbounded `PinnedHost`, `MappedHost`, `cudaHostRegister`, `cudaHostAlloc`, or `cudaMallocHost` allocations without checking `ram_available_bytes`, `ram_total_bytes`, `budget`, or `cuda::try_pin()`.

Review requirement enforced by runtime `[seppia:perf]` and code review:
- Never add silent fast-path fallbacks such as graph bypass, non-fused path, or pageable copy without `perf::state().note(...)`.

### 2. Runtime Fast-Path Telemetry

Printed automatically to `stderr` at the end of every generation request:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s
```

Red flags to investigate immediately:
- `decode_graph=OFF(...)` or `spec_graph=OFF(...)`: decode fell out of CUDA Graph replay into eager kernel launches.
- `l2_hints=OFF(...)` on CUDA 12.4+ and `sm_86+` where L2 evict-first is supported.
- Unexpected `reuse=none` on a multi-turn conversation that should hit `extend`, `checkpoint`, or `parked`.
- Any `[seppia:perf:warn]` line, including `perf::state().note(...)` fallback alerts such as `pageable_h2d`, `uncached_lt`, or `dequant_fallback`.

### 3. One-Command Nsight Systems Profiler

```bash
./scripts/profile_nsys.sh -o /tmp/seppia_profile -- \
  ./build/seppia bench /path/to/Inkling-2-Mini --spec --tokens 128 --runs 1
```

Red flags in `nsys stats` or GUI timeline:
- GPU idle gaps above 50 us inside decode or above 5 ms between prefill chunks.
- `nvtx_sum`: `decode_round` significantly larger than `verify_graph + draft_advance`, or unexpected spikes in `prefill_chunk` or `kv_restore`.
- `cuda_gpu_kern_sum`: naive or unfused fallback kernels or cooperative-grid stalls climbing into the top 10.
- `cuda_gpu_mem_time_sum`: large unexpected Host-to-Device or Device-to-Host copy stalls during decode steps.

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache`:** Local (`/home/lurenss/.local/bin/ccache` 4.10.2, `CCACHE_DIR=/mnt/stash4t/ccache`, `CCACHE_NOHASHDIR=1`, `CCACHE_BASEDIR=/mnt/stash4t/seppia-wt`) and RTX 3090 (`/media/zuppif/Cancro/inkling-lab/tools/bin/ccache` 4.10.2, `CCACHE_DIR=/media/zuppif/Cancro/ccache`, `CCACHE_NOHASHDIR=1`, `CCACHE_BASEDIR=/media/zuppif/Cancro/inkling-lab`). Always pass `-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache` at `cmake` configure; add `-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache` on hosts with `ccache >= 4.10` (older `ccache 4.5.1` segfaults wrapping CUDA `nvcc`). Delete finished worktrees and build directories immediately after merge.
- **Narrow local targets + mandatory multi-arch CUDA spill audit:** For fast local iteration, build only `--preset sm86` (3090) or `--preset sm89` (4090) with `--target seppia` plus the 1-2 touched test targets instead of bare `cmake --build` across every unrelated target; let GitHub CI run the full Linux+Windows CPU matrix. Before merging any `.cu` or `.cuh` change, compile and spill-audit across supported arches (`sm86`/`sm89`, `python3 scripts/check_spills.py <build-dir> --strict-hot`) and verify on owned GPUs.
- **Physical host guard (`sfumato-guard`) & zero `/tmp` RAM waste:** Wrap every local build (`sfumato-guard build`) and heavy GPU/RAM run (`sfumato-guard gpu`) in `/home/lurenss/.local/bin/sfumato-guard` (shared `/tmp/sfumato_heavy.lock`, 14 GiB / 38 GiB cgroup cap, 0 swap, `-j4` max, NVMe `TMPDIR`). Never place worktrees, build directories, or `--kv-disk` caches in `/tmp` (`tmpfs` = RAM); use NVMe (`/mnt/stash4t/seppia-wt/` locally; `/media/zuppif/Cancro/inkling-lab/` on 3090 serialized via `flock /tmp/seppia_3090_build.lock` and `flock /tmp/seppia_3090_gpu.lock`).
- **Targeted `compute-sanitizer` only:** Run `--tool racecheck` or `--tool synccheck` only on focused L0 kernel tests (`test_kernels_*`, `test_models_lora_fold`) — never full multi-block lifecycle tests. Use `--tool memcheck` for lifecycle tests.

## Pre-Code and Test Discipline

- Inspect actual current code paths, default values, metadata, and callers before editing rather than trusting prior summaries.
- Register-audit every touched CUDA kernel at full production shapes with `cuobjdump` and `ptxas` for `0` spills and `0` SASS `STL`/`LDL`.
- Keep all code portable across Linux GCC `-Wall -Wextra -Werror`, Windows MSVC `/W4`, and CUDA 12.8+ with no nested generic-lambda `constexpr` captures.
- Every benchmark or comparison MUST be strictly apples-to-apples on identical task, inputs, context length, quantization mode, and measured hardware.
