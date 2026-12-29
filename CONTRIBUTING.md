# Contributing to Seppia

Thank you for contributing to **Seppia**! Both **human contributors and AI coding agents** must follow this workflow on their own branch before opening a pull request or requesting review.

## Read First

1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — single source of truth for C++20/CUDA architecture, Code Judo, layer boundaries, RAII, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — required for kernel, memory, or performance changes (`[seppia:perf]`, `perf_lint.py`, `nsys`, `ncu`, `check_spills.py`, `check_cuda_sanitizers.py`, `profile_mem.py`).
3. **[AGENTS.md](AGENTS.md)** — House personas and verification workflow index.
4. **[DESIGN.md](DESIGN.md)** & **[docs/MODULES.md](docs/MODULES.md)** — public seams, module dependency DAG, and test layout.

## Pre-PR Loop (On Your Branch)

### Step 0 — Spec & 4 House Auditors (Before Coding)
For any new capability, architectural change, shared-contract edit, or new LLM family, lock the spec BEFORE coding by running the 4 House Auditors in parallel: **[Simplicity](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)**, **[Maintainability](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)**, **[Extensibility](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)**, and **[Test Rigor](docs/HOUSE/AUDITOR_TEST_RIGOR.md)** until all 4 return `PASS` (`>= 9.0`).

### Step 1 — Scope & Model-Agnostic Placement
Ensure the change earns its long-term maintenance cost (no one-off scripts, duplicate knobs, or unsupported pre-`sm_86` GPUs). Follow **[docs/CODING_STYLE.md](docs/CODING_STYLE.md) §2** and the **Rule of Two** (1 model -> `src/models/<family>/`; 2+ models or general capability -> shared layer):

| Change Type | Placement & Contract |
| :--- | :--- |
| **Shared capability** (LoRA folding, activation edits, KV/weight formats, drafters, KV tiering, vision helpers, logprobs, structured outputs) | Put parameterized math/kernels/loaders in `src/core/`, `src/mem/`, `src/cuda/`, `src/kernels/`, `src/lora/`, `src/nn/`, `src/spec/`, `src/tier/`, `src/vision/`, `src/weights/`, `src/models/common/`, `src/text/`, or `src/engine/` (shared options in `src/engine/options.{h,cpp}` and `src/cli/args.{h,cpp}`; zero hardcoded family constants or special token IDs). Validate incompatibilities upfront in `src/engine/options.cpp` / `gpu::pick()` and add a `-L cpu` test in `tests/cpu/<layer>/`. |
| **Family-only wiring / kernel** | Live in `src/models/<family>/` (family-only `.cu`/`.cuh` in `src/models/<family>/kernels/`). Zero edits to `src/core/`, `src/kernels/`, `src/lora/`, `src/nn/`, `src/spec/`, `src/models/common/` (outside `registry.cpp`), `src/text/`, `src/engine/live.cpp`, `src/serve/`, or `src/cli/`. |
| **New LLM family** | Self-contained `src/models/<family>/` + **1** registration entry in `src/models/common/registry.cpp` + explicit targets (`seppia_model_<family>_host`, `seppia_model_<family>`) in `CMakeLists.txt` (zero `GLOB`/`GLOB_RECURSE`). Add `-L cpu` probe/prompt tests in `tests/cpu/models/` and `-L l0` kernel parity tests in `tests/l0/`. |

- **Public seams (`include/seppia/`):** Keep `include/seppia/{types,model_config,kv,weights,gpu_facts,edit_visit,weights_policy,gpu,mem,admission,memory_plan,edit,draft,tier,vision,engine}.h` 100% NVCC-free, additive, and split cleanly between kernel-safe POD headers and host-only headers.

### Step 2 — Build & Local Gates

```bash
# 1. Fail-fast static style & hot-path lint checks (must exit 0)
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 scripts/test_profile_mem.py

# 2. CPU-only & sanitizer workflows (via CMakePresets.json — zero GPU required)
cmake --workflow --preset cpu-tests
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan
for i in 1 2 3 4 5; do ./build/cpu-tsan/test_concurrency; done

# 3. GPU Release build (nested <wt>/build/<preset> matching CMakePresets.json)
#    Use --preset sm89 (RTX 4090) or --preset sm86 (RTX 3090) during dev iteration;
#    use --preset dev ("86;89;120" + sm_120a) for final multi-arch spill audit.
cmake --preset dev
cmake --build --preset dev --parallel 4
ctest --test-dir build/dev -L cpu --output-on-failure
ctest --test-dir build/dev -L l0 --output-on-failure

# 4. CUDA spill, racecheck & memory gates (when touching CUDA, loaders, or tiers)
python3 scripts/check_spills.py build/dev --strict-hot
python3 scripts/check_cuda_sanitizers.py build/dev
python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- <cmd>
```

- **Fast dev iteration:** Build narrow targets (`cmake --build --preset sm89 --target test_kernels_<touched>`) and run `compute-sanitizer --tool synccheck` / `--tool racecheck` directly on focused `test_kernels_*` binaries (`--tool memcheck` for lifecycle tests). Always build inside `<wt>/build/<preset>` (never sibling `../build-*` dirs) so cross-worktree `ccache` stays hot.
- **Windows MSVC checklist:** Keep `#ifdef _WIN32` strictly inside `src/core/os*`, route file I/O through `os::open_file_write()`/`os::sync_file()`/`os::atomic_replace()`, avoid VLAs/POSIX headers, keep designated initializers in strict declaration order, and avoid nested generic-lambda `constexpr` captures.

### Step 3 — `BIG_CHIEF_UNSLOP` on Your Own Branch
When triggered (`>= 250` changed lines, `>= 5` touched source files, or any architectural/API change — see **[BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)**), run `BIG_CHIEF_UNSLOP` on your branch and resolve all `BUG`, `CUT`, and structural blockers before opening or finalizing the PR.

### Step 4 — `ROOFLINE_WARLORD` (Mandatory for `.cu`/`.cuh` Kernels)
When adding or editing CUDA/PTX kernels, run **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** alongside Step 2's CUDA gates: verify `0` hot spills across `sm_86`/`sm_89`/`sm_120`/`sm_120a` on CUDA `12.8` and `13.4`, audit `ld.cs`/`st.cs` L2 eviction hints, register new L0 tests in CTest `-L l0` (auto-discovered by `scripts/check_cuda_sanitizers.py`), and measure apples-to-apples timings + `seppia validate --compare-logits` parity on the exact target GPU.

## Open PR & Land

1. **Draft until hardware-proven:** Open bug-fix, kernel, and model PRs as `--draft` until real-hardware proofs are attached; mark **Ready for Review** once Steps 0–4 pass.
2. **Sign the CLA:** Because Seppia is dual-licensed under the **Business Source License 1.1** ([LICENSE](LICENSE)) and paid Commercial Licenses, all external contributors must sign the [Sfumato AI Contributor License Agreement](CLA.md). Reply once to the CLA Assistant bot comment:
   ```text
   I have read the CLA Document and I hereby sign the CLA
   ```
   You only need to sign once; the CLA covers present and future contributions across `sfumato-ai` repositories.
3. **Branch ownership:** Push all review fixes to your own branch. Maintainers do not push commits onto external forks uninvited.
4. **How PRs land:** **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** scores every PR (`0–10`) across Gates 0–3 and routes PRs via its 4-outcome Escalation Matrix.

## Required PR Shape

1. **Summary & linked issue:** What changed, why, and `Fixes #...` / `Refs #...`.
2. **Reproducible CLI & hardware:** Exact `seppia bench` / `validate` / `ppl` / `serve` commands (model, `--quant`, `--ctx`, `--spec`) and GPU model.
3. **Apples-to-apples Before vs After proof:** Identical model, quant, context length, speculative mode, cache state, and GPU — timing table (`Prefill tok/s`, `Decode tok/s`, `TTFT`, `Peak VRAM`), `[seppia:perf]` lines, and `seppia validate --compare-logits` / L0 parity results.

## Third-Party Dependencies

Do not statically link GPL/LGPL code or vendor non-commercial code. Any new third-party dependency must be permissively licensed (MIT, BSD, or Apache-2.0) and recorded in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
