# `seppia` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `src/`, `include/`, or `tests/`, follow the core engineering guides plus [DESIGN.md](DESIGN.md):
- [docs/CODING_STYLE.md](docs/CODING_STYLE.md): single source of truth for C++20/CUDA architecture, Code Judo, layer boundaries, `nn::Ctx` single-source scratch sizing, Rewrite Never Wrap, RAII GPU resources, Windows MSVC `/W4` + CUDA 12.8 rules, and zero prose comments.
- [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md): runtime `[seppia:perf]` telemetry, static `perf_lint.py` CI rules, `nsys`, `ncu`, `check_spills.py`, `check_cuda_sanitizers.py`, and `profile_mem.py`.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): layer architecture, adding a new LLM family under `src/models/<family>/`, and `CMakePresets.json` build/test/spill commands.
- [docs/MODULES.md](docs/MODULES.md) & [docs/CLI.md](docs/CLI.md): module map, public seams, test inventory, and complete CLI flag reference.

## House Personas (Typed Subagents — Sequential Relay, Never Bundle into `self`)

Define each persona via `define_subagent` with its exact `docs/HOUSE/<NAME>.md` as `SystemPrompt` (never cram multiple roles into generic `self`), and chain them sequentially on each Wave's worktree: `GEMS_INDIANA_JONES → 4× AUDITOR_* → FUCKING_BIG_DICK_BUILDER → ROOFLINE_WARLORD (loop until target SOL/E2E hit) → THE_SEGFAULT_BUTCHER → BIG_CHIEF_UNSLOP (LAST on final SHA)`.

| Agent | Trigger Automatically When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA first-try implementation standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit (`>= 250` lines, `>= 5` files, or arch/API change) — **mandatory LAST on final SHA**. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | PR gatekeeper, external PR reviews, fail-closed path router, and scorer (`0–10`). |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` edit or kernel `< 95%` SOL/HBM: Cold-L2 Graph `% SOL`, `ncu` stall audit, dual-CUDA `0` hot spills, L2 eviction audit. |
| **[GEMS_INDIANA_JONES](docs/HOUSE/GEMS_INDIANA_JONES.md)** | **FIRST** before any Wave/Perf spec OR whenever profiling shows `< 75%` E2E HBM / `< 50%` kernel SOL / `> 10%` step-time cliff: read-only raid (`basalt`, `perence`, `Sparkles`, `Strata`, `exllamav3`, `llama.cpp`, `vLLM`, `flashinfer`, arXiv) + Booby-Trap map. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Class A/B/C/D Anti-Band-Aid fixes. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`ncu`/`compute-sanitizer`, OOM/race/leak audits. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with the other 3 Auditors before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, public seams, Windows/arch portability. |
| **[AUDITOR_TEST_RIGOR](docs/HOUSE/AUDITOR_TEST_RIGOR.md)** | Real production tests, `cpu-tsan`/`cpu-asan`, `check_cuda_sanitizers.py`, unhappy paths & caps. |

## Canonical `src/` Layout

Keep the layer dependency DAG strictly acyclic (full architecture & anti-slop rules live in [docs/CODING_STYLE.md](docs/CODING_STYLE.md) §1–2):
`core/ -> cuda/ -> kernels/ -> moe/ -> lora/ -> nn/ -> spec/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`
(with pure-CPU side-branches `mem/`, `weights/`, `tier/`, `text/`, `vision/` feeding upward without cycles).

- **ONE `src/cuda/` hardware layer & ONE pure-CPU `src/mem/` owner:** All ML-free CUDA primitives live in `src/cuda/`; all memory headroom, pin-budget, and planning math live in `src/mem/`.
- **Zero hard LOC caps:** Never cap file or function line counts (`<= 120 LOC`, forced `< 1000`-LOC splits). Keep cohesive logic together; split only on independent domains or uniform model phases.
- Put one primitive per file pair in `src/nn/`: `dispatch.{h,cpp}` (`seppia_nn_dispatch`, pure CPU), `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `embedding.{h,cpp}`, `attn.{h,cpp}`, `moe.{h,cpp}`, `head.{h,cpp}`.
- Keep `src/weights/`, `src/models/common/`, `src/lora/`, and `src/text/` 100% model-agnostic with zero family includes (only `src/models/common/registry.cpp` registers families).
- Put each LLM family in `src/models/<family>/` with uniform canonical filenames & function names (`<family>.{h,cpp}`, `arch.h`, `internal.h`, `probe.{h,cpp}`, `prompt.{h,cpp}`, `names.{h,cpp}`, `load.{h,cpp}`, `state.{h,cpp}`, `forward.{h,cpp}`, `batch.cpp`, `spec.cpp`, optional `vision.{h,cpp}` + `mtp/{load,forward}.cpp` or `dspark/{load,forward}.cpp` + `kernels/`), initialized via `python3 scripts/new_model.py`.
- Declare explicit CMake targets in [CMakeLists.txt](CMakeLists.txt) with zero `GLOB` or `GLOB_RECURSE` on `src/weights/`, `src/nn/`, `src/lora/`, or `src/models/`.

## Pre-Merge Gates & SOTA Verification Matrix

- **Single-command verification gate (SSOT):** Run **`python3 scripts/premerge_gate.py --build <dir> --mode <lint|cpu|gpu|auto>`** (`lint`: `style_scan --strict`, `perf_lint --strict`, all `scripts/test_*.py`; `cpu`: `lint` + 0-skip `ctest -L cpu` under `CUDA_VISIBLE_DEVICES=""` + `5×` `ctest -L mt`; `gpu`: `cpu` + `check_spills.py --strict-hot` + `ctest -L l0` + `check_cuda_sanitizers.py`).

| Layer / Gate | Exact Command | What It Guards & When Agents Must Run It |
| :--- | :--- | :--- |
| **Single-command pre-merge gate** | `python3 scripts/premerge_gate.py --build build/sm89 --mode <lint\|cpu\|gpu\|auto>` | Mandatory before every PR/handoff (`lint` ~20s, incl. `gate_contract.py --check-version` parity also enforced by `.github/workflows/release.yml` `preflight`; `cpu` 0-skip CPU + `5×` `-L mt`; `gpu` adds spills + `-L l0` + CUDA sanitizers). |
| **CPU unit & serve tests** | `cmake --workflow --preset cpu-tests` | Zero-GPU host suite (parsers, registry, tokenizer, HTTP/SSE, scheduler, C++20 SDK). |
| **Host ASan + LSan + UBSan** | `cmake --workflow --preset cpu-asan` | Memory/UB/leak gate (`scripts/lsan.supp`). Run on parser, HTTP, C++20 SDK, RAII, or memory edits. |
| **Host ThreadSanitizer (`5×`)** | `cmake --workflow --preset cpu-tsan` + `python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5` | Data-race & lock-order gate across server, scheduler, and concurrency suites. |
| **SASS register spills** | `python3 scripts/check_spills.py build/dev --strict-hot` | Enforces `0` hot spills (`STACK:0 LOCAL:0 0 STL/LDL`) across `sm_86`/`sm_89`/`sm_120`/`sm_120a`. |
| **Refactor parity guard** | `python3 scripts/check_refactor_parity.py snapshot --repo . --build build/sm89 --out <before>.json` + `compare --before <before>.json --after <after>.json [--rename-map old=new]` | 5-way mechanical conservation gate for multi-file refactors/splits: critical compile/SIMD flags, CUDA kernels & spills, CTest targets, source markers (`perf::state().note`, NVTX, model registration), and exported `seppia::` symbols. |
| **CUDA sanitizers (GPU)** | `python3 scripts/check_cuda_sanitizers.py --build build/sm89` (`--filter <regex>`) | Auto-discovers `-L l0` GPU tests via CTest JSON (`memcheck+synccheck+racecheck+initcheck`; sets scoped `SEPPIA_SANITIZER_FAST=1` only on non-`--full` `racecheck`/`initcheck` and scrubs it on `memcheck`/`synccheck`/`--full`/`ctest_zero_skip`). |
| **VRAM / RSS leak gate** | `python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- ./build/sm89/seppia bench ...` | Enforces `0 MiB` VRAM/RSS/FD leak across repeated runs. |
| **Nsight Systems / Compute** | `./scripts/profile_nsys.sh -o /mnt/stash4t/tmp/seppia_profile -- ...` / `./scripts/profile_ncu.sh -o /mnt/stash4t/tmp/seppia_ncu -k "<rx>" -- ...` | CUDA Graph replay sanity, idle-gap audit, and Tensor Core / stall-bound roofline profiling. |
| **nsys SQLite budget gate** | `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite [--expect-pruned-head] --baseline <base>.json --max-regress-pct 3.0 --strict` | Fails on live `cudaGraphInstantiate*`, `cudaDeviceSynchronize`, eager storms, forbidden decode fallback kernels, or `> 3%` per-category `ms/rnd` regressions. |
| **Serve greedy & batch identity** | `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt` | ~45s live-server gate: repeat determinism, `Solo == C=4` batch identity, `Solo-after-C=4` lifecycle, `~1,500`-tok long prefill, and `--save-ref`/`--compare-ref` parity. |
| **Tiered GPU release gate** | `python3 scripts/release_gate_gpu.py --bin build/sm89/seppia --manifest <manifest> --tier <quick\|release> [--cases ...]` | Tier-2 PR gate (`--tier quick`, `<= 5 min` local, 1 representative per affected arch trait) and Tier-3 pre-release gate (`--tier release`, all shipped families, incl. `seppia plan --json`-driven multi-`C` serve torture with `--tools`/`--long-determinism`/`--long-ctx-math`). |

### 1. Static Perf-Lint & Style Scan Rules

Enforced automatically by `python3 scripts/premerge_gate.py --mode lint` (`scripts/perf_lint.py --strict` and `scripts/style_scan.py . --include-tests --strict`):

Red flags blocked by `scripts/perf_lint.py` unless routed through `core/` semantic helpers (reserving `// perf-lint-ok:` strictly for irreducible raw `cudaDeviceSynchronize` barriers):
- `cudaDeviceSynchronize()` anywhere in `src/` or `include/` (`device-sync`).
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in `src/nn/`, `src/lora/`, `src/spec/`, `src/models/`, `src/kernels/`, `src/tier/`, `src/weights/`, or `src/engine/{live,validate}.*` (`hot-path-sync-alloc`).
- Hot-path `cudaEventSynchronize()` or raw host-side `.sync()`/`.sync_noexcept()` (`hot-event-sync`): route `Stream` drains through `src/cuda/check.h` (`cuda::sync_download`, `cuda::sync_setup`, `cuda::drain_teardown`) and `Event` drains through `src/cuda/stream.h` (`cuda::sync_download`, `cuda::sync_stage`, `cuda::sync_setup`, `cuda::sync_diagnostic`, `cuda::drain_teardown`).
- `pdl_launch(..., enable_pdl)` / `launch_pdl(..., enable_pdl)` where the target `__global__` kernel (including transitive `__device__` helpers) lacks `pdl_wait()` / `pdl_wait_fenced()` (`pdl-missing-wait`).
- Plain stores to mapped-host / doorbell payloads before `__threadfence_system()` / `st.release.sys` (`sys-release-plain-store`) or `__ldcv`/`__ldcg`/`__ldg` reads inside `.sys`-synchronized kernels (`sys-acquire-weak-load`): use explicit `st.relaxed.sys.global.*` / `ld.relaxed.sys.global.*`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp` (`uncached-lt-heuristic`).
- Uncached `getenv()` or `std::getenv()` anywhere in `src/` or `include/` outside `src/cli/`, `src/engine/options.cpp`, and `src/core/os/` (`hot-getenv`).
- Mutable `__device__` global mailboxes in `src/kernels/` (`static-device-mailbox`). Pass caller-owned `Arena` workspace pointers instead.
- Unbounded `PinnedHost`, `MappedHost`, `cudaHostRegister`, `cudaHostAlloc`, or `cudaMallocHost` allocations without checking `ram_available_bytes`, `ram_total_bytes`, `budget`, or `cuda::try_pin()` (`unbounded-pin`).
- Upward layer includes across `weights/`, `kernels/`, `lora/`, `nn/`, `text/`, or `models/common/` (`layer-include-leak`), model-specific predicates/identifiers (`qwen`, `nemochonk`, `deepseek`, `inkling`, `muse`, `llama`, `mistral`, `gemma`, `minimax`, `dspark`) leaked into shared layers (`weights/`, `kernels/`, `nn/`, `text/`, `lora/`, and `models/common/` excl. `registry.cpp` & `model.h`) (`model-leak-identifier`), family-collapse regressions (`step-key-incomplete`, `spill-window-unguarded`, `family-pageable-slot-pages`, `loader-missing-drain`, `graph-live-capture-post-seal`), speculative/MTP regressions (`deferred-flush-unpinned-h2d`, `stale-slot-cap-literal`, `sparse-scratch-probe-list`), hot-path hazards inside `src/models/<family>/{mtp,dspark}/forward.cpp`, and nested generic-lambda `constexpr` captures in host code that break MSVC/CUDA 12.8 (`msvc-nested-lambda-capture`).

Mechanical structural & layout gates blocked by `scripts/style_scan.py . --include-tests --strict`:
- `slop_filename`: bans `_(helpers?|utils?|misc).(h|hpp|cuh|cpp|cu)` under `src/` and `*_common.*` inside `common/` (shrinking legacy allowlist enforced by `stale_allowlist`).
- `shared_family_filename`: bans model-family stem prefixes (`qwen`, `nemochonk`, `deepseek`, `inkling`, `muse`, `llama`, `mistral`, `gemma`, `minimax`, `dspark`) in `src/{weights,models/common,nn,kernels,lora,text}/`.
- `family_duplicate_boilerplate`, `family_direct_head_launch`, `probe_hardcoded_graph_bytes`, `no_family_mtp_slots_file`, `family_solo_sampler_fork`, `host_split_filename`, `callback_bag_struct`, `banned_legacy_namespace`, & `cuda_ifdef_in_shared_header`: enforces shared primitives, zero `*_host`/`*_core`/`*_cuda` splits across `src/` & `tests/`, zero callback bags, zero legacy namespaces (`seppia::model`, `seppia::image`, `admission::v084`, `gpu::v084`), and zero `#ifdef SEPPIA_HAS_CUDA` in `src/{spec,models/common,vision}/` headers (zero hard LOC caps).
- `canonical_filename` & `model_family_allowlist` & `stale_allowlist`: enforces uniform model family filenames and deletes retired allowlist entries.

Review requirement enforced by runtime `[seppia:perf]` and code review:
- Never add silent fast-path fallbacks such as graph bypass, non-fused path, or pageable copy without `perf::state().note(...)`.

### 2. Runtime Fast-Path Telemetry

Printed automatically to `stderr` at the end of every generation request:

```text
[seppia:perf] decode_graph=ON(replays=128) spec_graph=ON(replays=34) l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s vram=20.48/23.52GiB
```

Red flags to investigate immediately:
- `decode_graph=OFF(...)` or `spec_graph=OFF(...)`: decode fell out of CUDA Graph replay into eager kernel launches.
- `l2_hints=OFF(...)` on CUDA 12.4+ and `sm_86+` where L2 evict-first is supported.
- Unexpected `reuse=none` on a multi-turn conversation that should hit `extend`, `checkpoint`, or `parked`.
- Any `[seppia:perf:warn]` line, including `perf::state().note(...)` fallback alerts such as `pageable_h2d`, `uncached_lt`, or `dequant_fallback`.

### 3. Profiler Red Flags (`profile_nsys.sh` & `profile_ncu.sh`)

Red flags in `nsys stats` / `profile_ncu.sh` or GUI timeline:
- `profile_nsys.sh` CUDA Graph & Sync Sanity Check flagging `cudaGraphLaunch=0` or any `cudaDeviceSynchronize` stall.
- GPU idle gaps above 50 us inside decode or above 5 ms between prefill chunks.
- `nvtx_sum`: `decode_round` significantly larger than `verify_graph + draft_advance`, or unexpected spikes in `prefill_chunk` or `kv_restore`.
- `cuda_gpu_kern_sum`: naive or unfused fallback kernels or cooperative-grid stalls climbing into the top 10.
- `cuda_gpu_mem_time_sum`: large unexpected Host-to-Device or Device-to-Host copy stalls during decode steps.
- `profile_ncu.sh`: `STALL-BOUND` hot kernels (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`) or low `TC%` where Tensor Cores should dominate.
- **Mandatory 3-tier verification balance (speed in inner loops, zero blind spots at merge/release):**
  - **Tier 1 — Inner loop (`<= 90s`, per commit):** `premerge_gate.py --mode lint` (`~20s`) + targeted `ccache` build + affected CPU/L0 tests (`1–5s` each) + offline multi-arch `check_spills.py --strict-hot` (`.cu`/`.cuh` only). Zero real-weight runs, zero cloud.
  - **Tier 2 — PR merge gate (`<= 5–8 min` on 1 local GPU — NO blind merges, NO "merge now, profile at release" batching):** `premerge_gate.py --mode cpu` + diff-scoped L0/spills + **trait-routed real-weight BEFORE → AFTER check** (`check_serve_identity.py --concurrency 4 --long-prompt` + `validate` + `check_nsys_budget.py --strict` across short, **deep-ctx `>= 32K`**, and `C=4`/`wide_suffix`, requiring `0` forbidden fallbacks, `live_graph_inst_count == 0`, and `<= 1–3%` delta vs saved `main` baseline):
    - *Single-family edit (`src/models/<family>/` only):* verify **that family only**.
    - *Shared kernel/nn/common/lora/edit:* verify **1 representative checkpoint per affected architecture trait** (e.g., dense, MoE, hybrid, drafter — never `O(N)` all families on routine PRs, and never single-trait sign-off when touching multi-trait code) + `ROOFLINE_WARLORD` on every `.cu`/`.cuh`.
    - *Engine/planner/VMM/tier/warmup/serve edit:* run `scripts/release_gate_gpu.py --tier quick` (`~3–5 min`, incl. tight-24GiB `M5`/`M6` shrink→regrow) AND verify high-VRAM (`>= 80 GiB`) parity in `MemoryPlan`/warmup tests so 24 GiB pessimism never leaks to 32–96 GiB GPUs.
    - *Multi-Arch Live Execution Law (Fail-Closed — ALL `.cu`/`.cuh` edits):* Whenever a diff touches shared `.cu`/`.cuh` kernels or arch-specific kernels (`*_120a*`, `sm_86`/`sm_89`/`sm_120`/`sm_120a` PTX/PDL/MMA/TMA/dispatch, split-K / CTA-occupancy / dispatch ceilings), you **MUST** compile (`check_spills.py --strict-hot`, `0` hot spills) AND **execute the affected L0 kernel tests + `compute-sanitizer` (`memcheck`/`synccheck`/`racecheck`) LIVE on EVERY affected GPU architecture (`sm_86` RTX 3090, `sm_89` RTX 4090, and cloud `sm_120`/`sm_120a` Blackwell)** — offline compile-only or single-GPU (`sm_89`-only) testing is **strictly rejected**.
  - **Tier 3 — Pre-release gate (before any release tag):** run `scripts/release_gate_gpu.py --tier release --with-nsys` (`--tier release` auto-enforces `truetok --tier core` and fails closed if any baseline lacks `truetok_pass_rates`) across **all shipped families** and **ALL owned GPUs (`sm_86` RTX 3090, `sm_89` RTX 4090, `sm_120` RTX 5090, `sm_120a` RTX PRO 6000)** (`0` forbidden fallbacks, `0` live graph storms, `<= 3%` category regression). `release_gate_gpu.py` auto-discovers the latest pinned `v*_release_gate_<gpu_tag>_*.json` from `--baseline-dir` (`$SEPPIA_BASELINE_DIR` / `/mnt/stash4t/seppia-bench-ledger`), prints `BEFORE -> AFTER | delta %`, and **fails closed** on `< 0.95` prefill/decode ratio OR missing baseline unless `--allow-no-baseline` is explicitly passed for bootstrapping a brand-new GPU.
  - **Push invariants down:** whenever a bug escapes, codify its cheapest repro as a `2–15s` lint, CPU, or synthetic L0 test rather than bloating Tier 2.

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache`:** Local (`/home/lurenss/.local/bin/ccache` 4.10.2, `CCACHE_DIR=/mnt/stash4t/ccache`) and RTX 3090 (`/media/zuppif/Cancro/inkling-lab/tools/bin/ccache` 4.10.2, `CCACHE_DIR=/media/zuppif/Cancro/ccache`) both enforce `hash_dir = false`, `compression = true`, and `sloppiness = pch_defines,time_macros,include_file_ctime,include_file_mtime,locale` in `ccache.conf`.
  - **Build inside the worktree (`<wt>/build/sm89` or `<wt>/build/sm86`, matching `CMakePresets.json`) — NEVER a sibling `../build-foo` directory.** Sibling build dirs encode the worktree folder name into `-I../wt-name/src` and yield `0%` cross-worktree cache hits; nested `<wt>/build/<preset>` yields ~`100%` direct hits across worktrees.
  - **Set `CCACHE_BASEDIR=/mnt/stash4t` locally (automatic in `sfumato-guard`) and `CCACHE_BASEDIR=<wt>` on 3090.**
  - **Never disable `ccache` globally (`-DCMAKE_CUDA_COMPILER_LAUNCHER=""`)** if a single TU fails — retry only that single `.cu` file directly. Always use `ccache >= 4.10` for CUDA (older `4.5.1` segfaults wrapping `nvcc`). Delete finished worktrees and build directories immediately after merge.
- **Narrow local targets + zero duplicate multi-arch rebuilds:** Build only `--preset sm86` (3090) or `--preset sm89` (4090) with the 1-2 touched library / L0 test targets (`--target test_kernels_*`) during iteration and `BIG_CHIEF_UNSLOP` passes — never re-link full `--target seppia` unless CLI/engine/model wiring changed or running final end-to-end verification. Compile multi-arch spill audits (`sm_86`/`sm_89`/`sm_120a`, `python3 scripts/check_spills.py <build-dir> --strict-hot`) on the fast local 32-core host rather than the 3090 CPU; `BIG_CHIEF_UNSLOP` only recompiles `.cu` files it actually edited. Reserve the 3090 box primarily for GPU execution (`~/.ssh/config` `Host 3090` has `ServerAliveInterval 30` / `ServerAliveCountMax 3`).
- **Physical host guard (`sfumato-guard`) & zero `/tmp` RAM waste:** Wrap every local build (`sfumato-guard build`) and heavy GPU/RAM run (`sfumato-guard gpu`) in `/home/lurenss/.local/bin/sfumato-guard` (separate `/tmp/sfumato_build.lock` + `/tmp/sfumato_gpu.lock` + atomic `/tmp/sfumato_admit.lock` with peer-aware `MemAvailable` admission, 14 GiB / 38 GiB cgroup cap, 0 swap, live host-RAM watchdog, `NVME_TMP=/mnt/stash4t/tmp`, automatic `CCACHE_BASEDIR` + C/C++/CUDA `ccache` launchers). Never place worktrees, build directories, or `--kv-disk` caches in `/tmp` (`tmpfs` = RAM); use NVMe (`/mnt/stash4t/seppia-wt/` locally; `/media/zuppif/Cancro/inkling-lab/` on 3090 serialized via `flock /tmp/seppia_3090_build.lock` and `flock /tmp/seppia_3090_gpu.lock`).
- **Targeted `compute-sanitizer` only:** Run `--tool racecheck` or `--tool synccheck` only on focused L0 kernel tests (`test_kernels_*`, `test_models_lora_fold`) — never full multi-block lifecycle tests. Use `--tool memcheck` for lifecycle tests.
- **Maintainer cloud volumes (RunPod 5090 & Modal PRO 6000):** Cloud runners (`pod_ctl.py` / `modal_seed_and_test.py`) automatically attach the persistent `seppia-bench-cache` volume (`/workspace/models` + `CCACHE_DIR=/workspace/ccache`) so checkpoints and `nvcc` builds persist across pods — never provision ephemeral cloud runs when the volume is available.

## How We Work

Full playbooks for every persona live in `docs/HOUSE/`. Follow the track that matches your task:

- **Every change:** Run `premerge_gate.py --mode lint` and `cpu-tests` (plus targeted L0 tests and `check_spills.py --strict-hot` if you touched `.cu`/`.cuh`).
- **Bugfix:** Follow `THE_ISSUE_SURGEON` — reproduce the failure first, fix the root cause (no band-aids), and prove it passes after (plus ASan, `5×` TSan, and `check_serve_identity.py` for model/server bugs).
- **Model or kernel optimization (target `95%` SOL / `95%` HBM — autonomous triggers, never wait to be asked):**
  - **Before coding:** Profile (`nsys`/`ncu`) and record (or reuse the latest saved `main`) baseline on the affected trait(s)/GPU(s) — add [`truetok`](https://github.com/chenwainuo/truetok) (`--tier core`) baseline for perf waves, quant/model PRs, and releases.
  - **Competitor-First Low-SOL Escalation:** Target **`95%` empirical HBM BW / `95%` SOL** on every hot decode/verify/prefill kernel (`>= 90%` HBM bar on memory-bound `M=1` decode). Whenever `nsys`/`ncu` shows **`< 75%` E2E HBM**, any hot kernel **`< 50%` SOL**, or any single kernel **`> 10%` of step time**, **STOP blind tuning** and automatically spawn **`GEMS_INDIANA_JONES` FIRST** (raid `basalt`, `perence`, `Sparkles`, `Strata`, `exllamav3`, `llama.cpp`, `vLLM`, `flashinfer` for that exact shape/kernel + booby traps) paired with **`ROOFLINE_WARLORD`** (Cold-L2 Graph `% SOL`, `ncu` stall audit, dual-CUDA `0` spills) before writing kernel code.
  - **Every `.cu`/`.cuh` edit:** Chain `FUCKING_BIG_DICK_BUILDER → ROOFLINE_WARLORD` (loop until `% SOL` / E2E target hit; `0` hot spills across CUDA `12.8` & `13.4`, L2 eviction audit).
  - **After coding:** Prove **faster speed + zero quality drop** (`validate --compare-logits`, `0` hot spills on CUDA `12.8` & `13.4`, `0 MiB` VRAM/RSS leak, plus `truetok --tier core` on perf waves / quant / model PRs / releases) per the **3-tier gate** above — never validate `sm_120`/`sm_120a` PDL or Tensor Core edits only on `sm_89`. Escalate from local GPUs first (`sm_86` RTX 3090 / `sm_89` RTX 4090) → cloud Blackwell (`sm_120` RTX 5090) → `sm_120a` 96 GB (RTX PRO 6000) for full-VRAM / multi-GPU perf waves and releases, testing the popular quants users actually run for each VRAM tier (for example, on 24 GB cards usually the most popular 4-bit GGUF/Unsloth quants; on 32–96 GB Blackwell usually official `FP8`/`MXFP4`/`NVFP4`).
- **Large feature, new model, or multi-file wave (`>= 250` LOC or `>= 5` files):**
  - **Before coding:** Use `GEMS_INDIANA_JONES` to audit competing engines and papers for proven ideas and dead-end booby traps → write a spec → pass all 4 `AUDITOR_*` personas (`>= 9.0/10`, `0` blockers). For any new model family, scaffold the directory first with `python3 scripts/new_model.py <family> --arch <dense|moe> [--drafter mtp|dflash2|dspark|none] [--vision] [--multi-phase-forward]`. When running multiple tracks in parallel, give each worker its own worktree with `0%` file overlap.
  - **Before merging (MANDATORY final gate):** Run `BIG_CHIEF_UNSLOP` (`>= 9.0/10`) **LAST on the final SHA** — strictly after all live GPU tests and integration fixes (`Build → Live GPU tests & fixes → FINAL BIG_CHIEF_UNSLOP → Open PR / CI → Merge`). Any commit pushed after `BIG_CHIEF_UNSLOP` invalidates sign-off and requires a re-audit.
  - **New model or production launch:** Run `THE_SEGFAULT_BUTCHER` live torture tests (concurrency, aborts, bad inputs, leaks) before shipping.
- **Every GPU-affecting PR:** Put the Tier-2 apples-to-apples **BEFORE → AFTER** numbers for every affected architecture trait (same model, quant, ctx, spec mode, `backing=ram|nvme_mmap`, GPU) at the top of the PR description — never merge blind. Add `truetok --tier core` (`0` drop) and `release_gate_gpu.py --append-ledger` on perf waves, quant/parser/model PRs, and Tier-3 releases (drop any perf tweak `< 1%` E2E).

### Wave Planning & Parallel Delegation

For multi-feature, multi-bug, or perf-wave requests, organize work into **Waves** before spawning workers:

- **One Wave = One PR & One Cohesive Goal (`Wave A`, `Wave B`, `Wave C`, ...):** Group work by one clear goal (`1` feature, `1` new model family, `1` bugfix cluster, or `1` perf wave — keep release bugfixes separate from unrelated features, and never use sub-letter soup like `Wave 1A` / `M3` / `T4`). **Wave Scope Cap:** keep every Wave PR to **`<= 6` atomic subtasks** and **`<= 800` non-test `src/` insertions** (excluding brand-new model family scaffolds); split larger perf or cleanup initiatives into stacked sequential Waves (which may still share one short cloud pod A/B session) so every PR stays reviewable and bisectable.
- **1 Master Schedule + 1 Spec Per Wave:** Every multi-wave initiative maintains **1 Master Schedule file** (concise DAG + status) plus **1 dedicated spec file per Wave** (audited by the 4 House Auditors before coding).
- **Merge Green Waves ASAP:** Merge each small Wave PR **ASAP** as soon as its 13/13 CI checks are green (never hold completed small PRs in a giant batch).
- **Scoped Atomic Tasks (`A1`, `A2`, ...):** Break each Wave into small, bisectable commits (`1` bugfix, `1` optimization, or `1` clean phase). Commit local/CPU/4090 tasks **only after** their fast gate passes; for cloud-only tasks (e.g., `sm_120` 5090), commit locally after `0`-spill compile, then A/B each inside **one** short pod session and drop losers via `rebase -i` before pushing. **Per-Subtask Proof Law:** every subtask adding a fast path MUST prove its code actually fired (granular `(Path × Format)` `pick_*_path()` reachability `hit_count > 0` in CPU dispatch tests + `scripts/check_dead_kernels.py` prod reachability + exact kernel symbol in `nsys` `cuda_gpu_kern_sum`) and delivered real gain (`>= 1%` E2E or needed structurally) — never hide a dead or negative subtask behind other wins in the same Wave.
- **Disjoint Concurrent Waves:** Run Waves concurrently (one NVMe worktree per Wave, stepped through the House Persona relay) only when edited files are disjoint (carve-out: non-adjacent append-only lines in `CMakeLists.txt` / `registry.cpp` / test lists) **and** no Wave consumes headers/APIs modified by another concurrent Wave. If Wave `D` depends on Wave `B`, either pre-run `D`'s standalone-buildable disjoint tasks (`D1`, `D2`, ...) unmerged in `wt-D` and rebase after `B` merges, or defer `D` to `NEXT` when its disjoint prefix is trivial (`< 20` LOC).
- **Fast Per-Task Gate, One Final Verification:** Gate each task (`A1`, `A2`, ...) with a `30–90s` targeted build + test/A/B on the cheapest machine that exercises it (CPU or local 4090/3090 first). Run the full multi-GPU sweep + `truetok` + `BIG_CHIEF_UNSLOP` **once** on the final stacked Wave SHA.
- **How to Present the Plan:** Show (1) a short **ASCII concurrency diagram (`NOW` vs `NEXT`)** and (2) **one scannable 2-column table** (`ID` (`Wave A`, `Wave B`, ...) | `Goal & Scoped Tasks`, with a bold 1-line Wave header `[Goal · NOW/NEXT · Final Gate]` followed by 1 crisp line per task `[ID: action · paths · fast gate]` — no walls of text).

## Pre-Code and Test Discipline

- Inspect actual current code paths, default values, metadata, and callers before editing rather than trusting prior summaries.
- Register-audit every touched CUDA kernel at full production shapes with `cuobjdump` and `ptxas` (`scripts/check_spills.py --strict-hot`) for `0` spills and `0` SASS `STL`/`LDL` across CUDA `12.8` and `13.4`.
- Keep all code portable across Linux GCC `-Wall -Wextra -Werror`, Windows MSVC `/W4`, and CUDA 12.8+ with no nested generic-lambda `constexpr` captures.
- Every benchmark or comparison MUST be strictly apples-to-apples on identical task, inputs, context length, quantization mode, and measured hardware.
