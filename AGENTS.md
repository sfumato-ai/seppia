# `seppia` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `src/`, `include/`, or `tests/`, follow the core engineering guides plus [DESIGN.md](DESIGN.md):
- [docs/CODING_STYLE.md](docs/CODING_STYLE.md): single source of truth for C++20/CUDA architecture, Code Judo, layer boundaries, `nn::Ctx` single-source scratch sizing, Rewrite Never Wrap, RAII GPU resources, Windows MSVC `/W4` + CUDA 12.8 rules, and zero prose comments.
- [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md): runtime `[seppia:perf]` telemetry, static `perf_lint.py` CI rules, `nsys`, `ncu`, `check_spills.py`, `check_cuda_sanitizers.py`, and `profile_mem.py`.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): layer architecture, adding a new LLM family under `src/models/<family>/`, and `CMakePresets.json` build/test/spill commands.
- [docs/MODULES.md](docs/MODULES.md) & [docs/CLI.md](docs/CLI.md): module map, public seams, test inventory, and complete CLI flag reference.

## House Personas (Mandatory for ALL Dev Work — Never Generic `self`)

- **MANDATORY for ALL dev/engineering work** (coding, specs, kernel tuning, bugfixes, audits, PR reviews): define each typed House Persona via `define_subagent` with its exact `docs/HOUSE/<NAME>.md` as `SystemPrompt` — **NEVER use generic `self` for dev work and NEVER ad-hoc edit production code directly from the coordinator.** Non-dev chores (read-only `research`, cold checks, simple git/PR housekeeping) may use non-House helper agents.
- **Feature / New Model / Perf Wave relay:** `GEMS_INDIANA_JONES → 4× AUDITOR_* (parallel, >= 9.0/10, 0 blockers) → FUCKING_BIG_DICK_BUILDER → ROOFLINE_WARLORD (every .cu/.cuh; loop until target SOL/E2E hit) → THE_SEGFAULT_BUTCHER (new models, production launches, or adversarial hunts) → BIG_CHIEF_UNSLOP (LAST on final SHA)`.
- **Bugfix relay:** `THE_ISSUE_SURGEON → [4× AUDITOR_* if >= 100 LOC / arch / shared-contract / multi-file; small isolated < 100 LOC Class B skips Auditors] → FUCKING_BIG_DICK_BUILDER (+ ROOFLINE_WARLORD if .cu/.cuh) → BIG_CHIEF_UNSLOP (LAST on final SHA when triggered)`.

| Agent | Trigger Automatically When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA first-try implementation standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit (`>= 250` lines, `>= 5` files, or arch/API change) — **mandatory LAST on final SHA**. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | PR gatekeeper, external PR reviews, fail-closed path router, and scorer (`0–10`). |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` edit or kernel `< 95%` SOL/HBM: Cold-L2 Graph `% SOL`, `ncu` stall audit, dual-CUDA `0` hot spills, L2 eviction audit. |
| **[GEMS_INDIANA_JONES](docs/HOUSE/GEMS_INDIANA_JONES.md)** | **FIRST** before any Wave/Perf spec OR whenever profiling shows `< 75%` E2E HBM / `< 50%` kernel SOL / `> 10%` step-time cliff: read-only raid (`basalt`, `perence`, `Sparkles`, `Strata`, `exllamav3`, `llama.cpp`, `vLLM`, `flashinfer`, arXiv) + Booby-Trap map. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Class A/B/C/D Anti-Band-Aid fixes. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`ncu`/`compute-sanitizer`, OOM/race/leak audits, and new-model / production-launch torture. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with the other 3 Auditors before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, public seams, Windows/arch portability. |
| **[AUDITOR_TEST_RIGOR](docs/HOUSE/AUDITOR_TEST_RIGOR.md)** | Real production tests, `cpu-tsan`/`cpu-asan`, `check_cuda_sanitizers.py`, unhappy paths & caps. |

## Development, Verification & Release Workflow (SSOT)

This section is the **single source of truth** for PR scoping, inner-loop speed, PR merge gates, cloud/`truetok` triggers, and release verification across all docs and House personas.

### 1. PR Clustering & Scope (Hard Anti-Mega-Branch Law)

- **One PR = One Cohesive Goal / Trait / Subsystem (`Wave A`, `Wave B`, ...):** Group work by one clear goal (`1` feature, `1` new model family, `1` bugfix cluster, or `1` perf wave; keep release bugfixes separate from unrelated features, and never use sub-letter soup like `Wave 1A` / `M3` / `T4`).
- **Cohesive Logical Scope (No Arbitrary LOC Cap, No Mega-Branches):** Keep every PR scoped to one cohesive logical feature, bugfix, or subsystem — focused and reviewable, never stacking unrelated waves into a mega-branch, and never artificially splitting a single cohesive feature or `-LOC` deletion just to hit an arbitrary LOC or subtask number. Split genuinely separate waves into sequential PRs (separate perf PRs may share one short cloud pod A/B session, but each Wave merges as its own focused PR).
- **NEVER Stack Mega-Branches — Merge Green PRs ASAP:** Never stack multiple Waves onto one mega-branch before merging. Merge each small PR **ASAP** once its Tier-2 gate and CI checks are green; overlap CI wait by starting the next disjoint Wave in its own NVMe worktree while `main` stays green.
- **1 Master Schedule + 1 Spec Per Wave:** Multi-wave initiatives maintain **1 Master Schedule** (concise DAG + status) plus **1 dedicated spec per Wave** audited by all 4 `AUDITOR_*` personas (`>= 9.0/10`, `0` blockers) before coding.
- **Scoped Atomic Subtasks (`A1`, `A2`, ...) & Per-Subtask Proof Law:** Commit local/CPU/GPU subtasks only after their Tier-1 gate passes. For cloud-only target-arch subtasks (`sm_120`/`sm_120a`), commit locally after `0`-spill compile, A/B each inside **one** short pod session, and drop losers (`< 1%` E2E or negative) via `rebase -i` before pushing. Every subtask adding a fast path MUST prove its code fired (granular `(Path × Format)` `pick_*_path()` `hit_count > 0` in CPU dispatch tests + `scripts/check_dead_kernels.py` prod reachability + exact kernel symbol in `nsys` `cuda_gpu_kern_sum`) and delivered real gain (`>= 1%` E2E or structural necessity) — never hide a dead or negative subtask behind other wins.
- **Disjoint Concurrent Waves:** Run Waves concurrently (1 NVMe worktree per Wave, stepped through the House Persona relay) only when edited files are disjoint (carve-out: non-adjacent append-only lines in `CMakeLists.txt` / `registry.cpp` / test lists) **and** no Wave consumes headers/APIs modified by another concurrent Wave. If Wave `D` depends on Wave `B`, pre-run `D`'s standalone-buildable disjoint prefix unmerged in `wt-D` and rebase after `B` merges, or defer `D` to `NEXT` when its disjoint prefix is `< 20` LOC.
- **How to Present a Multi-Wave Plan:** Show (1) a short **ASCII concurrency diagram (`NOW` vs `NEXT`)** and (2) **one scannable 2-column table** (`ID` | `Goal & Scoped Tasks`: bold 1-line Wave header `[Goal · NOW/NEXT · Final Gate]` + 1 crisp line per subtask `[ID: action · paths · fast gate]`).

### 2. Three-Tier Verification & Release Matrix

- **Tier 1 — Fast 1-Case Inner Loop (`<= 90s`, during coding & bugfixes):**
  - Run ONLY: `python3 scripts/premerge_gate.py --mode lint` (`~20s`) + narrow `ccache` build (`--preset <local_arch>`, 1–2 touched library/L0 targets) + affected CPU/L0 tests (`1–5s` each) + offline multi-arch `python3 scripts/check_spills.py <build_dir> --strict-hot` (`.cu`/`.cuh` only) + a **single failing case repro** (`python3 scripts/release_gate_gpu.py --bin <bin> --manifest <manifest> --cases <ONE_CASE>` or ~45s `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt`) when debugging bugs or failing release-gate cases.
  - **HARD BAN in active fix loops:** **NEVER** run 24-case `--tier release` sweeps or full multi-tool `compute-sanitizer` sweeps while individual cases still fail. Zero cloud runs in inner loops (except one short pod A/B session for cloud-only target-arch kernels after local `0`-spill compile).
  - **Multi-failure debugging discipline:** When multiple release-gate cases fail (e.g., `A2`, `C2`, `C3`), reproduce and fix them **one failing case at a time** (or per shared root cause) via `--cases <ONE_CASE>`, adding a permanent regression test for each, until every failing case passes individually BEFORE running any full local sweep.
- **Tier 2 — Defensive PR Merge Gate (`<= 5–8 min` local — NO blind merges, NO "merge now, profile at release"):**
  - Run `python3 scripts/premerge_gate.py --build build-cpu --mode cpu` (`lint` + 0-skip `ctest -L cpu` + `5×` `-L mt`; add `cpu-asan` / `cpu-tsan` on parser, HTTP, C++20 SDK, RAII, memory, or concurrency edits) + `profile_mem.py --repeat 2 --max-vram-leak-mb 0` on memory/loader/tier edits.
  - **`.cu`/`.cuh` PRs:** Run dual-CUDA (`12.8` & `13.4`) `check_spills.py <build_dir> --strict-hot`, **local primary GPU** targeted `-L l0` + `check_cuda_sanitizers.py --filter <regex>` + 1 real-weight checkpoint per affected trait **AND fast targeted secondary local arch GPU** (`sm_86`) `-L l0` + 1-case smoke (`~2 min`, NOT 24 cases!).
  - **Non-kernel PRs:** Local primary GPU (`--tier quick` for engine/planner/VMM/tier/warmup/serve) or CPU-only; zero secondary-arch GPU runs, zero cloud runs.
  - **Trait-routed real-weight BEFORE → AFTER check** (`check_serve_identity.py --concurrency 4 --long-prompt` + `seppia validate --compare-logits` + `check_nsys_budget.py --strict` across short, **deep-ctx `>= 32K`**, and `C=4`/`wide_suffix`, requiring `0` forbidden fallbacks, `live_graph_inst_count == 0`, and `< 1%` regression vs saved `main` baseline; put the apples-to-apples BEFORE → AFTER table at the top of the PR description):
    - *Single-family edit (`src/models/<family>/` only):* verify **that family only**.
    - *Shared kernel/nn/common/lora edit:* verify **1 representative checkpoint per affected architecture trait** (e.g., dense, MoE, hybrid, drafter — never `O(N)` all families on routine PRs, and never single-trait sign-off on multi-trait code) + `ROOFLINE_WARLORD` on every `.cu`/`.cuh`.
    - *Engine/planner/VMM/tier/warmup/serve edit:* run `scripts/release_gate_gpu.py --tier quick` (`~3–5 min`, incl. tight-24GiB `M5`/`M6` shrink→regrow) AND verify high-VRAM (`>= 80 GiB`) parity in `MemoryPlan`/warmup tests so 24 GiB pessimism never leaks to 32–96 GiB GPUs.
  - **Cloud Target-Arch (`sm_120`/`sm_120a`) Trigger:** Run ONLY when touching `sm_120*`, PTX/PDL/TMA/MMA, Blackwell quant (`FP8`/`MXFP4`/`NVFP4`), shared split-K / CTA-occupancy / dispatch caps, or a perf wave — targeted L0 + affected trait only (`~5 min`, batching 2–3 target-arch PRs into one short pod session when possible; never full 24-case release sweeps on routine PRs). Test popular quants per VRAM tier (24 GB: popular 4-bit GGUF/Unsloth; 32–96 GB Blackwell: official `FP8`/`MXFP4`/`NVFP4`).
  - **`truetok --tier core` (`0` quality drop) Trigger:** REQUIRED on **perf waves**, **quant / parser / model PRs**, and **Tier-3 releases** (plus `release_gate_gpu.py --append-ledger <PATH>` on those; drop any single perf tweak `< 1%` E2E).
  - **Mandatory `BIG_CHIEF_UNSLOP` LAST on Final SHA:** When triggered (`>= 250` changed lines, `>= 5` touched source files, or arch/API change), run `BIG_CHIEF_UNSLOP` (`APPROVE`, `>= 9.0/10`, `0` `BUG`/`CUT` blockers) **STRICTLY LAST on the final SHA** after all builds, live GPU tests, `ROOFLINE_WARLORD`, and integration fixes (`Build → Live GPU tests & fixes → FINAL BIG_CHIEF_UNSLOP → Open/Undraft PR / CI → Merge`; on external PRs, final read-only maintainer GPU verification runs on the audited final SHA without adding commits). **Any commit pushed after `BIG_CHIEF_UNSLOP` invalidates sign-off and requires a re-audit.**
- **Tier 3 — One Parallel Multi-Arch Release Gate (Strictly Before Tagging Any Release):**
  - **`NEVER run release_gate_gpu.py in GitHub Actions CI`** (GitHub Actions runs CPU/lint only via `.github/workflows/ci.yml`; Tier-2/Tier-3 GPU gates run strictly on local workstations and cloud target-arch volumes). **NEVER** launch cloud or secondary-GPU release sweeps on an ungreen branch.
  - **Exact Release Sequence:**
    1. Fix every failing case using Tier-1 1-case inner loops (`--cases <ONE_CASE>`) + permanent regression tests + `premerge_gate.py --build build-cpu --mode cpu` (+ spills / targeted sanitizers if CUDA touched).
    2. Run `--tier release --with-nsys --with-truetok --require-truetok` on the **local primary GPU** until it is **100% green**.
    3. If release-branch fixes triggered `BIG_CHIEF_UNSLOP`, run `BIG_CHIEF_UNSLOP` **LAST on the final release SHA** (if it modifies code, re-verify the local primary GPU green on the new SHA before proceeding).
    4. Once the local primary GPU is 100% green on the final release SHA, fire **all target architectures in 1 parallel shot** (`sm_86`, `sm_89` [or reuse the exact-SHA local receipt if untouched], `sm_120`, `sm_120a`):
       ```bash
       python3 scripts/release_gate_gpu.py --bin <bin> --manifest <manifest> --tier release --with-nsys --with-truetok --require-truetok
       ```
       `release_gate_gpu.py` auto-discovers the latest pinned `v*_release_gate_<gpu_tag>_*.json` from `--baseline-dir` (`$SEPPIA_BASELINE_DIR`), prints `BEFORE -> AFTER | delta %`, and **fails closed** on `< 0.99` prefill/decode/verify/HWM ratio, any `truetok` drop/unavailability, `> 1%` nsys category regression, forbidden fallbacks, live graph storms, or missing baseline (unless `--allow-no-baseline` is explicitly passed solely to bootstrap a brand-new GPU).
- **Push Invariants Down:** Whenever a bug escapes, codify its cheapest repro as a `2–15s` lint, CPU, or synthetic L0 test rather than bloating Tier 2.

### 3. Track-Specific Rules

- **Bugfix (`THE_ISSUE_SURGEON`):** Reproduce FIRST on real hardware (Iron Repro Law) via a Tier-1 1-case loop → classify Class A/B/C/D (`>= 100` LOC / arch / shared-contract / multi-file runs `4× AUDITOR_*`; small `< 100` LOC isolated Class B skips Auditors) → fix root cause + permanent zero-skip regression test → pass Tier-2 proofs (`cpu-asan`, `5×` `cpu-tsan`, `check_serve_identity.py` for model/server bugs) → `BIG_CHIEF_UNSLOP` LAST if triggered.
- **Model or Kernel Optimization (Roofline Targets & Autonomous Triggers):**
  - Profile (`nsys`/`ncu`) and record/reuse `main` baseline + `truetok --tier core` baseline before coding.
  - **Roofline Tiers & Competitor-First Escalation:** Target **`90–95%` Cold-L2 isolated kernel HBM/TC SOL** (stop micro-chasing a kernel once `ncu` proves its bottleneck pipe is `>= 93%`) and **`>= 80%` E2E decode effective HBM SOL**. Whenever `nsys`/`ncu` shows **`< 75%` E2E HBM**, any hot kernel **`< 50%` SOL**, or any single kernel **`> 10%` of step time**, **STOP blind tuning** and spawn **`GEMS_INDIANA_JONES` FIRST** paired with **`ROOFLINE_WARLORD`** before writing kernel code.
  - Chain `FUCKING_BIG_DICK_BUILDER → ROOFLINE_WARLORD` on every `.cu`/`.cuh` edit (loop until target SOL/E2E hit; drop any single tweak `< 1%` E2E; `0` hot spills across CUDA `12.8` & `13.4`; L2 eviction audit; never validate `sm_120`/`sm_120a` PDL/MMA only on `sm_89`).
- **New Model Family / Production Launch:** Scaffold first with `python3 scripts/new_model.py <family> --arch <dense|moe> [--drafter mtp|dflash2|dspark|none] [--vision] [--multi-phase-forward]` (register once in `CMakeLists.txt` `SEPPIA_RUNTIME_FAMILIES`), pass `4× AUDITOR_*`, run `THE_SEGFAULT_BUTCHER` live torture (concurrency, aborts, bad inputs, leaks), and pass `BIG_CHIEF_UNSLOP` LAST on the final SHA.

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache`:** Use `ccache >= 4.10` for CUDA (older `4.5.1` segfaults wrapping `nvcc`) with `hash_dir = false`, `compression = true`, and `sloppiness = pch_defines,time_macros,include_file_ctime,include_file_mtime,locale`.
  - **Build inside the worktree (`<wt>/build/<preset>`, matching `CMakePresets.json`) — NEVER a sibling `../build-foo` directory.** Sibling build dirs encode the worktree folder name into `-I../wt-name/src` and yield `0%` cross-worktree cache hits; nested `<wt>/build/<preset>` with `CCACHE_BASEDIR` yields ~`100%` direct hits across worktrees.
  - **Never disable `ccache` globally (`-DCMAKE_CUDA_COMPILER_LAUNCHER=""`)** if a single TU fails — retry only that single `.cu` file directly. Delete finished worktrees and build directories immediately after merge.
- **Narrow local targets + zero duplicate multi-arch rebuilds:** Build only the local single-arch preset (`--preset sm89`/`sm86`/`sm120`) with the 1–2 touched library / L0 test targets (`--target test_kernels_*`) during iteration and `BIG_CHIEF_UNSLOP` passes — never re-link full `--target seppia` unless CLI/engine/model wiring changed or running final end-to-end verification. Compile multi-arch spill audits (`--preset dev`, `python3 scripts/check_spills.py build/dev --strict-hot`) on the fastest local CPU host; `BIG_CHIEF_UNSLOP` only recompiles `.cu` files it actually edited.
- **NVMe scratch & zero `/tmp` RAM waste:** Never place worktrees, build directories, profiler traces, or `--kv-disk` caches in RAM-backed `/tmp` (`tmpfs`); place them on local NVMe and serialize concurrent builds/GPU runs on shared hosts. On cloud target-arch runners (`pod_ctl.py` / `modal_seed_and_test.py`), always attach persistent model + `ccache` volumes rather than provisioning ephemeral cold runs.

## Verification Tools & Static/Profiler Gates

| Layer / Gate | Exact Command | What It Guards & Scope |
| :--- | :--- | :--- |
| **Single-command pre-merge gate** | `python3 scripts/premerge_gate.py --build <build_dir> --mode <lint\|cpu\|gpu\|auto>` | SSOT gate (`lint` ~20s: `style_scan --strict`, `perf_lint --strict`, `scripts/test_*.py`, `gate_contract.py --check-version` parity also enforced by `.github/workflows/release.yml` `preflight`; `cpu`: `lint` + 0-skip `-L cpu` + `5×` `-L mt`; `gpu`: `cpu` + spills + `-L l0` + CUDA sanitizers). |
| **CPU unit & serve tests** | `cmake --workflow --preset cpu-tests` | Zero-GPU host suite in `build-cpu/` (parsers, registry, tokenizer, HTTP/SSE, scheduler, C++20 SDK). |
| **Host ASan + LSan + UBSan** | `cmake --workflow --preset cpu-asan` | Memory/UB/leak gate (`scripts/lsan.supp`). Run on parser, HTTP, C++20 SDK, RAII, or memory edits. |
| **Host ThreadSanitizer (`5×`)** | `cmake --workflow --preset cpu-tsan` + `python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5` | Data-race & lock-order gate across server, scheduler, and concurrency suites. |
| **SASS register spills** | `python3 scripts/check_spills.py build/dev --strict-hot` | Enforces `0` hot spills (`STACK:0 LOCAL:0 0 STL/LDL`) across `sm_86`/`sm_89`/`sm_120`/`sm_120a`. |
| **Refactor parity guard** | `python3 scripts/check_refactor_parity.py snapshot --repo . --build <build_dir> --out <before>.json` + `compare --before <before>.json --after <after>.json [--rename-map old=new]` | 5-way mechanical conservation gate for multi-file refactors/splits: critical compile/SIMD flags, CUDA kernels & spills, CTest targets, source markers (`perf::state().note`, NVTX, model registration), and exported `seppia::` symbols. |
| **CUDA sanitizers (GPU)** | `python3 scripts/check_cuda_sanitizers.py --build <build_dir>` (`--filter <regex>`) | Auto-discovers `-L l0` GPU tests via CTest JSON (tiered: `sanitizer_kernel` = `memcheck+synccheck+racecheck+initcheck`, `sanitizer_lifecycle` = `memcheck+initcheck`; sets scoped `SEPPIA_SANITIZER_FAST=1` only on non-`--full` `racecheck`/`initcheck`). Use `--filter` in Tier 1/2. |
| **VRAM / RSS leak gate** | `python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- ./build/<preset>/seppia bench ...` | Enforces `0 MiB` VRAM/RSS/FD leak across repeated runs. |
| **Nsight Systems / Compute** | `./scripts/profile_nsys.sh -o <nvme_tmp>/seppia_profile -- ...` / `./scripts/profile_ncu.sh -o <nvme_tmp>/seppia_ncu -k "<rx>" -- ...` | CUDA Graph replay sanity, idle-gap audit, and Tensor Core / stall-bound roofline profiling. |
| **nsys SQLite budget gate** | `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite [--expect-pruned-head] --baseline <base>.json --max-regress-pct 1.0 --strict` | Fails on live `cudaGraphInstantiate*`, `cudaDeviceSynchronize`, eager storms, forbidden decode fallback kernels, or `> 1%` per-category `ms/rnd` regressions. |
| **Serve greedy & batch identity** | `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt` | ~45s live-server gate: repeat determinism, `Solo == C=4` batch identity, `Solo-after-C=4` lifecycle, `~1,500`-tok long prefill, and `--save-ref`/`--compare-ref` parity. |
| **Tiered GPU release gate** | `python3 scripts/release_gate_gpu.py --bin <bin> --manifest <manifest> --tier <quick\|pr\|release> [--cases <ID>] [--with-nsys --with-truetok --require-truetok]` | Tier-1 1-case repro (`--cases <ONE_CASE>`), Tier-2 engine/serve quick gate (`--tier quick`, `<= 5 min`), and Tier-3 pre-release gate (`--tier release`, all shipped families, incl. `seppia plan --json`-driven multi-`C` serve torture). |

- **Static lint, telemetry & profiler red flags:** Run `python3 scripts/premerge_gate.py --mode lint` (`style_scan.py --strict` + `perf_lint.py --strict`); never add silent fast-path fallbacks without `perf::state().note(...)`. Full rule catalog, `[seppia:perf]` fields, and `nsys`/`ncu` red flags live in **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** (§1–4).
- **Architecture, canonical layout & portability:** Layer DAG, ONE `src/cuda/` + ONE pure-CPU `src/mem/`, zero hard LOC caps, canonical `src/models/<family>/` layout (`SEPPIA_RUNTIME_FAMILIES` in `CMakeLists.txt`, zero `GLOB` on `weights/`/`nn/`/`lora/`/`spec/`/`vision/`/`models/`), Linux GCC `-Wall -Wextra -Werror` / Windows MSVC `/W4` / CUDA `12.8`+ portability, and strictly apples-to-apples benchmark discipline live in **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** (§1–8) and **[docs/MODULES.md](docs/MODULES.md)**. Inspect actual live code before editing rather than trusting prior summaries.

## Maintainer Environment

If you are working as an agent for lead developer Francesco:
- **Local GPUs:** RTX 4090 (`sm_89`, primary) and RTX 3090 (`sm_86`, SSH `Host 3090` with `ServerAliveInterval 30` — reserve `Host 3090` primarily for GPU runs, compile multi-arch spills locally).
- **Cloud target GPUs:** RunPod RTX 5090 (`sm_120`, `pod_ctl.py`) and Modal RTX PRO 6000 (`sm_120a`, `modal_seed_and_test.py`) with the persistent `seppia-bench-cache` volume (`/workspace/models` + `CCACHE_DIR=/workspace/ccache`).
- **Paths & guards:** Local NVMe worktrees under `/mnt/stash4t/seppia-wt/`, `ccache` 4.10.2 at `/home/lurenss/.local/bin/ccache` (`CCACHE_DIR=/mnt/stash4t/ccache`, `CCACHE_BASEDIR=/mnt/stash4t`), scratch `/mnt/stash4t/tmp`, ledger `/mnt/stash4t/seppia-bench-ledger`, wrapped in `/home/lurenss/.local/bin/sfumato-guard build|gpu`; on `Host 3090`, use `/media/zuppif/Cancro/inkling-lab/` (`CCACHE_DIR=/media/zuppif/Cancro/ccache`, `CCACHE_BASEDIR=<wt>`) serialized via `flock /tmp/seppia_3090_{build,gpu}.lock`.
