# Seppia C++20 / CUDA Coding Style

**Single source of truth** for all code, architecture, and review standards across `seppia` (`core/`, `mem/`, `cuda/`, `weights/`, `kernels/`, `lora/`, `moe/`, `nn/`, `spec/`, `vision/`, `models/`, `tier/`, `text/`, `engine/`, `serve/`, `cli/`). Every human contributor and House agent audits against this document first.

Distilled from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls).

---

## 1. Structural Design Principles (From-Zero C++/Rust, Zero Slop)

Do not accept messy code merely because it works, and **never protect legacy code, legacy layouts, or legacy abstractions**. When designing or auditing a spec or subsystem, if redesigning the underlying logic, structs, or file footprint from zero produces a cleaner result, **rewrite from zero** instead of patching around old structure.

### 1.1 How Agents Fuck It Up vs. How To Unfuck It (Mandatory Examples)

Every builder and auditor MUST catch and reject these seven recurring slop patterns on sight:

#### Pattern 1 — Callback Bags & Manual `void* self` C-Vtables (INSTANT BLOCK)
**How it gets fucked up:** Putting 5–26 `std::function` fields (`ElasticStepHostOps`, `ReclaimHostOps`, `LoopHostOps`, `AdminDeps`) or a manual C-vtable (`struct Target { void* self; R (*fn)(void*, ...); }`, `struct MtpOps`) into a struct just to share a loop or run a CPU mock test. It turns 100 lines of direct code into 500 lines of nested lambdas and unreadable indirection.

```cpp
// BAD — 15 std::functions or 26 void* self function pointers (Java-in-C slop)
struct ElasticStepHostOps {
    std::function<gpu::Snapshot()> refresh_budget;
    std::function<void()> before_remap;
    std::function<void()> trim_pools;
    std::function<void()> reclaim_caches;
    std::function<void(std::span<const cuda::VmmTarget>)> transfer_vmm;
    // ... 10 more lambdas wired at every call site ...
};

struct Target {
    void* self = nullptr;
    VerifyCaps (*verify_caps)(void* self, ...) noexcept = nullptr;
    VerifyStepOutcome (*verify_step)(void* self, ...) = nullptr;
    void (*commit_or_rollback)(void* self, ...) = nullptr;
    // ... 23 more void* trampolines copied across 6 model families ...
};
```

**How to unfuck it from zero:**
- **For stateful decision/retry loops (memory, VMM, reclaim, scheduling):** Use a **Sans-I/O pure-data stepper** (`obs -> cmd`). Pure CPU logic returns a small `enum`/`struct` command; the caller runs a plain 15-line `switch` that executes real CUDA/I/O directly. Zero `std::function`s, 100% CPU-fuzzable!
- **For cold control-plane seams (admin, model verify, MTP drafter):** Pass concrete struct references directly, OR use ONE tiny plain C++ `virtual` interface with 3–5 coarse methods (never `void* self`, never 26 micro-hooks).

```cpp
// GOOD (Sans-I/O stepper) — zero std::function, zero mocks, 100% CPU-testable
enum class ElasticCmdKind : uint8_t { done, trim_pools, reclaim_caches, transfer_vmm, fail_oom };
struct ElasticCmd {
    ElasticCmdKind kind = ElasticCmdKind::done;
    std::vector<cuda::VmmTarget> targets;
};
struct ElasticStepper {
    ElasticCmd advance(const mem::VramSnapshot& obs);  // pure CPU, zero callbacks
};

// Caller executes real CUDA directly in a boring 15-line switch:
for (ElasticStepper s(req);;) {
    ElasticCmd cmd = s.advance(cuda::snapshot_vram(device));
    switch (cmd.kind) {
        case ElasticCmdKind::done:           return ok();
        case ElasticCmdKind::trim_pools:     heap.trim(); break;
        case ElasticCmdKind::reclaim_caches: reclaim(kv, moe); break;
        case ElasticCmdKind::transfer_vmm:   cuda::vmm_transfer(cmd.targets); break;
        case ElasticCmdKind::fail_oom:       return oom();
    }
}

// GOOD (cold model seam) — 4 coarse methods on a real interface, zero void* self
struct VerifyModel {
    virtual ~VerifyModel() = default;
    virtual VerifyCaps caps(const Sampling&, const draft::Drafter&) const noexcept = 0;
    virtual VerifyStepOutcome verify_step(const VerifyStepRequest&, draft::Drafter&) = 0;
    virtual void commit_or_rollback(const StateCommit&) = 0;
    virtual PrefillResult prefill_forced(const PrefillRequest&, draft::Drafter*) = 0;
};
```

#### Pattern 2 — `*_host` / `*_core` / `*_cuda` Fake CPU Twins (EXPLICITLY BANNED)
**How it gets fucked up:** When a module touches CUDA and we want `cpu-tests` to compile and run without CUDA, agents mechanically split one file into two fake twins — `foo.{h,cpp}` (CUDA) and `foo_host.{h,cpp}` (CPU-only, or `*_core.*` / `*_cuda.*` / `*/host.cpp`) — and then invent a 5–15-lambda `*Ops` callback bag so the `_host` twin can "call back" into the CUDA twin. That doubles file count, creates fake `*_host` CMake targets, and manufactures callback slop.

```cpp
// BAD — fake _host twin + callback bag just so cpu-tests can link without CUDA
// kv_resident_host.{h,cpp} (linked by cpu-tests)
struct KvResidentSlabOps {
    std::function<void*(std::size_t)> alloc_mapped;
    std::function<void(void*)> free_mapped;
    std::function<bool(std::size_t)> reserve_pin;
    std::function<void(void**)> publish_addrs;
    std::function<void()> rollback;
};
bool grow_kv_resident_host(KvState& s, int target_pages, const KvResidentSlabOps& ops);
// kv_resident.cpp (CUDA) wraps 5 real CUDA calls in 5 lambdas and calls grow_kv_resident_host(...)
```

**How to unfuck it from zero (NO `_host` twins, NO callbacks):**
1. Put pure math, planning, or state transitions in a **normal domain-named C++ file** (`input -> Plan` or `obs -> Cmd`) with **zero `<cuda_runtime.h>` and zero callbacks**. `cpu-tests` links and tests that normal file directly (via clean pure-CPU CMake library targets such as `seppia_models_common_host` or `seppia_spec_cpu`).
2. The GPU file (in `src/cuda/` or the domain's execution file) **calls the pure function directly** and runs real CUDA on the returned plan/command. No `*_host` / `*_core` / `*_cuda` source filenames (`foo_host.cpp`) and no callback bags.
3. All ML-free hardware primitives live in **ONE Layer-1 `src/cuda/`** (future ROCm/Metal = ONE sibling `src/rocm/` or `src/metal/`). Name each pair by its **domain role** (`kv_mirror` + `kv_resident`, `elastic_plan` + `elastic`, `dma_wave` + `dma`), or keep both in one clean file when `cpu-tests` only needs the header (`reclaim.{h,cpp}`).

```cpp
// GOOD — normal domain file (kv_mirror.{h,cpp}): 100% pure C++, zero CUDA, zero callbacks
struct KvSlabPlan { int new_slabs = 0; std::size_t slab_bytes = 0; std::size_t total_pin_bytes = 0; };
struct KvMirror {
    KvSlabPlan begin_grow(int target_pages, std::size_t max_pin_bytes); // mutex-guarded pure state
    void commit_grow(int added_slabs);
    void abort_grow();
};

// GOOD — GPU file (kv_resident.cpp): calls KvMirror directly, executes real RAII CUDA
void KvResident::grow(int target_pages, std::size_t max_pin_bytes) {
    KvSlabPlan plan = mirror_.begin_grow(target_pages, max_pin_bytes);
    try {
        for (int i = 0; i < plan.new_slabs; ++i) slabs_.emplace_back(cuda::MappedHost(plan.slab_bytes));
        mirror_.commit_grow(plan.new_slabs);
    } catch (...) {
        mirror_.abort_grow();
        throw;
    }
}
// cpu-tests tests KvMirror::begin_grow/commit_grow/abort_grow directly — 0 CUDA, 0 mocks, 0 _host files!
```

#### Pattern 3 — Bool Soup & Parallel Dispatch Ladders (INSTANT BLOCK)
**How it gets fucked up:** Passing 9 parameters + 4 overlapping booleans into `pick_linear_path()`, unpacking 21 `const bool use_* = (path == ...)` locals in `run_linear()`, duplicating 4 separate MoE prefill ladders, and maintaining 4 mismatched quant format enums.

```cpp
// BAD — bool soup & 21 unpacked booleans
const LinearPath path = pick_linear_path(w, step, facts, paths, x_aligned16,
    prefill_act, allow_block_scaled_lt, allow_native_wide, prefer_a16_decode);
const bool use_mxfp8_lt = (path == LinearPath::mxfp8_lt);
const bool use_nvfp4_lt = (path == LinearPath::nvfp4_lt);
const bool use_fp8 = use_native_fp8 || use_fp8_dequant;
// ... 18 more booleans tangled into 300 lines of nested if/else ...
```

**How to unfuck it from zero:** Stamp ONE `weights::ActMode` + `ActConfig` onto weights at load time, pass ONE `nn::StepPhase` (`decode` / `verify` / `prefill`), dispatch via ONE `constexpr` route table into ONE exhaustive `switch (path)` where each case owns its own 15-line `Scope` and kernel launch!

```cpp
// GOOD — stamped once at load, one constexpr table, one exhaustive switch
struct LinearRoute {
    weights::QuantFormat fmt;
    weights::ActMode act;
    int min_m, max_m;
    LinearPath path;
};
LinearPath pick_linear_path(const weights::Dense& w, nn::StepPhase phase,
                            int rows, const gpu::Facts& facts) noexcept;

switch (pick_linear_path(lin.w, phase, rows, facts)) {
    case LinearPath::nvfp4_lt:  return run_nvfp4_lt(lin, c, x, dst);
    case LinearPath::fp8_a16:   return run_fp8_a16(lin, c, x, dst);
    case LinearPath::gemv:      return run_gemv(lin, c, x, dst);
    // ... exhaustive, -Werror=switch, zero 21-bool soup ...
}
```

#### Pattern 4 — Scattered Memory Math Across 27 Files (INSTANT BLOCK)
**How it gets fucked up:** `gpu/memory_plan.cpp` computes one VRAM floor, `engine/plan.cpp` subtracts its own `64 MiB` WDDM cushion, `nemochonk/prefill.cpp` subtracts `128 MiB`, `qwen4/forward.cpp` subtracts `64 MiB`, `pruned_head.h` subtracts `256 MiB`, and `vram_reclaim.cpp` checks a stale startup floor. Fixing one place breaks three others.

**How to unfuck it from zero:** ONE pure-CPU owner (`src/mem/`) defines `VramHeadroom`, `HostPinBudget`, `KvExtent`, and `Account::headroom_bytes()`. Startup planner, elastic VMM, VRAM reclaim, KV-resident host slabs, and prefill ALL call the exact same functions — zero private byte margins anywhere in `src/models/` or `src/engine/`.

#### Pattern 5 — Goodhart LOC Caps & Artificial File Fragmentation (FORBIDDEN)
**How it gets fucked up:** Adding hard LOC caps (like `<= 120 LOC` per function or blindly splitting every `> 1,000`-LOC file) forces agents to shove real logic into `*_helpers.cpp`, fat `internal.h`, or 26-pointer `*Ops` structs just to game the line counter.

**How to unfuck it from zero (How to Collapse Spread-Out Code Into One Clean File):**
- **Hard LOC caps on files or functions are FORBIDDEN.** Clarity and cohesion beat arbitrary line counts every time.
- **Collapse rule:** If 3–5 files share the same mutable struct, pass the same 8 arguments back and forth, or exist only to dodge a line count, **collapse them into ONE cohesive file** ordered top-to-bottom: `types -> pure helpers -> phase 1 -> phase 2 -> public entry`.
- **Split rule:** Split a file ONLY when it contains genuinely independent domains or lifecycle phases that share almost no private state (e.g., `core/os/{fs,mem,proc,term}.cpp`, or a model's `load.cpp` / `state.cpp` / `forward.cpp` / `spec.cpp`), with zero `internal.h` bloat and zero callback glue.

#### Pattern 6 — Pointer-Identity Hacks, Dead Types & Cargo-Cult Noise
**How it gets fucked up:** Comparing `if (self == &st.decode_graph)` 15 times in `perf.cpp`, keeping write-only `SlotState` / dead `nn::CodedTensor` / single-value `lora::Apply` at 87 sites, or pasting `static_assert(!std::is_polymorphic_v<T>)` under every trivial POD.

**How to unfuck it from zero:** Index fixed counters by `enum class GraphKind : uint8_t { decode, spec, mega, wide_suffix, batch_tree, count }` + `std::array<GraphStats, ...>`. Delete dead wrappers and single-value enums in the same commit. Only write `static_assert` for real ABI/kernel layout invariants (`sizeof`, `alignof`, `is_trivially_copyable_v` on GPU-uploaded PODs).

#### Pattern 7 — Shadow-Boolean Pileups & Self-Blocking Probe Guards (INSTANT BLOCK)
**How it gets fucked up:** When fixing a timing, state-transition, or probe bug in a loop, agents tack on 2–4 overlapping booleans (`prev_had_drafter`, `ran_neural_propose`, `did_neural_observe`, `!plan.record_taps`) instead of modeling the single true state. Overlapping booleans create impossible states (4 bools = 16 combinations when only 3 are real), drift out of sync across early returns, and silently cause **self-blocking deadlocks** where a guard (`if (!plan.record_taps)`) prevents a pending probe (`need_plain_probe`) from ever recording its measurement.

```cpp
// BAD — 4 overlapping shadow booleans + self-blocking probe deadlock
bool prev_had_drafter_ = false;
bool ran_neural_propose = false;
bool did_neural_observe = false;
// ... 200 lines of branches mutating each bool in different places ...
if (ran_plain && !prev_had_drafter_ && !ran_neural_propose && !did_neural_observe && !plan.record_taps) {
    plan.record_plain_ms(dt); // DEADLOCK: DFlash2 keeps plan.record_taps == true while waiting for a plain probe!
}
```

**How to unfuck it from zero:**
1. **Replace overlapping booleans with ONE small `enum class`** that names every real mutually exclusive state (impossible states become unrepresentable).
2. **State is written in ONE place at step end** (never patched across 4 `if` branches).
3. **Mandatory Liveness Check on every probe/warmup gate (`need_*_probe`, `wait_for_*`, `*_warm_ema`):** Before merging any guard that blocks a measurement or transition, prove the blocked path can still satisfy the condition that unblocks it (e.g., if `need_plain_probe` is true, the plain probe MUST be allowed to record `plain_ms` even for tap-based drafters).

```cpp
// GOOD — 1 small 3-state enum, written once at step end, zero impossible states, zero deadlock
enum class PrevStepKind : uint8_t { none, plain, with_drafter };
PrevStepKind prev_step_ = PrevStepKind::none;

if (step_kind == PrevStepKind::plain && prev_step_ == PrevStepKind::plain) {
    plan.record_plain_ms(dt);
}
prev_step_ = step_kind;
```

---

### 1.2 Core Design Laws

1. **Code Judo first:** Before adding flags, modes, or helper layers, reframe the data or state model so whole branches, helpers, or layers disappear. Deleting complexity always beats rearranging it.
2. **Cohesive Files Over Mechanical Splits (Zero Hard LOC Caps):** Never enforce hard per-file or per-function LOC limits. **Split ONLY when a file holds genuinely independent domains or lifecycle phases sharing almost no state. Collapse back into ONE cohesive file whenever splitting forces a fat `internal.h`, callback glue, or chopping one linear flow across tabs.** When splitting, keep one unchanged public header and zero-stutter subfolder names (never `os/os.cpp` or `lora/lora.cpp`):

   | Case | Decision | Why |
   | :--- | :--- | :--- |
   | `core/os.h` + `core/os/{fs,mem,proc,term}.cpp` | **Split** | 4 unrelated OS domains sharing near-zero state; pure functions with zero `internal.h`. |
   | `models/<family>/{probe,names,prompt,load,state,forward,batch,spec}.cpp` | **Uniform phase split** | Every model family uses the exact same canonical filenames and function names. |
   | `models/qwen4/forward.cpp`, `kernels/attn/decode_seal.cu`, `kernels/moe/up.cu` | **Keep one file** | Cohesive neural forward pass or tightly coupled PTX/CUDA `__device__` kernels; cross-TU splits break readability and inlining. |

   - **Never split mechanically:** Never create compound dumps (`batch_pool.cpp`, `mtp_load.cpp`, `mtp_slots.cpp`) or `*_host` / `*_core` / `*_cuda` twin files.
   - **4-File Folder Graduation Rule:** When a component root (`src/<comp>/`, `src/kernels/<cat>/`, `src/models/<dir>/` — max 1 subfolder level, `>= 10` files) accumulates `>= 4` implementation files sharing a first `_` token, graduate them into ONE `<prefix>/` subfolder with zero-stutter leaves (`dispatch.cu`, `run.cpp` — never `<dir>/<dir>.{cu,cpp,h}`), keeping the public `.h` at the parent root. Keep sibling subfolders on a single orthogonal axis (e.g., `{sdpa,gqa,qsa,mla,kv}/`).

3. **Zero scattered special-case `if`s, single-router dispatch, and honest enums vs. bools:** Never bolt ad-hoc conditionals, multi-boolean flag soup, or model-specific checks (`if (is_qwen4)`) onto shared layers. Push policy into one typed plan/policy struct, state machine, or dedicated module (`gpu::Paths`, `weights::Policy`, `models::Family`). Use `enum class` for 3+ mutually exclusive states (`ReuseMode`, `FinishReason`, `ArchFamily`, `AdapterKind`) where booleans allow impossible combinations — never wrap a plain 2-state yes/no (`bool use_cuda_graphs`) in a ceremony `enum class`. **Single-Router Dispatch Law:** never split capability checking (`supports_*`) and private sub-path selection (`use_*`/`prefer_*`) into separate boolean predicates — expose **one** pure host-callable `pick_*_path()` returning a granular `enum class` (one enumerator per distinct kernel/tile variant), implement `supports_*()` as `pick_*_path() != none`, switch exhaustively (`-Werror=switch`, no `default:`) inside `launch_*()`, and assert `hit_count > 0` per `(Path, SupportedFormat)` across real production shapes & GPU profiles in CPU dispatch tests (`tests/cpu/nn/dispatch_matrix.cpp` or the module's host dispatch test).
4. **Direct, boring code & the 3-Question Wrapper Bar:** Reject brittle "magic" abstractions, `utils/` dumps, and pass-through wrappers. A wrapper earns its place **only** if it:
   - Enforces a resource lifetime or invariant via RAII (`cuda::Heap`, `cuda::Arena`, `cuda::DeviceBuffer`, `cuda::Uploader`, `Bump`, `nn::Ctx::Scope`);
   - Isolates a hard OS / ABI / compiler boundary (`core/os.h`, `extern "C"`, NVCC-free `.h` over `.cu`); or
   - Collapses duplicated error-prone invariants into one verified primitive (`pdl_wait_fenced()`, `WeightTile<Fmt>`).
   - **Kill on sight:** 1-line pass-through forwarders, speculative virtual hierarchies (`IAdapter` / `Manager` / `Factory`) for 2–3 closed variants (use `enum class` + value `struct` + exhaustive `switch`), and splitting a linear 40-line `validate -> plan -> launch` path into single-caller methods.
5. **Explicit typed boundaries & zero hidden `this` state smuggling:** Eliminate unnecessary `std::optional` (keep it for genuinely nullable lookups/overrides like `cuda::try_pin()` or optional CLI overrides; avoid it when a clear default or enum removes branching), type-punning boundary hacks (`void*`, `reinterpret_cast`, `const_cast` — OS/C-ABI handles, `uintptr_t` keys, and safe width promotions like `std::size_t(rows)` are fine), loosely-shaped parameter bags, and silent fallbacks that mask unclear invariants. Never stash temporary stack pointers on `this` for callbacks to read secretly — pass a plain typed context struct.
6. **Canonical layer & helper reuse (Rule of Two):** Keep logic in the layer that owns the concept; never leak family logic into shared paths. Code used by 1 model lives inside `src/models/<family>/`; once 2+ models need it, promote ONE verified copy to `src/core/`, `src/weights/`, `src/kernels/common/`, `src/lora/`, `src/nn/`, or `src/models/common/` and delete both duplicates.
7. **Atomic plan-then-commit updates & convergent mutators:** Never mutate live engine/session/tier state across a sequence of fallible calls patched with hand-rolled `catch (...)` rollback. Build a typed plan, stage newly allocated deltas locally, and commit inside a `noexcept` swap/move step. Memory and residency mutators must be **bidirectional and convergent** (e.g., elastic VMM KV grow shrinking and regrowing `moe-cache` slots cleanly) — never one-way `shrink_X()` mutators.
8. **Physical hardware guards over hardcoded policy cliffs:** Distinguish hard silicon/ISA/ABI constraints (SM compute capability `cc >= 89` for FP8, `cc >= 90` for PDL, `cuda_runtime >= 12040` for L2 hints, physical VRAM/RAM headroom, `k_max_active_slots` fixed-array bounds) from brittle arbitrary policy caps (e.g., `vram >= 30 GiB`, `vram < 48 GiB -> 16K`, `experts > 256 ? 8 : 16`, `ctx >= 262144 -> 0`, stacked static safety margins, or hand-tuned 12-constant timing simulators). Derive sizing and format choices from measured physical headroom and family `FamilyCaps` / `ModelConfig` descriptors, and adapt runtime speculation width via online measured latency rather than static magic cliffs.

   **Hardcoding Anti-Patterns (`DON'T` vs `DO`):**

   | DON'T (Hardcoded Trap) | Why It Breaks | DO (Physical / SSOT Law) |
   | :--- | :--- | :--- |
   | Hardcode a stale dispatch cap (`M <= 32`) separate from max verify/suffix width | Silently dumps `M=48..128` (`wide_suffix`, batch verify) onto cuBLASLt | Derive from SSOT (`k_max_verify_rows`) or loop/chunk natively; assert `0` fallback in `check_nsys_budget.py` |
   | Hardcode small-GPU split/tile counts (`k_gqa_det_splits = 16`, `chunk = 256`) | Starves 170–188 SM GPUs (`5090`, `PRO 6000`) to <10% occupancy at long ctx | Size splits from SM occupancy / deterministic SSOT scaled to high-SM GPUs; prove on `sm_120a` |
   | Skip warmup or disable fast paths unconditionally to protect 24 GiB cards | Makes 32–96 GiB cards pay a 24 GiB latency penalty | Gate skips on measured VRAM headroom (`MemoryPlan`), never unconditionally |
   | Silently destroy warmed state (`bind_experts()` wiping all CUDA graphs) | Triggers live graph capture stalls on every elastic VMM `direct ↔ remapped` flip | Retain dual-mode warmed graphs; only trim on explicit pressure/rollback; expose `live_graph_inst_count` |
   | Fall back silently to unfused/cuBLASLt/pageable paths | Masks `-30%` regressions until release day | Latch `perf::state().note(...)` once per fallback and fail `check_nsys_budget.py --strict` |

---

## 2. Architecture & Layer Boundaries

**Acyclic dependency graph in `src/`:**

```text
core/ -> mem/ -> cuda/ -> kernels/ -> lora/ -> nn/ -> spec/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/
  |                ^                                              ^                    ^          ^
  +-> weights/, moe/ ---------------------------------------------+--------------------+          |
  +-> tier/ ---------------------------------------------------------------------------+          |
  +-> text/, vision/ -----------------------------------------------------------------------------+
```

- **Strict layer boundaries:**
  1. `core/` — 100% pure-CPU foundation: OS abstraction (`os.h` + `os/{cpu,direct_io,fs,iommu,mapped,mem,net,proc,term,tls}.cpp`), `Bump`, `layout`, `math`, `parse`, `log`, `perf`, `dma_wave`. Zero CUDA, zero ML or model concepts.
  2. `cuda/` — **ONE Layer-1 hardware runtime** (`seppia_cuda` + `seppia_nvml`): `check.h`, `error.h`, `stream.h`, `doorbell.h`, `l2_window.h`, `pinned_ring.h`, `arena.h`, `buffer.{h,cpp}`, `device.cpp`, `device_probe.cu`, `nvml.{h,cpp}`, `probe.{h,cpp}`, `heap.{h,cpp}`, `vmm.{h,cpp}`, `graph.{h,cpp}`, `dma.{h,cpp}`, `uploader.{h,cpp}`. Zero ML concepts. Future GPU backends (`rocm/`, `metal/`) live as ONE sibling directory at this exact layer — NEVER per-module `cuda/` subfolders or `*_host`/`*_cuda` twin files.
  3. `mem/` — **ONE 100% pure-CPU memory owner** (`seppia_mem`): `admission.{h,cpp}` (`VramHeadroom`, `HostPinBudget`, `KvExtent`, `Account::headroom_bytes()`), `experts.{h,cpp}`, `graph_cost.{h,cpp}`, `profile.{h,cpp}`, `solver.{h,cpp}` (`fit`, `placement`), and `plan.{h,cpp}` (`plan()`, `reconcile_pages()`, `format_layout()`). Zero CUDA includes, zero private byte margins outside `src/mem/`.
  4. `weights/` — **ONE Layer-2 weight/checkpoint/edit owner** (`seppia_weights_io` pure CPU + `seppia_weights_gpu` GPU uploaders, ONE `seppia::weights` namespace, strictly below `lora/` & `text/`): `io/{gguf,safetensors,checkpoint,pack_v3}.{h,cpp}`, `policy.{h,cpp}`, `probe_hf_prefix.{h,cpp}`, `weight_layout.h`, `tile_layout.h`, `exl3.{h,cpp}`, `exl3_upload.{h,cpp}`, `nvfp4_reorder.{h,cpp}`, `qcache.{h,cpp}`, `host_table.{h,cpp}`, `host_table_uva.{h,cpp}`, `repack_{moe,mxfp4}.{h,cpp}`, `edit.{h,cpp}`, `edit_upload.{h,cpp}`.
  5. `kernels/` — Hand-tuned CUDA/PTX primitives under `common/`, `attn/`, `blas/`, `control/`, `dense/`, `gdn/`, `head/`, `moe/`, `norm/`, and `rope/`. Never includes `lora/`, `nn/`, `models/`, `text/`, `engine/`, `serve/`, or `cli/`. All `.h` headers stay NVCC-free (`Stream`, zero `<cuda_runtime.h>`).
  6. `lora/` — Model-agnostic LoRA/DoRA/Kronecker/LoHa key parsing, stacking, and GPU weight folding (`keys.cpp`, `stack.cpp`, `fold.cu`). Never includes `nn/` or `models/`.
  7. `nn/` — Model-agnostic PyTorch-style building blocks. **One primitive per file pair**: `dispatch.{h,cpp}` (`seppia_nn_dispatch`, pure CPU), `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `embedding.{h,cpp}`, `attn.{h,cpp}`, `moe.{h,cpp}`, `head.{h,cpp}`. Never dump primitives into a kitchen-sink `nn.cpp`. Keep headers NVCC-free, trivially copyable, and zero-`virtual`.
  8. `models/`:
     - `models/common/` — Shared, 100% model-agnostic runtime with **zero `*_helpers.*`/`*_utils.*`/`*_misc.*`/`*_common.*`/`*_host.*`/`*_core.*`/`*_cuda.*` filenames**, **zero `.cu`/`.cuh` files at root**, **zero `#ifdef SEPPIA_HAS_CUDA` dual-mode headers**, and **zero family names in filenames or identifiers** (except `registry.cpp` & `model.h` `ArchFamily` enum). Name pure-CPU vs GPU-execution modules by domain role (`elastic_plan` + `elastic`, single-pair `reclaim`, `kv_mirror` + `kv_resident`, `exl3` + `exl3_upload`, `spec/verify` + `spec/commit`, `vision/encode.cpp`, `spill/cpu.{h,cpp}`). **Only `models/common/registry.cpp` includes `models/<family>/` headers.**
     - `models/<family>/` — One self-contained folder per LLM family, always initialized via `python3 scripts/new_model.py <family> --arch <dense|moe> [--drafter mtp|dflash2|dspark|none] [--vision] [--multi-phase-forward]`. **All 6+ families share the EXACT same canonical filenames and canonical function names.** **All** family-only `.cu`/`.cuh` kernels live inside `models/<family>/kernels/`; **only 3 subdirectories are permitted** inside `src/models/<family>/`: `kernels/`, `mtp/`, and `dspark/`:

       | Canonical File | Purpose & Canonical Functions |
       | :--- | :--- |
       | `<family>.{h,cpp}` | Public `<family>::Model final : public models::Model`, `create()`, `load()`, `warmup()` |
       | `arch.h` | Architecture constants & `ModelConfig` helpers (pure CPU) |
       | `internal.h` | Private runtime/state structs shared across family TUs |
       | `probe.{h,cpp}` | `matches_arch()`, `parse_json()`, `parse_gguf()`, `probe()` (pure CPU) |
       | `prompt.{h,cpp}` | `format_chat()`, `chat_dialect()` (pure CPU) |
       | `names.{h,cpp}` | `tensor_name()`, `alias_map()`, `adapter_keys()` (pure CPU) |
       | `load.{h,cpp}` | `load_weights()`, `plan_footprint()` (shared `models::Loader`, zero `load_host.*`) |
       | `state.{h,cpp}` | `init_kv()`, `init_batch_pool()`, `pack_pages()`, `copy_slot()` |
       | `forward.{h,cpp}` | Unified `forward_step()`, `prefill()`, `decode_logits()` (or `prefill.cpp` + `decode.cpp` only if cleanly separate) |
       | `batch.cpp`, `spec.cpp`, `vision.{h,cpp}` | `step_batch()`, `run_spec_decode()` (direct `spec::VerifyModel`, zero `void* self`), `encode_images()` |
       | `mtp.h` + `mtp/{load,forward}.cpp` | Uniform native MTP drafter (`spec::MtpBackend`, zero `void* self`, zero `mtp/slots.cpp`) |
       | `dspark.h` + `dspark/{load,forward}.cpp` | Uniform native DSpark drafter |
       | `<feature>.{h,cpp}` | Single-word family-unique block (`ple`, `engram_table` + `engram` — zero `*_host.*`) |
       | `kernels/` | **All** family-only `.cu`/`.cuh` kernels (`ops.cu`, `slots.cu`, `vision/`, `draft/`) |
  9. `spec/`, `tier/`, `text/`, `vision/` — Focused seam & utility libraries (`seppia_spec_{cpu,gpu}`, `seppia_tier_{host,cuda}`, `seppia_text`, `seppia_vision_{cpu,gpu}`). `text/` never includes model families or hardcodes family special token strings.
  10. `engine/`, `serve/`, `cli/` — Session scheduling, prefix reuse, OpenAI-compatible HTTP/SSE serving, and CLI commands (`seppia_engine_{host,cuda}`, `seppia_serve`, `seppia_cli_cpu` — zero `*_core.cpp`). **Zero `argc`/`argv` parsing outside `src/cli/`.**
- **Explicit CMake targets:** List sources explicitly in [CMakeLists.txt](../CMakeLists.txt) for `seppia_core`, `seppia_cuda`, `seppia_mem`, `seppia_weights_{io,gpu}`, `seppia_lora{_host,}`, `seppia_moe{_plan,}`, `seppia_kernels_{common,attn,dense,control,moe,gdn,head,norm,rope,cpu_moe}`, `seppia_nn_dispatch`, `seppia_nn`, `seppia_spec_{cpu,gpu}`, `seppia_vision_{cpu,gpu}`, `seppia_models_common{_host,}`, `seppia_models_registry_host`, and every model target (`seppia_model_{inkling2,qwen35,qwen4,deepseek,nemochonk,muse_glimmer}{_host,}`). Zero `GLOB` or `GLOB_RECURSE` on `src/weights/`, `src/nn/`, `src/lora/`, `src/spec/`, `src/vision/`, or `src/models/`.
- **Rewrite, never wrap:** When `nn::Ctx`, `nn::Linear`, `nn::Mlp`, `cuda::Arena`, `cuda::Heap`, or `models/common/` replaces manual scratch structs or raw CUDA handles, delete the legacy allocator, buffers, and shims in the same change. Never pass a fake 0-byte `nn::Ctx::over(ptr, 0, stream)`.
- **Single-source-of-truth scratch sizing:** Size every scratch arena through `nn::Ctx::measure()` and execute through `nn::Ctx::over(ptr, bytes, stream)` with scoped `c.scope()` LIFO lifetimes.
- **Complete cache keys:** Every topology, precision, pointer, stride, LoRA/edit hash, and device property that affects output MUST be a member of the owning cache key (`cuda::GraphCache<nn::StepKey>`, `kernels::blas` plan cache, `tier::Fingerprint`, `weights::Policy::hash`) — zero `memcmp` on padded structs.
- **One forward loop + one graph cache per model family:** Never duplicate the transformer forward loop or maintain separate `GraphCache` instances per execution mode (linear decode, wide verify, batch verify, drafter mega-graph). Every model family MUST emit all decode/verify/batch/mega steps through a single unified `forward_step()` backed by a single `step_graphs_` cache keyed by a complete `StepGraphKey` (bucket rows, head kind, step mode, flags).

---

## 3. Structs, Headers, Portability & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`gpu::Facts`, `layout::Slot`, `weights::Dense`, `weights::Expert`, `Bump`, `nn::Tensor<T>`, `nn::RmsNorm<ActT, WeightT>`) over class hierarchies. Zero virtual dispatch or RTTI on inference hot paths.
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` compiled by `g++`, `clang++`, or `cl` (never `#include <cuda_runtime.h>` in `include/seppia/*.h`; pass opaque `seppia::Stream`), and `__device__`/PTX templates strictly in `.cuh` included only by `.cu`.
- **Windows MSVC `/W4` and CUDA 12.8 portability.** Keep designated initializers in strict declaration order, avoid unused parameters, use explicit `int` and `std::size_t` conversions without narrowing, and never capture `constexpr` locals inside nested generic lambdas (`msvc-nested-lambda-capture` enforced by `scripts/perf_lint.py`).
- **Explicit bounds everywhere.** Every arena, slab, cache, KV tier, and loop carries an explicit byte or count bound (`Bump::limit`, `budget_bytes`, `max_ctx_tokens`, `k_max_*`). Zero unbounded host or VRAM allocations inside decode or prefill loops.
- **Cohesive functions (no hard LOC cap).** Split by execution phase (`validate -> plan -> launch`) when phases are distinct, never into arbitrary one-line wrappers or callback bags just to shrink line count.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, grids, and precision at runtime from `gpu::Facts`. Never `#ifdef` or `if (sms >= ...)` / `if (cc == ...)` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` and `#if defined(__CUDA_ARCH_FEAT_SM120_ALL)` are allowed only inside low-level `.cu`/`.cuh` PTX leaves.

---

## 4. Naming, Types & Units (Zero Stutter)

- **Folder = Namespace Law (`src/<dir>/` = `seppia::<dir>`):** Every folder owns ONE matching namespace (`src/mem/` → `seppia::mem`, `src/cuda/` → `seppia::cuda`, `src/weights/` → `seppia::weights`, `src/models/` → `seppia::models`, `src/spec/` → `seppia::spec`, `src/vision/` → `seppia::vision`). Never split singular vs plural (`seppia::model` vs `seppia::models`) or leave old folder namespaces (`gpu::` on `src/mem/` planning structs; `gpu::` is strictly for hardware `Facts`/`Paths`/`is_supported` in `include/seppia/gpu*.h`).
- **Namespace = noun, function = 1–2 word canonical verb.** Never repeat the module or type name (`mem::plan()` not `mem::plan_memory()`; `gate.phase()` not `gate.current_phase()`), never name control flow instead of domain operations (`abort_if_stalled` → `check_stall`; ban `execute`, `attempt`, `do_work`, `process_result`), and never write opaque booleans (`fast_lagged`).
- **Canonical Verb Table (One Locked Verb Per Operation — Zero Ad-Hoc Synonyms):**

  | Category | Canonical Verb | Use For | Banned Synonyms |
  | :--- | :--- | :--- | :--- |
  | **Inspect (pure)** | `probe` | Inspect hardware, file, or checkpoint metadata | `inspect`, `detect`, `discover`, `query_hw` |
  | | `parse` | Decode text/JSON/GGUF/CLI into typed struct | `decode_cfg`, `read_json`, `extract` |
  | | `pick` | Pure router returning an `enum class` path | `select`, `choose`, `resolve_path`, `decide` |
  | | `plan` | Pure Sans-I/O computation (`Input -> Plan`) | `compute_plan`, `build_plan`, `decide` |
  | | `format` | Render typed struct to string/JSON/table | `stringify`, `to_pretty`, `render_str` |
  | **Lifecycle** | `init` / `reset` / `close` | Initialize state / clear for reuse / tear down | `setup`, `teardown`, `destroy`, `shutdown_all` |
  | | `load` / `upload` | Disk→CPU / CPU→GPU transfer | `fetch`, `hydrate`, `materialize`, `ingest` |
  | | `start` / `stop` / `resume` / `cancel` | Begin phase/loop, halt cleanly, unpause, abort in-flight | `begin`, `enter`, `mark_stopped`, `terminate`, `abort_if_*` |
  | **State & sync** | noun getter / `set` | Cheap accessor (`phase()`, `in_flight()`) / direct mutation | `current_*`, `mark_*`, `update_*`, `fetch_*` |
  | | `try_*` | Non-blocking or fallible attempt (`bool` / `optional` / `Pin`) | `attempt_*`, `maybe_*` |
  | | `wait_*` / `sync` | Block host thread until condition / drain GPU stream or event | `await_*`, `block_until`, `flush_wait` |
  | | `on_*` | Lifecycle or event hook (`on_disconnect`) | `handle_event_*` |
  | **Memory** | `admit` / `commit` / `rollback` | Reserve budget / atomic `noexcept` swap / undo staged deltas | `acquire_budget`, `apply_staged`, `revert` |
  | | `pack` / `copy` | Arrange layout/pages / duplicate slot state | `place`, `put`, `clone_slot`, `dup` |
  | | `evict` / `reclaim` / `trim` | Drop cached entry / free VRAM to floor / shrink pool | `purge`, `prune_mem`, `shrink_free`, `release_vram` |
  | **Inference / GPU** | `prefill` / `step` | Multi-token prompt pass / single decode, verify, or batch step | `forward_prompt`, `execute_step`, `run_once` |
  | | `emit` / `launch` | Record work into stream or CUDA graph / invoke `__global__` kernel | `dispatch_kernel`, `invoke_gpu`, `enqueue_op` |

- **Avoid `std::` and C collisions.** Keep 1-word verbs as methods (`heap.trim()`, `graph.launch()`) or sub-namespace-qualified calls (`layout::pack_slots()`, `kv::visit_bytes()`, `gpu::pick()`, `tier::make()`). Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols keep the flat `seppia_*` prefix.
- **Units last, descending significance (`TIGER_STYLE`).** Attach `_bytes`, `_s`, `_ms`, `_rows`, `_elems`, `_px`, `_tokens`, or `_tok_s` when units are non-obvious, with qualifiers before the unit (`vram_max_bytes`, `step_ms`, `stride_bytes`, `workspace_bytes`, `max_ctx_tokens`).
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions, sequence positions, and loop indices. Promote to `std::size_t` before multiplying for byte offsets (`std::size_t(rows) * cols * sizeof(T)`) to prevent 32-bit overflow on 512K-context KV caches or padded vocab tables.
- **Casing:** `PascalCase` types/enums/aliases, `snake_case` functions/variables/enum values, `member_` trailing underscore for private fields, `k_snake_case` for `constexpr` constants, `is_`/`has_` for booleans, `supports_*` for capability predicates.
- **Single-Word Sibling Law:** Inside `src/models/<family>/`, the main entry carries the family name (`<family>.{h,cpp}`); every sibling file drops the prefix and stays a crisp single word (`load.cpp`, `state.cpp`, `batch.cpp`, `forward.cpp`, `prompt.cpp`, `names.cpp`; and `reactor.{h,cpp}`, `history.{h,cpp}` in `src/serve/`). **Never create `*_host`, `*_core`, or `*_cuda` split files.**
- **Host Variable Discipline (Review Rule):**
  - **Spell out host locals:** Outside tight `for` loop indices (`i, j, k`), `ctx` for `nn::Ctx`, and standard math/CUDA tensor+PTX coords inside `.cu`/`.cuh` (`m, n, k, q, v, d, b, t, h, r, c, l, s, p, x, y, w, pi, tid, wid, bid, lane, cta, warp`), ban truncated or vowel-stripped host identifiers (`hdrs`, `req`, `res`, `cfg`, `di`, `si`, `sid`, `cnt`, `p_cnts`, `src_t`, `dst_t`, `n_dec`, `rem_gen`, `rem_ctx`). Spell them out (`headers`, `request`, `response`, `config`, `slot_id`, `draft_count`, `active_slots`, `remaining_tokens`).
  - **No meaningless suffixes:** Never append `_result`, `_data`, or `_payload` when the domain noun is clear (`const auto plan = mem::plan(...)`, not `plan_result`; `const auto meta = checkpoint::read_meta(...)`, not `meta_data`).
  - **IDs vs objects & maps by key:** Suffix ID vectors with `_ids` (`slot_ids`, `token_ids`); name maps `<value>_by_<key>` (`model_by_id`, `slot_by_request_id`) so lookups never read like arrays.
- **Java-Enterprise & Callback-Bag Ban (`java_slop_name` + `callback_bag_struct` enforced by `scripts/style_scan.py --strict`):** Never name types, files, or helpers with enterprise filler (`*Manager`, `*Controller`, `*Coercer`, `*Policy`, `*PolicyConfig`, `*Engine`, `*Base`, `*Desc`, `*Machine`, `*Tx`, `*Factory`, `*Service`, `*Provider`, `*Lease`, `*Registry`, `*Handler`, `*Strategy`, `*Tracker`, `*Subscriber`, `*Bank`, `*BankSnapshot`, `*Banks`; only ABI/core allowlist `Engine`, `LiveEngine`, `FakeEngine`, `Policy`, `ResizePolicy` are exempt). **Ban callback-bag structs (`>= 3` `std::function` fields OR `void* self` + function pointers, e.g., `*Ops`, `*Deps`)** — only `dlopen` C tables (`NvmlOps`) and device CRTP mixins (`BlockTileOps`) are exempt. Put the subsystem in the namespace and enforce **1 Clean Postfix = 1 Exact C++20 Category**:

| C++20 Category | Locked Postfix | Canonical Examples |
| :--- | :--- | :--- |
| Behavioral `enum class` | `*Mode` | `ActMode`, `EffortMode`, `KvEvictMode`, `MtpNormMode` |
| Plain tuning / feature-flag struct | `*Config` (NEVER `*Cfg`) | `ActConfig`, `LaunchConfig`, `WideVerifyConfig`, `SpecGateConfig`, `LruConfig` |
| CUDA kernel-launch / device POD | `*Args` | `CommitLayerArgs`, `SlotModifierArgs`, `GdpCommitLayerArgs`, `SwaLayerRingArgs` |
| Static memory / plane layout POD | `*Spec` / `*Offsets` | `ExpertPlaneSpec`, `ExpertLayerSpec`, `SpillLayerSpec`, `VisionLayerOffsets` |
| Single callback alias (NOT a bag!) | `*Fn` | `ModelLoaderFn`, `MakeRuntimeFn`, `FastRouteFn`, `AsyncRouteFn` |
| RAII refcount / buffer pin | `*Pin` | `ModelPin`, `SlotPin`, `LayerStreamer::Pin` |
| Stateful class / container | bare noun | `MoeCache`, `SlotBuf`, `SpecGate`, `GrammarCache`, `ChatDispatcher`, `L2PersistTable`, `HudStats`, `SseClient`, `Admin`, `LoopHost`, `KvTransfer`, `ElasticStepper` |
| 0-byte static-method-only class | delete type, use free functions | `mem::plan()`, `mem::reconcile_pages()`, `models::reclaim_vram()` |

- **Symmetric Sibling Postfix Rule:** Sibling types representing the same role across formats or backends MUST share the same postfix (`GgufMeta` + `JsonMeta`, never `PrimaryGguf` + `JsonFile`). Prefer an illegal-state-free `std::variant<A, B>` over an optional-field bag:

```cpp
// BAD — Java-style optional bag; allows impossible half-empty states & swallows errors
struct CheckpointProbe {
    fs::path resolved;
    ContainerKind kind;
    std::string arch;
    std::optional<nlohmann::json> meta;
    std::string error;
};

// STILL BAD — right shape (variant), wrong sibling naming: PrimaryGguf vs JsonFile hide that both are metadata
using Meta = std::variant<PrimaryGguf, JsonFile>;

// GOOD — symmetric sibling postfixes + illegal states unrepresentable + JSON-free header (throws on corruption)
using Meta = std::variant<GgufMeta, JsonMeta>;
Meta checkpoint::read_meta(const fs::path& path, std::span<const std::string_view> meta_files = k_default_meta_files);
std::optional<Meta> checkpoint::try_read_meta(const fs::path& path, std::span<const std::string_view> meta_files = k_default_meta_files);
```

| Avoid (Java-Enterprise Filler) | Prefer (Blunt `seppia` C++20) |
| :--- | :--- |
| `StreamChannelRouter`, `ThinkStateMachine` | `text::Channels`, `text::ThinkState` (`src/text/channels.{h,cpp}`) |
| `ToolSchemaCoercer` | `text::coerce_tool_args` (`src/text/tool_args.{h,cpp}`) |
| `StbiBudgetGuard` | `image::DecodeScope` |
| `L2PersistController`, `CoopGridToken` | `l2::Persist`, `sync::CoopGrid` |
| `SpecVerifyEngine`, `DeferredCommitQueue` | `spec::run_verify` (`spec/verify.{h,cpp}`), `spec::PendingCommits` |
| `MtpDrafterHost`, `MtpBackend` | `spec::MtpHost`, `spec::MtpBackend` (`spec/mtp.{h,cpp}`, plain 4-method cold interface — zero `void* self`) |
| `ModelRuntimeBase`, `WeightLoader` | `<family>::Model` (flat fields `weights`, `kv`, `graphs`, `scratch`, `head`, `sampler` — zero `RuntimeCore` wrapper), `models::Loader` (`loader.{h,cpp}`) |
| `StateBundleDesc`, `KvStateMachine`, `TierCatalog`, `DiskTx` | `models::StateBundle`, `engine::KvState` (`kv_admit`/`kv_shrink`), `engine::TierIndex`, `tier::DiskWrite` |
| `ZdrPolicy`, `CacheRegistry`, `SlotReadLease` | `serve::Zdr`, `serve::Caches`, `serve::SlotPin` |
| `DmaLease`, `StreamDrainGuard`, `DoorbellHost`, `SpillWindowGuard` | `cuda::DmaSlot`, `cuda::StreamDrain`, `cuda::Doorbell`, `spill::Window` |
| `FaultOutcome`, `ScopedPlan` | `fault::Kind` (`Recoverable`, `Fatal`), `fault::Scope` |

```cpp
// BAD
bool fast_lagged = false;
Placement place(std::span<const Slot> slots);
void ResidencyManagerEnsureVramBudget(size_t s);
class StreamChannelRouter;
struct L2PersistController;

// GOOD
bool reuse_kv_stats = false;
layout::Placement layout::pack_slots(std::span<const layout::Slot> slots, std::size_t align_bytes = 256);
void tier::evict_to_fit(std::size_t need_bytes);
struct text::Channels;
struct l2::Persist;
```

---

## 5. CUDA & Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `cuda::Heap`, `cuda::Arena`, `Bump`, `cuda::DeviceBuffer`, `cuda::PinnedHost`, `cuda::MappedHost`, `cuda::OwnedStream`, `cuda::Event`, `cuda::Graph`, `cuda::Uploader`, or local RAII cuBLASLt descriptor guards with deleted copy and explicit move (`noexcept` teardown). No paired raw `cudaMalloc` / `cudaFree` in engine or kernel code.
- **Zero stalls, pageable copies, or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, pageable `cudaMemcpyAsync`, `std::map` lookups, or uncached `cublasLtMatmulAlgoGetHeuristic` per decode step or prefill visit. Pass non-owning views (`nn::Tensor<T>`, `std::span<const T>`, or raw pointers + counts).
- **Zero mutable static `__device__` mailboxes.** Pass caller-owned `cuda::Arena` workspace pointers into kernels instead of global `__device__` scratch arrays.
- **Cache cuBLASLt plans in `kernels::blas`.** Route GEMMs through `kernels::blas::gemm` rather than re-running heuristics per call.
- **Check every CUDA call and kernel launch.** Wrap CUDA runtime APIs in `CUDA_CHECK(...)` and cuBLASLt calls in `kernels::blas::check(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())` — async, zero sync, immediate launch validation.
- **Cold-Path Primitives Over Inline Linter Pragmas.** `scripts/perf_lint.py --strict` enforces every rule strictly across `src/` and `include/` with zero baseline file and zero file-level exemptions. Never sprinkle `// perf-lint-ok:` or `// NOLINT` tags for routine cold-path operations. Route them through explicit semantic helpers in `src/core/` and `src/cuda/`:
  - **One-time env reads:** `seppia::env::{str, integer, integer_or, floating, floating_or, flag}` in `src/core/os.h`.
  - **Cold-path `Stream` drains:** `cuda::sync_download(Stream)`, `cuda::sync_setup(Stream)`, and `noexcept` `cuda::drain_teardown(Stream)` in `src/cuda/check.h`.
  - **Cold-path `Event` drains:** `cuda::sync_download(const Event&)`, `cuda::sync_stage(const Event&)`, `cuda::sync_setup(const Event&)`, `cuda::sync_diagnostic(const Event&)`, and `noexcept` `cuda::drain_teardown(const Event&)` in `src/cuda/stream.h`.
  - **Bounded host and device allocations:** `cuda::Arena` + `Bump` or `nn::Ctx` for device scratch, and `cuda::try_pin()` / `cuda::try_map()` after explicit `os::ram_available_bytes()` / `os::has_ram_headroom()` checks in `src/cuda/buffer.h`.
  - **Irreducible raw barriers only:** Reserve inline `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers — currently only cold VMM teardown before `cuMemUnmap` in `src/cuda/heap.cpp`.
- **Zero silent fallbacks.** Every degraded path must emit one structured `[seppia:perf]` or `perf::state().note(...)` entry stating reason and impact, latched per request or via `std::call_once`.
- **Device kernel hygiene & zero hot spills:** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>` constants, vectorize loads (`float4`, `uint4`), never use STL containers on device, and verify `python3 scripts/check_spills.py <build_dir> --strict-hot` reports `0` hot spills across `sm_86`/`sm_89`/`sm_120`/`sm_120a` on both CUDA `12.8` and `13.4`. Do not merge distinct hot `__global__` kernels with different tile shapes or MMA atoms into unreadable `if constexpr` mega-templates.

### 5.1 CUDA Kernel Tile & Dispatch Parameters (`DON'T` vs `DO`)

Inside a `__global__` kernel, tile/head dimensions (`k_bm`, `k_bn`, `k_bk`) MUST remain compile-time `template <int ...>` parameters so accumulators stay in registers and SMEM stays statically sized. On the **host launcher**, NEVER bury a shape-blind magic cutoff (`tr >= 128`, `tokens > 512`, `experts > 256`) inside `.cu` where callers, tests, and benchmarks cannot inspect or select tile variants — and never delete a faster tile variant globally just because a magic cutoff misfired on other shapes. Instead, expose a clean typed parameter (`enum class *Tile : uint8_t { auto_select, ... }`, defaulting to `auto_select`) backed by one pure host-callable physics selector (`pick_*_tile(shape, facts)` using tile fill ratio, CTA wave saturation vs `sm_count`, and L2 residency):

```cpp
// BAD — hidden magic cutoff buried inside .cu; untestable without shape hacks, breaks across models/GPUs
void exl3_wgemm_down_v2(..., int tokens, const RouteWork& work, ...) {
    const unsigned tr = compute_row_tiles(tokens, work);
    const bool use_bm128 = (tr >= 128);  // fires at 40 pairs/expert on 512-expert MoE -> 69% dead zeros!
    if (use_bm128) launch_down<128>(...);
    else           launch_down<64>(...);
}

// GOOD — compile-time template inside __global__, explicit typed parameter + pure physics auto selector on host
enum class Exl3DownTile : uint8_t { auto_select, bm64, bm128 };

Exl3DownTile pick_exl3_down_tile(int tokens, const Shape& shape, const gpu::Facts& facts) noexcept;

void exl3_wgemm_down_v2(..., int tokens, const RouteWork& work, ...,
                        Exl3DownTile tile = Exl3DownTile::auto_select) {
    const Exl3DownTile chosen =
        (tile == Exl3DownTile::auto_select) ? pick_exl3_down_tile(tokens, work.shape, facts) : tile;
    switch (chosen) {
        case Exl3DownTile::bm64:  launch_down<64>(...);  break;
        case Exl3DownTile::bm128: launch_down<128>(...); break;
        case Exl3DownTile::auto_select: SEPPIA_CHECK(false, "unreachable");
    }
}
// Tests & benchmarks explicitly verify bm64, bm128, and auto_select directly against FP64 oracle & sanitizers.
```

---

## 6. Safety, Assertions, Concurrency, Tests & Hardware Proof Gates

- **Three-tier assertions:**
  1. **Compile-time (`static_assert`):** Real ABI/kernel layout invariants (`sizeof`, `alignof`, `is_trivially_copyable_v` on GPU-uploaded PODs, tile divisibility, warp counts). Never paste cargo-cult `!std::is_polymorphic_v<T>` on ordinary host structs.
  2. **Host boundaries (always on, `SEPPIA_CHECK` / throw):** Check non-null pointers, positive dims, alignment, file bounds, and non-overlapping workspaces before kernel launch — never rely on `assert()`, which compiles out under `-DNDEBUG`.
  3. **Device hot loops:** Zero runtime `assert()` in Release `__global__`/`__device__` kernels because it injects `__assertfail` branches and register spills. Gate device invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation & thread safety:** Throw `std::runtime_error`, `std::invalid_argument`, `std::out_of_range`, or `std::logic_error` on errors; never throw from destructors (`noexcept`) or across `extern "C"`. Wrap every `std::thread` body in `try/catch` (`std::exception_ptr`) so `SEPPIA_CHECK` never triggers `std::terminate()`. Verify shared mutable state under `cmake --workflow --preset cpu-tsan` + `python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5` (`0` reports) and `cpu-asan`.
- **Test oracle & production-code discipline:**
  - Tests drive **real production code** (zero toy simulators). Never ship host test oracles in `src/` — keep them in `tests/`.
  - Derive numeric tolerances strictly from measured FP64/FP32 oracles (never loosen bars to pass), prove every new test once by breaking the code it guards, and never use wall-clock `sleep()` to synchronize threads.
  - **Mandatory general regression test for every bug:** Every fix must ship a permanent, general regression test covering the full failure class (fails before fix, passes after, `0` silent skips in `-L cpu` on Linux and Windows).
- **Mandatory hardware proof gates (scoped per the 3-tier verification matrix in [AGENTS.md](../AGENTS.md#2-three-tier-verification--release-matrix) — fast inner loops during iteration, full trait-routed proof before PR merge):**
  - **Eager vs. CUDA Graph bit-identity & logit parity:** Any GEMM, norm, attention, MoE, GDN, or graph change must pass `test_model_decode_graph` (bit-identical eager vs graphed decode) and `seppia validate --compare-logits` (`top1 = 1.0`, `KL = 0` for lossless algebraic/schedule refactors).
  - **Multi-warp sanitizers, spills & prod-reachability:** Every new or modified multi-warp CUDA kernel must be covered by `python3 scripts/check_cuda_sanitizers.py --build <build_dir> --filter <regex>` (`0` `memcheck`/`synccheck`/`racecheck`/`initcheck` hazards), pass `python3 scripts/check_spills.py <build_dir> --strict-hot` (`0` hot spills across `sm_86`/`sm_89`/`sm_120`/`sm_120a` on CUDA `12.8` and `13.4`), and pass `scripts/check_dead_kernels.py` on a `sm_120a`-enabled build (`0` new dead or test-only kernel exports across all CUDA prod libraries). **Zero-Skip Test Loop Law:** never filter parameterized test cases with `if (!supports_*(...)) continue;` plus an aggregate `ran > 0` check — assert an explicit per-cell `expect_supported(facts, ...)` predicate and print every cell verbosely so a broken shape (`M=1`, split-K, narrow tile) can never silently skip.
  - **Host RAM, SSD writes & VRAM leaks:** Any loader, PLE, KV tier, mmap, or VRAM/RAM planner change must pass `python3 scripts/profile_mem.py --repeat 2` (including `--max-vram-leak-mb 0`, `--warm-max-write-mb`, and `--ram-cap` / `--vram-leave-mib` with `vram_balloon`) without regressing 16–32 GB VRAM / 32–64 GB RAM machines.
  - **Target-Silicon empirical proof:** Measure Before vs After `seppia bench` / `test_kernels_*` on the target GPU(s) per [AGENTS.md](../AGENTS.md#2-three-tier-verification--release-matrix) before merging.

---

## 7. Comments & Pre-Merge Unslop

- **Zero explanatory prose comments.** Code must be self-documenting via crisp names and types. Delete every comment that narrates C++, explains obvious behavior, draws section banners, or drifts from code.
- **Keep ONLY rare, verified non-obvious invariants (1–2 lines, verified against the code below):**
  1. **Hardware, PTX, MMA, SMEM-swizzle, compiler-spill, or concurrency invariants** stating what breaks if removed.
  2. **Irreducible raw barrier guards:** `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers (currently only cold VMM teardown in `src/cuda/heap.cpp`).
- **Pre-merge unslop & mechanical CI gates:** Run `python3 scripts/premerge_gate.py --mode lint` (`style_scan.py . --include-tests --strict` enforcing `slop_filename`, `shared_family_filename`, `canonical_filename`, `model_family_allowlist`, `stale_allowlist`, `java_slop_name`, plus advisory `large_files` reporting, and `perf_lint.py --strict` enforcing `model-leak-identifier` across `weights/`, `kernels/`, `nn/`, `text/`, `lora/`, and `models/common/` + hot-path checks across `{mtp,dspark}/forward.cpp`) and `python3 scripts/check_spills.py <build_dir> --strict-hot`. For multi-file moves/splits, also run `python3 scripts/check_refactor_parity.py snapshot` before and `compare [--rename-map old=new]` after to guarantee zero dropped SIMD/compile flags, CUDA kernels/spills, CTest targets, or `perf::state().note`/NVTX/registration markers. Verify zero dead/zero-caller files (`git grep`), clean git tree, and net `-LOC` where possible.

---

## 8. Windows & Host Memory Invariants

1. **OS Quarantine (`src/core/os.h` + `src/core/os/` only):** Zero `#ifdef _WIN32` outside `src/core/os*`. Route file writes (`os::open_file_write`, `os::sync_file`, `os::atomic_replace`), memory-mapped / direct I/O (`os::MappedFile`, `os::DirectWriter`, `os::AsyncPrefaulter`), and host memory queries (`os::host_mem_info`, `os::ram_available_bytes`, `os::ram_total_bytes`) through `src/core/os.h`.
2. **Commit-Charge & Cgroup Awareness:** Bound host allocations and KV host-RAM parking budgets through `os::host_mem_info()` / `os::has_ram_headroom()`, respecting Linux cgroup v1/v2 `memory.max` (`clamp_cgroup_mem`) and Windows pagefile commit limits (`Pagefile`) so allocations fail gracefully before OOM-kill.
3. **Budget-Checked Pinning & Zero Pin Retry Storms:** Route pinned/mapped host allocations through `cuda::try_pin()` / `cuda::try_map()` with explicit headroom checks; latch fallback to pageable/unpinned memory once and emit `perf::state().note(...)` rather than retrying `cudaHostRegister` per tensor.
4. **Unicode-Safe & Atomic File I/O:** Never call narrow `std::fopen(..., "wb")`, narrow `std::ofstream(path.string())`, or bare `std::filesystem::rename` on cache/index/checkpoint outputs. Always use `os::open_file_write()`, `os::sync_file()`, and `os::atomic_replace()`.
